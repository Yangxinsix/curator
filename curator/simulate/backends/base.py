from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field, replace
import math
import subprocess
from collections.abc import Mapping, Sequence
from typing import Any, Dict, List, Optional

from curator.core.artifacts import error_result, module_available
from ..execution import execute_simulation_config
from ..results import case_result_from_completed, timeout_result
from ..validation import criteria_policy, resolve_uncertainty_method

from ..spec import SimulationCaseSpec, SimulationRequest


@dataclass(frozen=True)
class SimulationBackendCapabilities:
    backend: str
    available: bool
    implemented: bool
    tasks: List[str]
    ensembles: List[str] = field(default_factory=list)
    integrators: List[str] = field(default_factory=list)
    devices: List[str] = field(default_factory=list)
    dtypes: List[str] = field(default_factory=list)
    batching: bool = False
    autobatching: bool = False
    online_uncertainty: bool = False
    trajectory: bool = True
    summary: bool = True
    requires_deployed_model: bool = False
    notes: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "backend": self.backend,
            "available": self.available,
            "implemented_in_mcp_runner": self.implemented,
            "supports": {
                "task_types": list(self.tasks),
                "ensembles": list(self.ensembles),
                "integrators": list(self.integrators),
                "devices": list(self.devices),
                "dtypes": list(self.dtypes),
                "batching": self.batching,
                "autobatching": self.autobatching,
                "online_uncertainty": self.online_uncertainty,
                "trajectory": self.trajectory,
                "summary": self.summary,
                "requires_deployed_model": self.requires_deployed_model,
            },
            "notes": list(self.notes),
        }


class SimulationBackend(ABC):
    name: str

    @abstractmethod
    def capabilities(self) -> SimulationBackendCapabilities:
        ...

    def available(self) -> bool:
        return self.capabilities().available

    def validate_request(self, request: SimulationRequest) -> None:
        caps = self.capabilities()
        if not caps.implemented:
            raise NotImplementedError(f"Simulation backend {self.name!r} is not implemented.")
        if not caps.available:
            raise RuntimeError(f"Simulation backend {self.name!r} is not available in this environment.")
        if request.task_type not in caps.tasks:
            raise ValueError(
                f"Simulation backend {self.name!r} does not support task.type={request.task_type!r}; "
                f"supported tasks are {caps.tasks!r}."
            )
        criteria_policy(request.criteria_profile)
        ensembles = request.ensembles()
        if not ensembles or any(name not in caps.ensembles for name in ensembles):
            raise ValueError(f"protocol.ensembles must be drawn from {caps.ensembles!r}.")
        if request.device.split(":")[0] not in caps.devices:
            raise ValueError(f"Unsupported device {request.device!r} for {self.name}.")
        if request.dtype is not None and request.dtype not in caps.dtypes:
            raise ValueError(f"Unsupported dtype {request.dtype!r} for {self.name}.")
        dt = request.float_protocol("timestep_fs", 0.5)
        if not math.isfinite(dt) or dt <= 0 or request.timeout_sec <= 0:
            raise ValueError("protocol.timestep_fs and timeout_sec must be positive and finite.")
        if not request.temperatures() or any(not math.isfinite(k) or k <= 0 for k in request.temperatures()):
            raise ValueError("protocol.temperature_K must contain positive finite values.")
        if "npt" in ensembles and (not request.pressures() or not all(map(math.isfinite, request.pressures()))):
            raise ValueError("protocol.pressure_GPa must contain finite values.")
        for interval in ("log_interval", "summary_interval", "trajectory_interval"):
            if request.int_protocol(interval, 1) <= 0:
                raise ValueError(f"protocol.{interval} must be positive.")
        if _request_requires_stress(request) and _declared_stress_capability(request.model) is not True:
            raise StressCapabilityRequired(
                "NPT or stress-dependent simulation requires model.stress_capable=True, "
                "model.supports_stress=True, model.capabilities.stress=True, or model.outputs containing 'stress'."
            )

    @abstractmethod
    def plan_cases(self, request: SimulationRequest) -> List[SimulationCaseSpec]:
        ...

    @abstractmethod
    def build_config(self, case: SimulationCaseSpec) -> Dict[str, Any]:
        ...

    def run_case(self, case: SimulationCaseSpec, *, tool_name: str = "run_simulation") -> Dict[str, Any]:
        artifacts: Dict[str, Any] = {"run_dir": str(case.run_dir)}
        try:
            resolved_method = resolve_uncertainty_method(case.uncertainty_method, case.model_paths, case.reference_dataset)
            if resolved_method == "mahalanobis" and not case.reference_dataset:
                raise ValueError("uncertainty_method=mahalanobis requires reference_dataset.")
            if resolved_method == "ensemble" and len(case.model_paths) < 2:
                raise ValueError("uncertainty_method=ensemble requires at least two model_path entries.")
            if resolved_method == "mahalanobis" and len(case.model_paths) != 1:
                raise ValueError("Mahalanobis uncertainty requires one model.")
            resolved_case = replace(case, uncertainty_method=resolved_method)
            config = self.build_config(resolved_case)
            completed, artifacts = execute_simulation_config(config, resolved_case.run_dir, resolved_case.timeout_sec)
            if resolved_case.batch:
                artifacts["trajectory"] = [
                    str(resolved_case.run_dir / f"trajectory_sys{i}.traj")
                    for i in range(len(resolved_case.init_structures))
                ]
            return case_result_from_completed(
                case=resolved_case,
                completed=completed,
                artifacts=artifacts,
                manifest_filename="simulation_manifest.json",
                tool_name=tool_name,
            )
        except subprocess.TimeoutExpired as exc:
            return timeout_result(case=case, exc=exc, artifacts=artifacts)
        except Exception as exc:
            return error_result(
                type(exc).__name__,
                str(exc),
                artifacts=artifacts,
                backend=self.name,
                case=case.case_metadata(),
                recoverable=True,
            )


def dependency_available(module_name: str) -> bool:
    return module_available(module_name)


class StressCapabilityRequired(ValueError):
    """Raised when a stress-dependent simulation is requested without stress-capability provenance."""


def _request_requires_stress(request: SimulationRequest) -> bool:
    if bool(request.protocol.get("requires_stress", False)):
        return True
    return any(str(ensemble).strip().lower() == "npt" for ensemble in request.ensembles())


def _declared_stress_capability(model: Mapping[str, Any]) -> Optional[bool]:
    for key in ("stress_capable", "supports_stress", "stress"):
        if key in model:
            return model[key] is True

    capabilities = model.get("capabilities", model.get("model_capabilities"))
    if isinstance(capabilities, Mapping):
        for key in ("stress", "stress_capable", "supports_stress"):
            if key in capabilities:
                return capabilities[key] is True

    outputs = model.get("outputs", model.get("model_outputs"))
    if outputs is None:
        return None
    if isinstance(outputs, str):
        values = {outputs.strip().lower()}
    elif isinstance(outputs, Sequence):
        values = {str(item).strip().lower() for item in outputs}
    else:
        return None
    return bool(values & {"stress", "stresses", "virial", "virials"})
