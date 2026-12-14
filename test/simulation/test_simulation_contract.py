from __future__ import annotations

import json
import subprocess

import pytest

from curator.simulate.backends.ase import AseSimulationBackend
from curator.simulate.backends.base import StressCapabilityRequired
from curator.simulate.backends.lammps import LammpsSimulationBackend
from curator.simulate.backends.torchsim import TorchSimSimulationBackend
from curator.simulate.results import case_result_from_completed
from curator.simulate.simulation import list_simulation_engines, run_simulation
from curator.simulate.spec import SimulationCaseSpec, SimulationRequest
from curator.simulate.validation import validate_simulation_result


def _request(**overrides):
    payload = {
        "task": {},
        "system": {"init_structures": ["init.traj"], "start_indices": [0]},
        "model": {"model_path": ["model.ckpt"], "uncertainty_method": "none"},
        "protocol": {"preset": "short_md_smoke_v1"},
        "backend_policy": {"mode": "ase", "fallback": "none"},
    }
    payload.update(overrides)
    return SimulationRequest.from_inputs(**payload)


def test_short_md_is_only_a_protocol_preset():
    engines = list_simulation_engines()

    assert "short_md_smoke_v1" in engines["protocol_presets"]
    assert engines["protocol_presets"]["short_md_smoke_v1"]["task"]["criteria_profile"] == "md_smoke_v1"


def test_direct_use_probe_preset_sets_validation_profile():
    request = _request(protocol={"preset": "md_direct_use_probe_v1", "steps": 5})

    assert request.task_type == "md"
    assert request.criteria_profile == "md_direct_use_validation_v1"
    assert request.protocol["preset"] == "md_direct_use_probe_v1"
    assert request.protocol["steps"] == 5
    assert request.ensembles() == ["nve", "nvt"]
    assert request.temperatures() == [300.0, 600.0, 900.0]


def test_npt_requires_explicit_stress_capability():
    request = _request(protocol={"ensembles": ["npt"], "steps": 1})

    with pytest.raises(StressCapabilityRequired):
        AseSimulationBackend().validate_request(request)


def test_npt_accepts_declared_stress_capability():
    request = _request(
        model={
            "model_path": ["model.ckpt"],
            "uncertainty_method": "none",
            "outputs": ["energy", "forces", "stress"],
        },
        protocol={"ensembles": ["npt"], "steps": 1},
    )

    AseSimulationBackend().validate_request(request)


def test_torchsim_batch_plan_is_first_class(monkeypatch):
    monkeypatch.setattr(TorchSimSimulationBackend, "validate_request", lambda self, request: None)
    request = _request(
        system={"init_structures": ["a.traj", "b.traj"], "start_indices": [0, 1], "batch": True},
        protocol={"ensembles": ["nve"], "temperature_K": [300], "steps": 2},
        backend_policy={"mode": "torchsim", "fallback": "none", "batch": True},
    )

    cases = TorchSimSimulationBackend().plan_cases(request)

    assert len(cases) == 1
    assert cases[0].backend == "torchsim"
    assert cases[0].batch is True
    assert cases[0].init_structures == ["a.traj", "b.traj"]


def test_lammps_backend_is_explicitly_not_implemented():
    request = _request(
        task={"type": "production_md"},
        backend_policy={"mode": "lammps", "fallback": "none"},
    )

    with pytest.raises(NotImplementedError):
        LammpsSimulationBackend().validate_request(request)


def test_mahalanobis_direct_use_guard_blocks_non_independent_reference(tmp_path):
    init = tmp_path / "init.traj"
    init.write_text("", encoding="utf-8")

    result = run_simulation(
        task={"type": "md", "criteria_profile": "md_direct_use_validation_v1"},
        system={"init_structures": [str(init)]},
        model={
            "model_path": ["model.ckpt"],
            "uncertainty_method": "mahalanobis",
            "reference_dataset": str(init),
            "reference_dataset_role": "production_trajectory",
        },
        protocol={"ensembles": ["nve"], "steps": 1},
        backend_policy={"mode": "ase", "fallback": "none"},
        out=str(tmp_path / "run"),
    )

    assert result["ok"] is False
    assert result["error_info"]["type"] == "ReferenceDatasetNotIndependent"
    assert result["decision"]["can_use_directly"] is False


def test_validate_simulation_result_pass_and_fail():
    passed = validate_simulation_result(
        result={
            "uncertainty_evidence": {"method": "none", "status": "not_used"},
            "cases": [
                {
                    "ok": True,
                    "steps_completed": 10,
                    "warning_steps": 0,
                    "outlier_steps": 0,
                    "case": {"label": "nve_300K_s0", "ensemble": "nve"},
                    "drift": {"etot_eV_per_atom_per_ps": 0.001},
                    "force": {"max_force_eV_A": {"max": 1.0}},
                    "structure": {"min_distance_A": {"min": 2.0}},
                }
            ],
        },
        criteria_profile="md_direct_use_validation_v1",
    )
    failed = validate_simulation_result(
        result={
            "uncertainty_evidence": {"method": "none", "status": "not_used"},
            "cases": [
                {
                    "ok": True,
                    "steps_completed": 10,
                    "warning_steps": 0,
                    "outlier_steps": 0,
                    "case": {"label": "nve_300K_s0", "ensemble": "nve"},
                    "drift": {"etot_eV_per_atom_per_ps": 1.0},
                    "force": {"max_force_eV_A": {"max": 1.0}},
                    "structure": {"min_distance_A": {"min": 2.0}},
                }
            ],
        },
        criteria_profile="md_direct_use_validation_v1",
    )

    assert passed["decision"]["can_use_directly"] is True
    assert failed["decision"]["can_use_directly"] is False


def test_case_result_reports_performance_metrics(tmp_path):
    summary_path = tmp_path / "simulation_summary.json"
    summary_path.write_text(
        """
{
  "steps_completed": 10,
  "walltime_sec": 2.0,
  "drift": {"elapsed_ps": 0.005},
  "structure": {"natoms": {"last": 4}},
  "performance": {"simulation_walltime_sec": 2.0, "steps_per_second": 5.0}
}
""".strip(),
        encoding="utf-8",
    )
    case = SimulationCaseSpec(
        case_id=0,
        label="nve_300K_s0",
        backend="ase",
        task_type="md",
        criteria_profile="md_smoke_v1",
        init_structures=["init.traj"],
        start_indices=[0],
        structure_indices=[0],
        ensemble="nve",
        temperature_K=300.0,
        pressure_GPa=None,
        steps=10,
        timestep_fs=0.5,
        integrator="verlet",
        seed=1234,
        run_dir=tmp_path,
        timeout_sec=60,
        model_paths=["model.ckpt"],
        reference_dataset=None,
        uncertainty_method="none",
        device="cpu",
        dtype=None,
    )

    result = case_result_from_completed(
        case=case,
        completed=subprocess.CompletedProcess(args=["simulate"], returncode=0),
        artifacts={
            "summary": str(summary_path),
            "subprocess_walltime_sec": 4.0,
        },
        manifest_filename="simulation_manifest.json",
        tool_name="run_simulation",
    )

    assert result["performance"]["simulation_walltime_sec"] == 2.0
    assert result["performance"]["subprocess_walltime_sec"] == 4.0
    assert result["performance"]["steps_per_second"] == 5.0
    assert result["performance"]["atom_steps"] == 40.0
    assert result["performance"]["atom_steps_per_second"] == 20.0
    assert result["performance"]["subprocess_steps_per_second"] == 2.5


def test_ase_physical_units_and_pressure_coupling():
    from ase import units

    backend = AseSimulationBackend()
    nvt = backend.plan_cases(_request(protocol={"timestep_fs": 0.25, "friction": 0.02}))[0]
    engine = backend.build_config(nvt)["simulator"]["engine"]
    assert engine["timestep"] == pytest.approx(0.25 * units.fs)
    assert engine["friction"] == pytest.approx(0.02 / units.fs)

    npt = backend.plan_cases(_request(
        model={"model_path": "model.ckpt", "stress_capable": True},
        protocol={
            "ensemble": "npt", "pressure_GPa": 1.25, "taut_fs": 50.0, "taup_fs": 500.0,
            "compressibility_GPa_inv": 0.008,
        },
    ))[0]
    engine = backend.build_config(npt)["simulator"]["engine"]
    assert engine["pressure_au"] == pytest.approx(1.25 * units.GPa)
    assert engine["compressibility_au"] == pytest.approx(0.008 / units.GPa)
    assert engine["taut"] == pytest.approx(50.0 * units.fs)
    assert engine["taup"] == pytest.approx(500.0 * units.fs)


@pytest.mark.parametrize("protocol", [
    {"ensembles": ["nve", "invalid"]}, {"timestep_fs": 0}, {"temperature_K": [float("nan")]},
    {"log_interval": 0}, {"ensemble": "nvt", "integrator": "verlet"},
])
def test_invalid_protocol_is_not_silently_truncated(protocol):
    with pytest.raises(ValueError):
        AseSimulationBackend().plan_cases(_request(protocol=protocol))


def test_stress_capability_requires_boolean_truth():
    request = _request(
        model={"model_path": "model.ckpt", "supports_stress": "false"},
        protocol={"ensembles": ["npt"]},
    )
    with pytest.raises(StressCapabilityRequired):
        AseSimulationBackend().plan_cases(request)


def test_summary_subsampling_observes_first_and_last_frames_without_recounting_warnings(tmp_path):
    from ase import Atoms
    from ase.calculators.emt import EMT
    from curator.simulate.callbacks.summary import SimulationSummaryWriter
    from curator.simulate.core.context import SimContext

    atoms = Atoms("H2", positions=[[0., 0., 0.], [0.8, 0., 0.]])
    atoms.calc = EMT()
    path = tmp_path / "summary.json"
    writer = SimulationSummaryWriter(path, interval=10, timestep_fs=0.5)
    ctx = SimContext(atoms=atoms)
    writer.on_sim_start(ctx)
    ctx.state.update(uncertainty=[{"is_warning": True}, {"is_warning": True}], uncertainty_step=1)
    ctx.step = 1
    writer.on_step(ctx)
    atoms.positions[1, 0] += 0.1
    ctx.step = 3
    writer.on_step(ctx)
    writer.on_sim_end(ctx)
    summary = json.loads(path.read_text())
    assert summary["warning_steps"] == 1
    assert summary["steps_completed"] == 2
    assert summary["sample_count"] == 2
    assert summary["drift"]["elapsed_ps"] == pytest.approx(0.001)
    assert summary["drift"]["etot_eV_per_atom_per_ps"] != 0
    atoms.positions[1] = atoms.positions[0]
    assert writer._min_distance(atoms) == 0


@pytest.mark.parametrize("change", [
    {"steps_completed": 0}, {"steps_requested": 3}, {"force": {}},
    {"structure": {}}, {"drift": {"etot_eV_per_atom_per_ps": float("nan")}},
    {"uncertainty_method": "ensemble"},
])
def test_incomplete_or_nonfinite_evidence_never_passes_direct_use(change):
    case = {
        "ok": True, "steps_completed": 2, "case": {"ensemble": "nve"},
        "drift": {"etot_eV_per_atom_per_ps": 0.001},
        "force": {"max_force_eV_A": {"max": 1.0}},
        "structure": {"min_distance_A": {"min": 1.3}},
    }
    case.update(change)
    report = validate_simulation_result(result={"cases": [case]})
    assert not report["decision"]["can_use_directly"]


def test_failed_subprocess_ignores_old_success_and_decodes_timeout_output(tmp_path):
    from curator.simulate.results import timeout_result

    case = AseSimulationBackend().plan_cases(_request(out=tmp_path))[0]
    summary = tmp_path / "old.json"
    summary.write_text('{"status": "completed", "steps_completed": 100}')
    result = case_result_from_completed(
        case=case, completed=subprocess.CompletedProcess(["simulate"], 1),
        artifacts={"summary": str(summary)}, manifest_filename="manifest.json", tool_name="simulate",
    )
    assert not result["ok"]
    assert result["summary"] == {}
    error = subprocess.TimeoutExpired(["simulate"], 1, stderr=b"timeout\xff")
    result = timeout_result(case=case, exc=error, artifacts={})
    assert result["error_info"]["type"] == "Timeout"
    assert "timeout" in (case.run_dir / "simulate_stderr.txt").read_text()


def test_torchsim_batched_virials_are_divided_by_per_frame_volume():
    import torch
    from curator.interface.torchsim import CuratorTorchSimAdapter

    class Adapter:
        outputs = None
        detach = True
        stress_scale = 2.0
        _voigt6_to_full = staticmethod(CuratorTorchSimAdapter._voigt6_to_full)

    cells = torch.cat([torch.eye(3), torch.eye(3) * 2.0])
    result = CuratorTorchSimAdapter._postprocess(
        Adapter(), {"virial": torch.ones(2, 6)}, {"cell": cells}, detach=True, to_cpu=True,
    )
    torch.testing.assert_close(result["stress"][0], -2.0 * torch.ones(3, 3))
    torch.testing.assert_close(result["stress"][1], -0.25 * torch.ones(3, 3))
    assert CuratorTorchSimAdapter._resolve_dtype("float64") is torch.float64


def test_torchsim_recipe_reads_state_without_attaching_an_ase_calculator(tmp_path):
    from types import SimpleNamespace

    from ase import Atoms
    from hydra.utils import instantiate

    from curator.api.config import prepare_config
    from curator.simulate.core.context import SimContext

    cfg = prepare_config(
        "simulate", {"run_path": str(tmp_path)}, overrides=["simulator=torchsim", "device=cpu"]
    )
    callbacks = cfg.simulator.callbacks
    assert not any(cb._target_.endswith(".CalculatorAssign") for cb in callbacks)
    summary = instantiate(next(cb for cb in callbacks if cb._target_.endswith(".SimulationSummaryWriter")))
    ctx = SimContext(atoms=Atoms("Ar"))
    summary.on_sim_start(ctx)
    for step in (1, 2):
        ctx.step = step
        ctx.state["sim_state"] = SimpleNamespace(energy=[-step], n_atoms=1)
        summary.on_step(ctx)
    summary.on_sim_end(ctx)

    payload = json.loads((tmp_path / "simulation_summary.json").read_text())
    assert payload["steps_completed"] == payload["callback_steps"] == 2
    assert payload["thermo"]["epot_eV"]["last"] == -2.0


def test_ase_calculator_adapter_can_drive_simulation_without_torch_parameters():
    from ase import Atoms
    from ase.calculators.emt import EMT

    from curator.model.adapter import ASECalculatorAdapter
    from curator.simulate.core.calculator import MLCalculator

    atoms = Atoms("Cu", cell=[3.6] * 3, pbc=True)
    atoms.calc = EMT()
    expected = atoms.get_potential_energy()
    atoms.calc = MLCalculator(model=ASECalculatorAdapter(EMT()), device="cpu")
    assert not atoms.calc.ase_data_reader.compute_neighbor_list
    assert atoms.get_potential_energy() == pytest.approx(expected)
    assert atoms.get_forces().shape == (1, 3)


def test_mlcalculator_uses_provider_radius_instead_of_guessing_a_cutoff():
    import torch

    from curator.simulate.core.calculator import MLCalculator

    model = torch.nn.Linear(1, 1)
    model.register_buffer("r_max", torch.tensor(6.25))
    assert MLCalculator(model, device="cpu").ase_data_reader.cutoff == 6.25
    with pytest.raises(ValueError, match="cutoff"):
        MLCalculator(torch.nn.Linear(1, 1), device="cpu")
