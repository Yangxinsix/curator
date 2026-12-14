"""Foundation model metadata, local registry parsing and candidate filters."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Sequence

from ase.data import atomic_numbers as ase_atomic_numbers
from ase.data import chemical_symbols as ase_chemical_symbols

from curator.model.adapter import (
    ExternalModelSpec,
    format_external_model_spec,
    parse_bool,
    parse_external_model_spec,
)


_BACKEND_GROUPS: Dict[str, set[str]] = {
    "allegro": {"allegro", "allegro_net"},
    "nequip": {"nequip", "nequip_hf", "nequip_net"},
}


_TRAINABLE: Dict[str, Optional[bool]] = {
    "energy": True,
    "forces": True,
    "stress": None,
    "periodic": True,
    "features": True,
    "finetune": True,
    "ase_calculator": True,
    "representation": True,
    "simulation_probe": True,
}
_CAPABILITY_KEYS = tuple(_TRAINABLE)
_FEATURES = dict(_TRAINABLE, finetune=False, ase_calculator=None, representation=False, simulation_probe=None)
_CALCULATOR = dict(_TRAINABLE, stress=True, features=False, finetune=False, representation=False, simulation_probe=None)

# Keep each scheme independent when a caller overrides its declared capabilities.
_SCHEME_CAPABILITIES: Dict[str, Dict[str, Optional[bool]]] = {
    "mace": _TRAINABLE.copy(),
    "nequip": _TRAINABLE.copy(),
    "nequip_hf": _TRAINABLE.copy(),
    "nequip_net": _TRAINABLE.copy(),
    "matgl": dict(_TRAINABLE, stress=False, simulation_probe=None),
    "esen": _FEATURES.copy(),
    "orb": _CALCULATOR.copy(),
    "mattersim": dict(_CALCULATOR, simulation_probe=True),
    "sevennet": dict(_CALCULATOR, simulation_probe=True),
    "eqv2": _CALCULATOR.copy(),
    "allegro": _FEATURES.copy(),
    "allegro_net": dict(_FEATURES, representation=True),
}


_POTENTIAL_TOKENS = (
    "pes",
    "potential",
    "force-field",
    "forcefield",
    "mace",
    "nequip",
    "allegro",
    "orb",
    "mattersim",
    "sevennet",
    "eqv2",
    "equiformer",
)


@dataclass
class FoundationModelEntry:
    id: str
    adapter_spec: str
    backend: str
    aliases: list[str]
    source: str
    capabilities: Dict[str, Optional[bool]]
    description: Optional[str] = None
    elements: Optional[list[str]] = None
    tags: Optional[list[str]] = None
    priority: int = 100


def _declared_capabilities(spec: ExternalModelSpec) -> Dict[str, Optional[bool]]:
    capabilities = {key: None for key in _CAPABILITY_KEYS}
    capabilities.update(_SCHEME_CAPABILITIES.get(spec.scheme, {}))
    if spec.scheme == "matgl":
        calculator = parse_bool(spec.params.get("as_calculator"), False)
        if calculator:
            capabilities.update(_CALCULATOR)
        capabilities["forces"] = parse_bool(spec.params.get("calc_forces"), True)
        capabilities["stress"] = parse_bool(spec.params.get("calc_stresses"), calculator)
    return capabilities


def _infer_capabilities_from_model_name(
    model_id: str,
    adapter_spec: str,
    tags: Optional[Sequence[str]] = None,
) -> Dict[str, Optional[bool]]:
    text = " ".join([model_id, adapter_spec, *(tags or [])]).lower()
    is_potential = any(token in text for token in _POTENTIAL_TOKENS)
    property_tokens = ("eform", "bandgap", "band-gap", "formation", "property")
    is_property_only = any(token in text for token in property_tokens) and not is_potential
    if is_property_only:
        return {
            "forces": False,
            "stress": False,
            "ase_calculator": False,
            "simulation_probe": False,
        }
    return {}


def _looks_like_potential_entry(entry: FoundationModelEntry) -> bool:
    text = " ".join(
        [
            entry.id,
            entry.adapter_spec,
            entry.description or "",
            *(entry.tags or []),
        ]
    ).lower()
    if any(token in text for token in _POTENTIAL_TOKENS):
        return True
    if any(token in text for token in ("eform", "bandgap", "band-gap", "formation")):
        return False
    return entry.capabilities.get("forces") is True


def _entry_from_adapter_spec(
    model_id: str,
    adapter_spec: str,
    *,
    aliases: Optional[Sequence[str]] = None,
    source: str = "registry",
    description: Optional[str] = None,
    elements: Optional[Sequence[str]] = None,
    tags: Optional[Sequence[str]] = None,
    capabilities: Optional[Mapping[str, Any]] = None,
    priority: int = 100,
) -> Optional[FoundationModelEntry]:
    parsed = parse_external_model_spec(adapter_spec)
    if parsed is None:
        return None
    declared = _declared_capabilities(parsed)
    inferred = _infer_capabilities_from_model_name(model_id, adapter_spec, tags)
    declared.update(inferred)
    if capabilities:
        for key, value in capabilities.items():
            declared[str(key)] = None if value is None else bool(value)
    return FoundationModelEntry(
        id=str(model_id),
        adapter_spec=format_external_model_spec(parsed),
        backend=parsed.scheme,
        aliases=[str(alias) for alias in aliases or []],
        source=source,
        capabilities=declared,
        description=description,
        elements=[str(element) for element in elements] if elements is not None else None,
        tags=[str(tag) for tag in tags] if tags is not None else None,
        priority=int(priority),
    )


def _load_registry_entries(registry_path: Optional[str]) -> list[FoundationModelEntry]:
    if registry_path is None:
        return []
    path = Path(registry_path).expanduser()
    payload = json.loads(path.read_text(encoding="utf-8"))
    raw_models = payload.get("models", payload) if isinstance(payload, dict) else {}
    entries: list[FoundationModelEntry] = []
    if not isinstance(raw_models, dict):
        return entries
    for key, value in raw_models.items():
        if isinstance(value, str):
            entry = _entry_from_adapter_spec(str(key), value, source=f"registry:{path}")
            if entry is not None:
                entries.append(entry)
        elif isinstance(value, dict) and isinstance(value.get("adapter_spec"), str):
            entry = _entry_from_adapter_spec(
                str(key),
                str(value["adapter_spec"]),
                aliases=value.get("aliases"),
                source=str(value.get("source", f"registry:{path}")),
                description=value.get("description"),
                elements=value.get("elements"),
                tags=value.get("tags"),
                capabilities=value.get("capabilities"),
                priority=int(value.get("priority", 100)),
            )
            if entry is not None:
                entries.append(entry)
    return entries


def _normalize_elements(elements: Optional[Sequence[str]]) -> list[str]:
    if elements is None:
        return []
    normalized = []
    for element in elements:
        token = str(element).strip()
        if token:
            normalized.append(token)
    return normalized


def _normalize_requirements(require: Optional[Mapping[str, Any]]) -> Dict[str, bool]:
    if require is None:
        return {}
    return {str(key): bool(value) for key, value in require.items()}


def _check_requirements(
    capabilities: Mapping[str, Optional[bool]],
    require: Mapping[str, bool],
) -> tuple[list[str], list[str]]:
    failures = []
    warnings = []
    for key, required in require.items():
        if not required:
            continue
        actual = capabilities.get(key)
        if actual is False:
            failures.append(key)
        elif actual is None:
            warnings.append(f"Capability {key!r} is not declared; run with probe=True or audit before relying on it.")
    return failures, warnings


def _elements_supported(requested: Sequence[str], supported: Optional[Sequence[str]]) -> tuple[bool, list[str]]:
    if not requested or supported is None:
        return True, []
    supported_set = {str(item) for item in supported}
    missing = []
    for item in requested:
        if item in supported_set:
            continue
        if item.isdigit():
            z = int(item)
            if z < len(ase_chemical_symbols) and ase_chemical_symbols[z] in supported_set:
                continue
        if item in ase_atomic_numbers and str(ase_atomic_numbers[item]) in supported_set:
            continue
        missing.append(item)
    return not missing, missing


def _entry_to_dict(entry: FoundationModelEntry) -> Dict[str, Any]:
    return {
        "id": entry.id,
        "adapter_spec": entry.adapter_spec,
        "backend": entry.backend,
        "aliases": list(entry.aliases),
        "source": entry.source,
        "capabilities": dict(entry.capabilities),
        "description": entry.description,
        "elements": None if entry.elements is None else list(entry.elements),
        "tags": [] if entry.tags is None else list(entry.tags),
        "priority": entry.priority,
    }


def _candidate_rejection_reasons(
    entry: FoundationModelEntry,
    *,
    elements: Sequence[str],
    require: Mapping[str, bool],
    backend: Optional[str],
    potential_only: bool,
) -> tuple[list[str], list[str]]:
    reasons: list[str] = []
    warnings: list[str] = []
    allowed_backends = _BACKEND_GROUPS.get(backend, {backend}) if backend is not None else None
    if allowed_backends is not None and entry.backend not in allowed_backends:
        reasons.append(f"backend {entry.backend!r} does not match requested backend {backend!r}")
    if potential_only and not _looks_like_potential_entry(entry):
        reasons.append("not identified as a PES / interatomic potential model")

    requirement_failures, requirement_warnings = _check_requirements(entry.capabilities, require)
    reasons.extend(f"requires unsupported capability {item!r}" for item in requirement_failures)
    warnings.extend(requirement_warnings)

    if elements and entry.elements is not None:
        supported, missing = _elements_supported(elements, entry.elements)
        if not supported:
            reasons.append("missing requested elements: " + ", ".join(missing))
    return reasons, warnings
