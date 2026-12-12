"""List, resolve and optionally probe external Curator foundation models."""

from __future__ import annotations

from dataclasses import asdict, replace
import os
from pathlib import Path
import sys
from typing import Any, Dict, Mapping, Optional, Sequence
from urllib.request import urlopen

from curator.data import properties
from curator.model.adapter import (
    ExternalModelSpec,
    format_external_model_spec,
    is_external_model_spec,
    load_external_model,
    parse_bool,
    parse_external_model_spec,
    registered_adapter_schemes,
)

# Retain the existing import paths for registry providers, adapters and test doubles.
from .catalog import (
    _allegro_net_entry,
    _builtin_model_entries,
    _eqv2_entry,
    _mace_entry,
    _mattersim_entry,
    _nequip_net_entry,
    _orb_entry,
    _sevennet_entry,
)
from .discovery import (
    _discover_allegro_net_entries,
    _discover_github_matgl_entries,
    _discover_hf_eqv2_entries,
    _discover_hf_matgl_entries,
    _discover_hf_nequip_entries,
    _discover_nequip_net_entries,
    _discover_orb_github_entries,
    _select_nequip_hf_artifact,
)
from .registry import (
    FoundationModelEntry,
    _BACKEND_GROUPS,
    _CAPABILITY_KEYS,
    _SCHEME_CAPABILITIES,
    _candidate_rejection_reasons,
    _check_requirements,
    _declared_capabilities,
    _elements_supported,
    _entry_from_adapter_spec,
    _entry_to_dict,
    _infer_capabilities_from_model_name,
    _load_registry_entries,
    _looks_like_potential_entry,
    _normalize_elements,
    _normalize_requirements,
)
from .resources import (
    ErrorInfo,
    ResourceInfo,
    _base_result,
    _download_to_cache,
    _is_url,
    _looks_like_path,
    _safe_name,
    _sha256_file,
    _utc_now,
    _work_dir,
    _write_json,
)


__all__ = [
    "fetch_model",
    "list_foundation_models",
    "ErrorInfo",
    "ResourceInfo",
    "FoundationModelEntry",
]


def _discover_matgl_entries(timeout_sec: int = 10, limit: int = 64) -> tuple[list[FoundationModelEntry], list[str]]:
    entries, warnings = _discover_hf_matgl_entries(limit=limit)
    if entries:
        return entries, warnings
    fallback_entries, fallback_warnings = _discover_github_matgl_entries(timeout_sec=timeout_sec)
    return fallback_entries, [*warnings, *fallback_warnings]


def _model_entries(
    registry_path: Optional[str],
    *,
    include_builtin: bool = True,
    include_dynamic: bool = False,
    discovery_timeout_sec: int = 10,
    discovery_limit: int = 64,
) -> tuple[list[FoundationModelEntry], list[str]]:
    warnings: list[str] = []
    entries: list[FoundationModelEntry] = []
    if include_builtin:
        entries.extend(_builtin_model_entries())
    entries.extend(_load_registry_entries(registry_path))
    if include_dynamic:
        web = (discovery_timeout_sec, discovery_limit)
        hub = (discovery_limit,)
        for discover, args in (
            (_discover_matgl_entries, web),
            (_discover_orb_github_entries, web),
            (_discover_hf_eqv2_entries, hub),
            (_discover_nequip_net_entries, web),
            (_discover_allegro_net_entries, web),
            (_discover_hf_nequip_entries, hub),
        ):
            discovered, notices = discover(*args)
            entries.extend(discovered)
            warnings.extend(notices)

    deduped: dict[str, FoundationModelEntry] = {}
    specs_seen: set[str] = set()
    for entry in entries:
        if entry.backend not in registered_adapter_schemes():
            warnings.append(f"Skipping {entry.id!r}: backend {entry.backend!r} is not registered.")
            continue
        if entry.adapter_spec in specs_seen:
            continue
        specs_seen.add(entry.adapter_spec)
        deduped[entry.id] = entry
    return sorted(deduped.values(), key=lambda item: (item.priority, item.id)), warnings


def _alias_map(
    registry_path: Optional[str],
    *,
    include_builtin: bool = True,
) -> Dict[str, str]:
    entries, _ = _model_entries(
        registry_path,
        include_builtin=include_builtin,
        include_dynamic=False,
    )
    aliases: Dict[str, str] = {}
    for entry in entries:
        for alias in (entry.id, *entry.aliases):
            aliases[str(alias)] = entry.adapter_spec
    return aliases


def _normalize_params(params: Optional[Mapping[str, Any]]) -> Dict[str, str]:
    if params is None:
        return {}
    return {str(key): str(value) for key, value in params.items() if value is not None}


def _resolve_adapter_spec(
    model_id: str,
    *,
    backend: Optional[str],
    resource: Optional[str],
    params: Optional[Mapping[str, Any]],
    registry_path: Optional[str],
) -> tuple[str, ExternalModelSpec, Optional[str]]:
    aliases = _alias_map(registry_path)
    params_dict = _normalize_params(params)
    alias_used: Optional[str] = None

    if model_id in aliases:
        alias_used = model_id
        raw_spec = aliases[model_id]
        if params_dict:
            parsed = parse_external_model_spec(raw_spec)
            if parsed is None:
                raise ValueError(f"Registry alias {model_id!r} does not contain a valid adapter spec.")
            parsed.params.update(params_dict)
            raw_spec = format_external_model_spec(parsed)
    elif backend is not None:
        raw_spec = format_external_model_spec(
            ExternalModelSpec(
                scheme=str(backend).strip().lower(),
                resource=str(resource if resource is not None else model_id),
                params=params_dict,
            )
        )
    else:
        raw_spec = model_id

    parsed = parse_external_model_spec(raw_spec)
    if parsed is None:
        known = ", ".join(registered_adapter_schemes())
        raise ValueError(
            "model_id must be an external adapter spec like 'mace:/path/model.pt', "
            "or pass backend/resource explicitly. Known backends: "
            + known
        )
    if not is_external_model_spec(raw_spec):
        known = ", ".join(registered_adapter_schemes())
        raise ValueError(f"Unsupported model backend {parsed.scheme!r}. Known backends: {known}")
    return raw_spec, parsed, alias_used


def _prepare_resource(
    spec: ExternalModelSpec,
    *,
    cache_dir: Optional[str],
    download: bool,
    expected_sha256: Optional[str],
    hash_resource: bool,
    timeout_sec: int,
) -> tuple[ExternalModelSpec, ResourceInfo, list[str]]:
    warnings: list[str] = []
    resource = spec.resource
    resolved_resource = resource
    cache_hit = False
    checksum: Optional[str] = None
    local_file_schemes = {"mace", "nequip", "allegro"}

    if _is_url(resource):
        if not download:
            warnings.append("Remote resource was left unresolved because download=False.")
            return spec, ResourceInfo("remote", resource, resolved_resource), warnings
        root = Path(cache_dir or os.environ.get("CURATOR_MODEL_CACHE", "~/.cache/curator/models")).expanduser()
        target, cache_hit = _download_to_cache(resource, root / spec.scheme, timeout_sec)
        resolved_resource = str(target.resolve())
        checksum = _sha256_file(target)
    else:
        candidate = Path(resource).expanduser()
        if candidate.exists():
            resolved_resource = str(candidate.resolve())
            if expected_sha256 is not None or hash_resource:
                checksum = _sha256_file(candidate)
        elif spec.scheme in local_file_schemes and _looks_like_path(resource):
            raise FileNotFoundError(f"Model resource path does not exist: {resource}")

    if expected_sha256 is not None:
        if checksum is None:
            checksum = _sha256_file(Path(resolved_resource))
        if checksum.lower() != expected_sha256.lower():
            raise ValueError(
                f"sha256 mismatch for {resource}: expected {expected_sha256}, got {checksum}"
            )

    prepared = replace(spec, resource=resolved_resource)
    kind = "url" if _is_url(resource) else "local" if Path(resolved_resource).exists() else "named"
    return prepared, ResourceInfo(kind, resource, resolved_resource, cache_hit, checksum), warnings


def _model_class_name(model: Any) -> str:
    return f"{model.__class__.__module__}.{model.__class__.__name__}"


def _infer_cutoff(model: Any) -> Optional[float]:
    candidates = (
        getattr(model, "cutoff", None),
        getattr(getattr(model, "representation", None), "cutoff", None),
        getattr(getattr(model, "model", None), "cutoff", None),
        getattr(getattr(getattr(model, "model", None), "representation", None), "cutoff", None),
    )
    for value in candidates:
        if value is not None:
            try:
                return float(value)
            except (TypeError, ValueError):
                pass
    return None


def _infer_supported_elements(model: Any) -> Optional[list[str]]:
    candidates = (
        getattr(model, "species", None),
        getattr(model, "type_names", None),
        getattr(getattr(model, "representation", None), "species", None),
        getattr(getattr(model, "representation", None), "type_names", None),
        getattr(getattr(model, "core_model", None), "element_types", None),
        getattr(getattr(model, "model", None), "element_types", None),
    )
    for value in candidates:
        if value is not None:
            return [str(item) for item in value]
    return None


def _probe_model(adapter_spec: str, device: str, capabilities: Dict[str, Optional[bool]]) -> Dict[str, Any]:
    model = load_external_model(adapter_spec, device=device)
    outputs = [str(item) for item in getattr(model, "model_outputs", [])]
    if outputs:
        capabilities["energy"] = capabilities["energy"] or properties.energy in outputs
        capabilities["forces"] = capabilities["forces"] or properties.forces in outputs
        capabilities["stress"] = properties.stress in outputs
    if hasattr(model, "readout_mlp") or hasattr(model, "final_layer"):
        capabilities["features"] = True

    try:
        num_parameters = int(sum(parameter.numel() for parameter in model.parameters()))
    except Exception:
        num_parameters = None

    return {
        "load_ok": True,
        "model_class": _model_class_name(model),
        "num_parameters": num_parameters,
        "cutoff": _infer_cutoff(model),
        "model_outputs": outputs,
        "supported_elements": _infer_supported_elements(model),
    }


def list_foundation_models(
    elements: Optional[Sequence[str]] = None,
    require: Optional[Mapping[str, Any]] = None,
    backend: Optional[str] = None,
    registry_path: Optional[str] = None,
    potential_only: bool = True,
    include_builtin: bool = True,
    include_dynamic: bool = False,
    discovery_timeout_sec: int = 10,
    discovery_limit: int = 64,
    out: Optional[str] = None,
) -> Dict[str, Any]:
    requested_elements = _normalize_elements(elements)
    requirements = _normalize_requirements(require)
    normalized_backend = str(backend).strip().lower() if backend else None
    entries, warnings = _model_entries(
        registry_path,
        include_builtin=include_builtin,
        include_dynamic=include_dynamic,
        discovery_timeout_sec=discovery_timeout_sec,
        discovery_limit=discovery_limit,
    )

    candidates: list[Dict[str, Any]] = []
    rejected: list[Dict[str, Any]] = []
    for entry in entries:
        reasons, candidate_warnings = _candidate_rejection_reasons(
            entry,
            elements=requested_elements,
            require=requirements,
            backend=normalized_backend,
            potential_only=potential_only,
        )
        payload = _entry_to_dict(entry)
        if candidate_warnings:
            payload["warnings"] = candidate_warnings
        if reasons:
            payload["reasons"] = reasons
            rejected.append(payload)
        else:
            candidates.append(payload)

    result: Dict[str, Any] = {
        "ok": True,
        "status": "completed",
        "requested_at": _utc_now(),
        "filters": {
            "elements": requested_elements,
            "require": requirements,
            "backend": normalized_backend,
            "potential_only": potential_only,
            "include_builtin": include_builtin,
            "include_dynamic": include_dynamic,
            "discovery_limit": discovery_limit,
        },
        "known_backends": registered_adapter_schemes(),
        "num_candidates": len(candidates),
        "num_rejected": len(rejected),
        "candidates": candidates,
        "rejected": rejected,
        "warnings": warnings,
    }
    if out is not None:
        out_path = Path(out).expanduser() / "foundation_model_candidates.json"
        _write_json(out_path, result)
        result["artifacts"] = {"candidates": str(out_path)}
    return result


def fetch_model(
    model_id: str,
    *,
    backend: Optional[str] = None,
    resource: Optional[str] = None,
    params: Optional[Mapping[str, Any]] = None,
    elements: Optional[Sequence[str]] = None,
    require: Optional[Mapping[str, Any]] = None,
    out: str = "model_fetch",
    cache_dir: Optional[str] = None,
    registry_path: Optional[str] = None,
    download: bool = True,
    expected_sha256: Optional[str] = None,
    hash_resource: bool = False,
    probe: bool = False,
    device: str = "cpu",
    timeout_sec: int = 300,
) -> Dict[str, Any]:
    """Resolve and optionally verify an external pretrained MLIP for Curator.

    The returned ``adapter_spec`` is intentionally compatible with Curator's
    existing ``load_models`` path, while the manifest carries the richer
    provenance and capability data needed by agent workflows.
    """
    started_at = _utc_now()
    adapter_hint = f"{backend or ''}:{resource or model_id}"
    work_dir = _work_dir(model_id, adapter_hint, out)
    manifest_path = work_dir / "model_manifest.json"

    try:
        raw_spec, parsed, alias_used = _resolve_adapter_spec(
            model_id,
            backend=backend,
            resource=resource,
            params=params,
            registry_path=registry_path,
        )
        work_dir = _work_dir(model_id, raw_spec, out)
        manifest_path = work_dir / "model_manifest.json"
        prepared, resource_info, resource_warnings = _prepare_resource(
            parsed,
            cache_dir=cache_dir,
            download=download,
            expected_sha256=expected_sha256,
            hash_resource=hash_resource,
            timeout_sec=timeout_sec,
        )
        adapter_spec = format_external_model_spec(prepared)
        capabilities = _declared_capabilities(prepared)
        requested_elements = _normalize_elements(elements)
        requirements = _normalize_requirements(require)
        failures, requirement_warnings = _check_requirements(capabilities, requirements)
        warnings = [*resource_warnings, *requirement_warnings]
        probe_result: Optional[Dict[str, Any]] = None

        if probe:
            try:
                probe_result = _probe_model(adapter_spec, device, capabilities)
            except Exception as exc:
                result = _base_result(
                    ok=False,
                    status="probe_failed",
                    model_id=model_id,
                    adapter_spec=adapter_spec,
                    manifest_path=manifest_path,
                    work_dir=work_dir,
                    error=ErrorInfo(type=exc.__class__.__name__, message=str(exc), recoverable=True),
                )
                result.update(
                    {
                        "requested_at": started_at,
                        "completed_at": _utc_now(),
                        "raw_adapter_spec": raw_spec,
                        "parsed_spec": asdict(prepared),
                        "resource": asdict(resource_info),
                        "capabilities": capabilities,
                        "warnings": warnings,
                    }
                )
                _write_json(manifest_path, result)
                return result

        if probe_result is not None:
            supported_ok, missing_elements = _elements_supported(
                requested_elements,
                probe_result.get("supported_elements"),
            )
            if not supported_ok:
                failures.append("elements")
                warnings.append(f"Requested elements are not supported by this model: {missing_elements}")

        requirement_failures, late_warnings = _check_requirements(capabilities, requirements)
        failures = list(dict.fromkeys([*failures, *requirement_failures]))
        warnings.extend(late_warnings)
        status = "ready" if probe else "resolved"
        ok = not failures
        if failures:
            status = "unsupported_requirement"

        result = _base_result(
            ok=ok,
            status=status,
            model_id=model_id,
            adapter_spec=adapter_spec,
            manifest_path=manifest_path,
            work_dir=work_dir,
            error=None
            if ok
            else ErrorInfo(
                type="UnsupportedRequirement",
                message="Unsupported requirements: " + ", ".join(sorted(set(failures))),
                recoverable=True,
            ),
        )
        result.update(
            {
                "requested_at": started_at,
                "completed_at": _utc_now(),
                "backend": prepared.scheme,
                "raw_adapter_spec": raw_spec,
                "parsed_spec": asdict(prepared),
                "alias_used": alias_used,
                "resource": asdict(resource_info),
                "capabilities": capabilities,
                "requirements": requirements,
                "elements": requested_elements,
                "probe": probe_result,
                "warnings": warnings,
                "environment": {
                    "python": sys.version.split()[0],
                },
            }
        )
        _write_json(manifest_path, result)
        return result
    except Exception as exc:
        result = _base_result(
            ok=False,
            status="failed",
            model_id=model_id,
            adapter_spec=None,
            manifest_path=manifest_path,
            work_dir=work_dir,
            error=ErrorInfo(type=exc.__class__.__name__, message=str(exc), recoverable=True),
        )
        result.update(
            {
                "requested_at": started_at,
                "completed_at": _utc_now(),
                "known_backends": registered_adapter_schemes(),
            }
        )
        _write_json(manifest_path, result)
        return result
