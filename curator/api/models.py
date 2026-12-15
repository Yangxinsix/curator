"""Offline model discovery and inspection, and explicit loading for Torch inference."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from torch import nn


def list_models(*, elements: Sequence[str] | None = None, backend: str | None = None,
                require: Mapping[str, bool] | None = None) -> dict:
    """Filter the built-in potential catalog without downloading or probing models.

    A missing capability or element list is unknown. Such candidates are retained
    with warnings, unlike models explicitly known to be incompatible.
    """
    from curator.model.foundation import list_foundation_models
    from curator.model.foundation.registry import _CAPABILITY_KEYS

    if require is not None:
        if not isinstance(require, Mapping) or not all(
            isinstance(key, str) and isinstance(value, bool) for key, value in require.items()
        ):
            raise TypeError("require must map capability names to booleans.")
        unknown = set(require).difference(_CAPABILITY_KEYS)
        if unknown:
            raise ValueError(f"Unknown capabilities {sorted(unknown)}. Choose from {', '.join(_CAPABILITY_KEYS)}.")
    result = list_foundation_models(
        elements=[elements] if isinstance(elements, str) else elements,
        backend=backend, require=require, include_dynamic=False,
    )
    if result["filters"]["elements"] and any(row["elements"] is None for row in result["candidates"]):
        result["warnings"].append("Element support is unverified for candidates with no declared elements.")
    return result


def _external_info(name: str) -> dict:
    from curator.model.adapter import is_external_model_spec, parse_external_model_spec
    from curator.model.foundation.registry import _declared_capabilities

    for entry in list_models()["candidates"]:
        if name in (entry["id"], entry["adapter_spec"], *entry["aliases"]):
            return dict(entry, kind="foundation")
    if is_external_model_spec(name):
        spec = parse_external_model_spec(name)
        return dict(kind="adapter", adapter_spec=name, backend=spec.scheme,
                    capabilities=_declared_capabilities(spec))
    raise FileNotFoundError(f"No local model or registered foundation model named {name!r}.")


def _run_checkpoint(run: Path, metadata: dict, training: dict) -> Path:
    """Honor a recorded selection, including a completed run with only a last checkpoint."""
    if metadata.get("backend") == "jax" or (not metadata and (run / "checkpoints/best.npz").is_file()):
        from curator.backends.jax import checkpoint

        return checkpoint.resolve(run)

    artifacts = training.get("artifacts", {})
    if "best_checkpoint" in artifacts:
        selected = artifacts["best_checkpoint"]
        if selected is None and training.get("status") == "completed":
            selected = artifacts.get("last_checkpoint")
        if not selected:
            raise FileNotFoundError(f"No selected model in {run}.")
        return run / selected

    from curator.utils import find_best_model

    best = find_best_model(run)
    if best:
        return best[0]
    for name in ("best_model.pth", "compiled_model.pt"):
        if (run / name).is_file():
            return run / name
    raise FileNotFoundError(f"No model found in run directory {run}.")


def _deployment_info(path: Path) -> dict:
    """Validate a deployment file without unpickling any Torch payload."""
    if path.suffix == ".json":
        from curator.simulate.lammps_package import read_manifest

        package = read_manifest(path)
        return dict(
            kind="lammps", format="lammps", version=package["version"], backend=package["backend"],
            path=str(path), architecture=package.get("family"), species=package["species"],
            model_species=package.get("model_species", package["species"]), cutoff=package["cutoff"],
            dtype=package.get("dtype", "float32"), capabilities=package["capabilities"], runtime=package["runtime"],
            parameter_sha256=package.get("parameter_sha256"), fallback=package.get("fallback", {}).get("backend"),
        )

    from curator.model.descriptor.cdesc import read_cdesc

    raw = read_cdesc(path)
    return dict(
        kind="cdesc", format="cdesc", version=raw["version"], backend="native_cuda",
        path=str(path), size_bytes=path.stat().st_size, architecture=raw["model_kind"],
        species=raw["species"], cutoff=raw["fields"]["cutoff"].item(), dtype="float32",
        parameter_sha256=raw["parameter_sha256"],
    )


def _model_info(model: str | Path) -> dict:
    if isinstance(model, str):
        if not model.strip():
            raise ValueError("Expected a nonempty model name or path.")
        scheme, separator, _ = model.partition(":")
        if separator and "/" not in scheme and not Path(model).drive:
            return _external_info(model)
    path = Path(model).expanduser().resolve()
    info = {}
    # A run can also contain an exported package. Keep checkpoint selection
    # for run directories, and accept the explicit model.json in either case.
    if path.is_dir() and not (path / "manifest.json").is_file() and (path / "model.json").is_file():
        path = path / "model.json"
    if path.is_dir():
        from curator.core.artifacts import read_json, training_section

        manifest = path / "manifest.json"
        metadata = read_json(manifest) if manifest.is_file() else {}
        if not isinstance(metadata, dict):
            raise ValueError(f"Expected a JSON object in {manifest}.")
        training = training_section(metadata)
        info = dict(kind="run", run_path=str(path), training_status=training.get("status"),
                    monitor=training.get("monitor"), dtype=metadata.get("dtype"), units=metadata.get("units"))
        selected = _run_checkpoint(path, metadata, training).resolve()
        if not selected.is_relative_to(path):
            raise ValueError(f"Checkpoint outside run directory {path}. Pass its trusted path explicitly.")
        path = selected
    elif isinstance(model, str) and not path.exists() and not Path(model).is_absolute():
        return _external_info(model)
    if not path.is_file():
        raise FileNotFoundError(f"Model file not found: {path}")
    if path.suffix in {".json", ".cdesc"}:
        return _deployment_info(path)
    if path.suffix.lower() == ".mlirbc":
        raise ValueError("Inspect the LAMMPS model.json manifest or package directory for this StableHLO payload.")
    kind = {".pt": "compiled", ".pth": "checkpoint", ".ckpt": "checkpoint", ".npz": "jax"}.get(path.suffix)
    if kind is None:
        raise ValueError(f"Expected a .ckpt, .pth, .pt, .npz, .cdesc or LAMMPS model, got {path}.")
    info.setdefault("kind", kind)
    info.update(path=str(path), size_bytes=path.stat().st_size, backend="jax" if kind == "jax" else "torch",
                format="torchscript" if kind == "compiled" else kind)
    if kind == "jax":
        from curator.backends.jax import checkpoint

        try:
            data = checkpoint.metadata(path)
            spec = data["model"]
            if not isinstance(spec, dict) or not isinstance(spec.get("representation", spec), dict):
                raise ValueError("Missing model configuration.")
        except (KeyError, TypeError, ValueError, AttributeError) as exc:
            raise ValueError(f"Invalid Curator JAX checkpoint metadata in {path}: {exc}") from exc
        info.update(format=data["format"], architecture=spec.get("name", "painn"), dtype=data.get("dtype"),
                    cutoff=spec.get("representation", spec).get("cutoff"), domains=spec.get("domains"),
                    species=spec.get("species"), weights_only=data.get("weights_only", False))
    return info


def _model_cutoff(model: nn.Module) -> float | None:
    """Return a neighbor radius covering each ensemble member."""
    from curator.layer.utils import find_layer_by_name_recursive
    from curator.model import EnsembleModel
    from curator.model.foundation import _infer_cutoff

    if isinstance(model, EnsembleModel):
        cutoffs = [_model_cutoff(member) for member in model.models]
        return max(cutoffs) if cutoffs and None not in cutoffs else None
    value = _infer_cutoff(model)
    if value is None:
        value = find_layer_by_name_recursive(model, "cutoff")
    return float(value) if value is not None else None


def _module_info(model: nn.Module) -> dict:
    from curator.model.foundation import _infer_supported_elements

    outputs = [str(name) for name in getattr(model, "model_outputs", []) or []]
    parameter = next(model.parameters(), None)
    if parameter is None:
        parameter = next((t for t in model.buffers() if t.is_floating_point()), None)
    return dict(
        loaded=True, model_class=type(model).__name__, num_parameters=sum(p.numel() for p in model.parameters()),
        dtype=str(parameter.dtype) if parameter is not None else None, cutoff=_model_cutoff(model),
        model_outputs=outputs, elements=_infer_supported_elements(model),
        capabilities={key: key in outputs for key in ("energy", "forces", "stress")} if outputs else {},
    )


def inspect_model(model, *, load: bool = False) -> dict:
    """Describe a catalog entry, local file, run directory, ensemble or in-memory module.

    By default Torch files are identified by filename and run metadata only.
    Set load=True only for trusted local Torch files. Loading can execute Python
    code from the checkpoint. JAX inspection reads only non-pickle NPZ metadata.
    LAMMPS package checksums and raw CDESC files are verified without unpickling.
    """
    if not isinstance(load, bool):
        raise TypeError("load must be a boolean.")
    result = dict(ok=True, status="completed", loaded=False)
    if isinstance(model, (list, tuple)):
        if not model:
            raise ValueError("Expected at least one model.")
        members = [inspect_model(item, load=load) for item in model]
        result.update(kind="ensemble", members=members, loaded=all(m["loaded"] for m in members))
    elif isinstance(model, (str, Path)):
        result.update(_model_info(model))
        if load:
            if result["backend"] != "torch":
                raise ValueError("load=True is only supported for trusted local Torch models.")
            result.update(_module_info(load_model(Path(result["path"]))))
    else:
        from torch import nn

        if not isinstance(model, nn.Module):
            raise TypeError("Expected a model path, catalog name or torch.nn.Module.")
        result.update(kind="module", backend="torch", **_module_info(model))
    return result


def load_model(model, *, device="cpu") -> nn.Module:
    """Load trusted Torch files, external model IDs or modules for inference.

    A list builds a Curator ensemble. Existing modules move to the requested
    device and enter evaluation mode in place. External adapters can download
    weights. Only load files and adapter sources you trust.
    """
    from torch import nn
    from curator.core.artifacts import as_list

    members = []
    for item in as_list(model):
        if isinstance(item, nn.Module):
            module = item.to(device)
        elif isinstance(item, (str, Path)):
            from curator.utils import load_model as load_torch

            info = _model_info(item)
            if info["kind"] in {"lammps", "cdesc"}:
                raise ValueError("Inspect deployment artifacts with inspect_model. Use the original checkpoint for prediction.")
            if info["backend"] == "jax":
                raise ValueError("Use the JAX evaluation backend for JAX checkpoints.")
            source = info["adapter_spec"] if "adapter_spec" in info else Path(info["path"])
            module = load_torch(source, device=device)
        else:
            raise TypeError("Expected a model path, catalog name or torch.nn.Module.")
        members.append(module)
    if not members:
        raise ValueError("Expected at least one model.")
    if len(members) == 1:
        return members[0].eval()

    from curator.model import EnsembleModel

    if any(not hasattr(m, "model_outputs") for m in members):
        raise ValueError("Each ensemble member must declare model_outputs.")
    return EnsembleModel(members).eval()
