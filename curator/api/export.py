"""Checkpoint conversion and deployment for trusted model files.

Both APIs return JSON-compatible results. A preview validates the request and
plans filenames without reading model weights or creating output directories.
Use a fresh target file for each operation. Existing outputs are preserved.
"""

from __future__ import annotations

import math
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Mapping, Sequence

from ..core.artifacts import as_list, to_jsonable


_CONVERSION_SUFFIXES = {
    "update": "_converted",
    "upgrade-energy-scaling": "_scaling_v1",
    "e3nn-to-cueq": "_cueq",
    "cueq-to-e3nn": "_e3nn",
    "mace-to-curator": "_converted",
    "curator-to-mace": "_mace",
    "single-to-multi": "_multi",
    "multi-to-single": "_single",
}


def _check_target(target: Path, sources: Sequence[str | Path]) -> None:
    if target.is_dir():
        raise IsADirectoryError(f"Expected an output file, got directory {target}")
    for source in sources:
        if target.resolve() == Path(source).expanduser().resolve():
            raise ValueError(f"Choose a different output file to preserve the input {source}.")
    if target.exists():
        raise FileExistsError(f"Output already exists at {target}. Choose a new file.")


@contextmanager
def _output_file(target: Path):
    """Publish a complete model without replacing a concurrent writer's result."""
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=target.parent) as directory:
        staged = Path(directory) / target.name
        yield staged
        target.hardlink_to(staged)


def convert_checkpoint(
    model: str | Path,
    *,
    mode: str,
    out: str | Path | None = None,
    device: str = "cpu",
    domains: Sequence[str | int] | None = None,
    comparison_data: str | Path | None = None,
    comparison_report: str | Path | None = None,
    comparison_cutoff: float | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Convert one checkpoint and report the output file in artifacts.model.

    Modes include update, upgrade-energy-scaling, mace-to-curator, curator-to-mace,
    e3nn-to-cueq, cueq-to-e3nn, single-to-multi, and multi-to-single. Only the
    last mode accepts domain names or indices. Scaling upgrades also require
    comparison_data and produce a separate JSON comparison report.
    """
    mode = str(mode).strip().lower().replace("_", "-")
    if mode not in _CONVERSION_SUFFIXES:
        raise ValueError(f"Unknown conversion mode {mode!r}. Choose from {', '.join(_CONVERSION_SUFFIXES)}.")
    source = Path(model).expanduser()
    selectors = as_list(domains) or None
    if selectors and mode != "multi-to-single":
        raise ValueError("--domains is only valid with --multi-to-single.")
    scaling = mode == "upgrade-energy-scaling"
    if not scaling and any(arg is not None for arg in (comparison_data, comparison_report, comparison_cutoff)):
        raise ValueError("Comparison options require --upgrade-energy-scaling.")
    if scaling and not comparison_data:
        raise ValueError("--upgrade-energy-scaling requires --comparison-data and a single-domain model.")
    if comparison_cutoff is not None and (not math.isfinite(comparison_cutoff) or comparison_cutoff <= 0):
        raise ValueError("--comparison-cutoff must be finite and positive.")

    suffix = "_domains" if selectors and len(selectors) > 1 else _CONVERSION_SUFFIXES[mode]
    extension = ".model" if scaling and source.suffix == ".pt" else source.suffix
    target = Path(out).expanduser() if out is not None else source.with_name(f"{source.stem}{suffix}{extension}")
    _check_target(target, [source])
    artifacts = {"model": str(target)}
    result = {
        "ok": True, "status": "preview" if dry_run else "completed", "command": "convert",
        "mode": mode, "device": str(device), "source": str(source), "artifacts": artifacts,
    }
    if selectors:
        result["domains"] = selectors
    if scaling:
        report = Path(comparison_report).expanduser() if comparison_report else target.with_suffix(".comparison.json")
        _check_target(report, [source, target])
        artifacts["comparison_report"] = str(report)
        result["comparison_data"] = str(comparison_data)
        result["comparison_cutoff"] = comparison_cutoff
        result["warning"] = "Revalidate against independent labels before deployment. Fine-tuning may be needed."
    if dry_run:
        return result

    if scaling:
        from ..model.calibration_upgrade import upgrade_energy_scaling

        upgrade_energy_scaling(
            source, str(comparison_data), output_path=target, report_path=report, device=device, cutoff=comparison_cutoff,
        )
    else:
        with _output_file(target) as staged:
            if mode == "update":
                from ..model.checkpoint_upgrade import upgrade_checkpoint

                upgrade_checkpoint(ckpt_path=source, output_path=staged, device=device)
            else:
                _convert_model(source, staged, mode, device, selectors)
    return result


def _convert_model(source, target, mode, device, selectors):
    import torch

    from ..model import conversion
    from ..utils import load_model, load_models

    device = torch.device(device)
    if mode == "mace-to-curator":
        converted = conversion.load_official_mace_as_curator(source, device=device)
    elif mode in {"e3nn-to-cueq", "cueq-to-e3nn"}:
        from ..layer._cuequivariance_wrapper import IS_CUET_AVAILABLE

        if mode == "cueq-to-e3nn" and (not torch.cuda.is_available() or not IS_CUET_AVAILABLE):
            raise RuntimeError("Converting from cueq to e3nn requires cuequivariance with CUDA.")
        models = load_models(source, device=device, load_compiled=False)
        if len(models) != 1:
            raise ValueError("Cueq/e3nn conversion supports single-model checkpoints only.")
        convert = conversion.convert_e3nn_to_cueq if mode == "e3nn-to-cueq" else conversion.convert_cueq_to_e3nn
        converted = convert(models[0])
    else:
        model = load_model(source, device=device, load_compiled=False, load_weights_only=False)
        if mode == "single-to-multi":
            converted = conversion.convert_single_to_multi_domain(model)
        elif mode == "multi-to-single":
            converted = conversion.convert_multi_to_selected_domains(model, domains=selectors)
        else:
            converted = conversion.build_mace_from_curator(model)
    torch.save(converted, target)


def deploy(
    model: str | Path | Sequence[str | Path],
    *,
    format: str = "torchscript",
    out: str | Path | None = None,
    device: str = "cpu",
    load_weights_only: bool = False,
    cfg_path: str | Path | None = None,
    element_types: Sequence[str] | None = None,
    uncertainty: str | Mapping[str, Any] | None = None,
    dataset: str | Path | None = None,
    backend: str = "auto",
    head: int | None = None,
    reference_fallback: bool = True,
    max_atoms: int | None = None,
    max_edges: int | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Export one model or an ensemble to a file, defaulting to TorchScript.

    Use format="python-object" for Python simulation or format="mliap" with
    element_types in LAMMPS atom type order. Pass a method name or a complete
    uncertainty specification. Mahalanobis fitting requires a reference dataset.
    For a complete LAMMPS package use format="lammps" with a directory or a
    manifest filename. artifacts.model points to the published manifest.
    With format="lammps", backend="jax" exports a JAX run or NPZ directly.
    Use backend="pjrt" with max_atoms and max_edges for a fixed-capacity
    CUDA StableHLO package for pair_style curator/pjrt.
    The default auto backend converts single-domain JAX PaiNN to Torch.
    Use format="cdesc" for the raw tensor file in model species order.
    """
    from ..commands.deploy import (
        _check_cdesc_request, _check_jax_source, _resolve_target_path, deploy as export_model,
        resolve_uncertainty_spec,
    )
    from ..simulate.lammps_package.manifest import BACKENDS, JAX_BACKENDS, deployment_capacities

    paths = as_list(model)
    if not paths or not all(isinstance(path, (str, Path)) and str(path).strip() for path in paths):
        raise ValueError("Supply one or more model paths.")
    sources = [str(Path(path).expanduser()) if str(path).startswith("~") else str(path) for path in paths]
    format = format.strip().lower().replace("_", "-")
    if format not in {"torchscript", "python-object", "mliap", "cdesc", "lammps"}:
        raise ValueError("format must be torchscript, python-object, mliap, cdesc or lammps.")
    package = format == "lammps"
    if not package and (backend != "auto" or head is not None or not reference_fallback):
        raise ValueError("backend, head and reference_fallback require format='lammps'.")
    if backend not in BACKENDS:
        raise ValueError(f"Unknown LAMMPS backend {backend!r}.")
    capacities = deployment_capacities(backend, max_atoms, max_edges)
    if not reference_fallback and backend != "native_cuda":
        raise ValueError("Only native_cuda supports disabling reference fallback.")
    if head is not None and (type(head) is not int or head < 0 or backend not in {"auto", "mliap"}):
        raise ValueError("head must be a non-negative domain ID for ML-IAP.")
    cdesc = format == "cdesc"
    mliap = format == "mliap"
    python_object = format == "python-object"
    if isinstance(element_types, str) or (mliap and not element_types):
        raise ValueError("Supply --element-types as a list of symbols in LAMMPS type order.")
    target = Path(_resolve_target_path(
        str(out) if out is not None else "compiled_model.pt",
        lammps_mliap=mliap, python_object=python_object, lammps_desc=cdesc,
    )).expanduser()
    if package:
        from ..simulate.lammps_package import manifest_path

        target = manifest_path("lammps_model" if str(target) == "compiled_model.pt" else target)
    if not package or dry_run:
        _check_target(target, sources)
    cfg = None
    base_spec = None
    if cfg_path is not None:
        from omegaconf import OmegaConf

        from ..config_utils import read_user_config

        cfg = read_user_config(cfg_path, config_name="train", prune_targets=False)
        base_spec = OmegaConf.select(cfg, "deploy.uncertainty", default=None)
    spec = resolve_uncertainty_spec(
        base_spec=base_spec,
        override_spec=None if isinstance(uncertainty, str) else uncertainty,
        method=uncertainty if isinstance(uncertainty, str) else None,
        dataset=str(dataset) if dataset is not None else None,
        lammps_mliap=mliap or package, python_object=python_object,
    )
    if cdesc:
        _check_cdesc_request(sources, spec, element_types)
    if backend in JAX_BACKENDS:
        _check_jax_source(sources, load_weights_only)
    if backend not in {"auto", "mliap"} and (
        len(sources) > 1 or (spec or {}).get("method", "none") != "none"
    ):
        raise ValueError("Ensembles and uncertainty require the ML-IAP backend.")
    package_options = dict(backend=backend, head=head, reference_fallback=reference_fallback,
                           **capacities) if package else {}
    if not dry_run:
        options = dict(
            model_path=sources, device=device, load_weights_only=load_weights_only,
            cfg_path=cfg, lammps_mliap=mliap, python_object=python_object, lammps_desc=cdesc,
            element_types=list(element_types) if element_types else None, uncertainty_spec=spec,
        )
        if package:
            # The package writer stages all payloads and publishes the manifest last.
            export_model(target_path=str(target), target="lammps", replace_manifest=False,
                         **options, **package_options)
        else:
            with _output_file(target) as staged:
                export_model(target_path=str(staged), **options)
    if backend in JAX_BACKENDS:
        # Neither JAX executor publishes a second payload.
        package_options["reference_fallback"] = False
    return to_jsonable({
        "ok": True, "status": "preview" if dry_run else "completed", "command": "deploy",
        "format": format, "device": str(device), "sources": sources, "element_types": element_types,
        "load_weights_only": load_weights_only, "cfg_path": cfg_path, "uncertainty": spec,
        "artifacts": {"model": str(target)}, **package_options,
    })
