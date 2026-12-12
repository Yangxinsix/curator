"""Reproducible input and result metadata for the Torch CLI."""
from pathlib import Path

from curator.core.artifacts import git_revision, write_json
from curator.core.index import file_fingerprint


def _inputs(dm):
    paths = {}
    splits = {}
    for name, field in (("train", "train"), ("validation", "val"), ("test", "test")):
        ids = getattr(dm, field + "_idx", None)
        if ids is not None:
            splits[name] = [int(i) for i in ids]
        source = getattr(dm, field + "_path", None)
        if source is not None:
            paths[name] = source
    if getattr(dm, "datapath", None) is not None:
        paths["all"] = dm.datapath
    fingerprints = {}
    for name, source in paths.items():
        try:
            fingerprints[name] = file_fingerprint(source, allow_slice=getattr(dm, "data_type", "") == "Ase")
        except (OSError, ValueError, TypeError) as exc:
            # In-memory datasets and remote streams have no local file digest.
            fingerprints[name] = {"unavailable": str(exc)}
    stats = getattr(dm, "_stats", None)
    summary = None
    if stats is not None:
        summary = {k: v for k, v in stats.to_dict().items() if k != "fits"}
    return dict(splits=splits, sources=fingerprints, statistics=summary)


def save_training_manifest(config, dm, model, *, trainer=None, best_path=None):
    """Write once on rank zero, after restoring the actual model and fitting."""
    if trainer is not None and not trainer.is_global_zero:
        return
    import torch

    run = Path(config.run_path)
    if hasattr(dm, "domain_modules"):
        data = {name: _inputs(child) for name, child in dm.domain_modules.items()}
    else:
        data = _inputs(dm)
        if data["splits"]:
            path = run / "split.json"
            original = getattr(dm, "split_file", None)
            if original is None or Path(original).resolve() != path.resolve():
                write_json(path, data["splits"], atomic=True)
    if trainer is not None and trainer.checkpoint_callback is not None:
        best_path = trainer.checkpoint_callback.best_model_path or None
    calibration = {
        name: dict(scale=module.scale_by, shift=module.shift_by)
        for name, module in model.named_modules()
        if type(module).__name__ == "GlobalRescaleShift"
    }
    path = run / "training.log"
    reasons = []
    if path.is_file():
        with path.open(encoding="utf-8", errors="replace") as stream:
            reasons = list(dict.fromkeys(line.strip() for line in stream if "falling back" in line.lower()))
    write_json(run / "manifest.json", {
        "backend": "torch", "torch_version": str(torch.__version__), "commit": git_revision(),
        "config": "config.yaml", "seed": config.get("seed"),
        "dtype": str(next(model.parameters(), torch.empty(0)).dtype),
        "precision": str(trainer.precision) if trainer is not None else None,
        "units": {"energy": "eV", "forces": "eV/angstrom", "stress": "eV/angstrom^3"},
        "energy_derivative_scaling_version": getattr(model, "energy_derivative_scaling_version", None),
        "calibration": calibration, "data": data, "fallback": reasons,
        "global_step": int(trainer.global_step) if trainer is not None else None,
        "best_model_path": str(Path(best_path).resolve()) if best_path else None,
    }, atomic=True)
