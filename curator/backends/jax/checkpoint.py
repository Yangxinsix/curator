"""Portable, non-pickle NPZ checkpoints for one JAX model and optimizer."""

import json
import os
from pathlib import Path
import shutil

import numpy as np

from curator.core.artifacts import read_json, to_jsonable, training_section

LEGACY_FORMAT = "curator.jax.painn.v1"
FORMAT = "curator.jax.v2"


def resolve(path, name="best"):
    path = Path(path).expanduser()
    if path.is_dir():
        manifest = path / "manifest.json"
        record = training_section(read_json(manifest), backend="jax") if manifest.is_file() else {}
        artifacts = record.get("artifacts", {})
        key = name + "_checkpoint"
        if key in artifacts:
            source = artifacts[key]
            if source is None and name == "best" and record.get("status") == "completed":
                source = artifacts.get("last_checkpoint")
            if not source:
                raise FileNotFoundError(f"No {name} JAX checkpoint for this run in {path}")
            path = path / source
        else:
            path = path / "checkpoints" / (name + ".npz")
    if path.suffix != ".npz":
        raise ValueError("JAX requires a Curator JAX run directory or .npz checkpoint")
    return path


def save(path, metadata, params, ema, state):
    import jax

    arrays = {"metadata": json.dumps(to_jsonable(metadata), allow_nan=False)}
    for prefix, weights in (("raw", params), ("ema", ema)):
        arrays.update({f"{prefix}.{name}": value for name, value in weights.items()})
    arrays.update({f"opt.{i}": x for i, x in enumerate(jax.tree.leaves(state))})
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        with tmp.open("wb") as file:
            np.savez(file, **arrays)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def metadata(path):
    with np.load(path, allow_pickle=False) as archive:
        info = json.loads(str(archive["metadata"]))
    if info.get("format") not in (FORMAT, LEGACY_FORMAT) or info["calibration"]["version"] != 1:
        raise ValueError(f"Unsupported JAX checkpoint format or calibration in {path}")
    return info


def carry_best(source, destination, identity, progress):
    """A neighboring best.npz must belong to the run being resumed."""
    if not source.is_file():
        return False
    candidate = metadata(source)
    verify_resume(candidate, identity)
    previous = candidate["progress"]
    if (previous.get("best") != progress["best"] or previous["step"] > progress["step"]
            or previous.get("best_validation") != progress.get("best_validation")):
        raise ValueError("best.npz does not match the resumed checkpoint's validation history")
    if source.resolve() != destination.resolve():
        shutil.copyfile(source, destination)
    return True


def restore(path, model, dtype, tx=None, *, raw=False):
    """Evaluation defaults to EMA. Resume reconstructs the optimizer from its schema."""
    import jax

    with np.load(path, allow_pickle=False) as archive:
        def array(key, shape, expected_dtype):
            value = archive[key]
            if value.shape != shape or value.dtype != expected_dtype:
                raise ValueError(f"Incompatible checkpoint array {key} in {path}")
            return jax.device_put(value)

        def parameters(prefix):
            return {name: array(prefix + name, shape, dtype) for name, shape in model.shapes().items()}

        if tx is None:
            return parameters("raw." if raw else "ema.")
        ema = parameters("ema.")
        params = parameters("raw.")
        leaves, tree = jax.tree.flatten(tx.init(params))
        slots = [array(f"opt.{i}", x.shape, x.dtype) for i, x in enumerate(leaves)]
        return params, ema, jax.tree.unflatten(tree, slots)


def _model_identity(spec):
    """MACE operator choice does not affect its parameters or optimizer slots."""
    if not isinstance(spec, dict) or spec.get("name") != "mace":
        return spec
    wrapper = spec.get("wrapper")
    if isinstance(wrapper, dict):
        wrapper = {k: v for k, v in wrapper.items() if k != "backend"} or None
    return dict(spec, wrapper=wrapper)


def verify_resume(saved, identity):
    """Compare data order, model, targets and optimizer before restoring slots."""
    if saved.get("weights_only") or "progress" not in saved:
        raise ValueError("A weights-only checkpoint cannot resume training. Use model_path instead.")
    if saved["format"] == LEGACY_FORMAT:
        from dataclasses import asdict
        from .tasks.objectives import from_config

        targets, _ = from_config({})
        saved = {
            **saved, "format": FORMAT,
            "weights": dict(zip(("energy", "forces"), saved["weights"])),
            "targets": [asdict(t) for t in targets],
            "calibration": {"atomic_energies": None, **saved["calibration"]},
            "settings": dict(saved["settings"], warmup_steps=0, gamma=None, devices=1,
                             accumulation=1, optimizer_groups=None, amsgrad=False),
            "sampler": dict(saved["sampler"], bucket_width=None, bucket_by_pbc=False,
                            weight=1., distillation=None, sampling=None),
        }
    # Early v2 archives predate the optional Hessian row sampler. An omitted
    # field means no sampler and must never match an active sampling policy.
    sampler = saved["sampler"]
    if isinstance(sampler.get("batch_size"), int):
        sampler = {"sampling": None, **sampler}
    else:
        sampler = {name: {"sampling": None, **spec} for name, spec in sampler.items()}
    saved = {**saved, "sampler": sampler}
    # Earlier checkpoints did not record the lower bound on stopping.
    if "reporting" not in saved and "min_epochs" in identity.get("settings", {}):
        saved["settings"] = {"min_epochs": identity["settings"]["min_epochs"], **saved["settings"]}
    for key, value in to_jsonable(identity).items():
        previous = saved.get(key)
        if key == "model":
            previous, value = _model_identity(previous), _model_identity(value)
        if previous != value:
            raise ValueError(f"Cannot resume JAX checkpoint: {key} changed")
