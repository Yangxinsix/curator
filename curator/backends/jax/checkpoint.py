"""Portable, non-pickle NPZ checkpoints for one JAX model and optimizer."""

import json
import os
from pathlib import Path

import jax
import numpy as np

from curator.core.artifacts import to_jsonable

LEGACY_FORMAT = "curator.jax.painn.v1"
FORMAT = "curator.jax.v2"


def resolve(path, name="best"):
    path = Path(path).expanduser()
    if path.is_dir():
        path = path / "checkpoints" / (name + ".npz")
    if path.suffix != ".npz":
        raise ValueError("JAX requires a Curator JAX run directory or .npz checkpoint")
    return path


def save(path, metadata, params, ema, state):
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


def restore(path, model, dtype, tx=None, *, raw=False):
    """Evaluation defaults to EMA. Resume reconstructs the optimizer from its schema."""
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
