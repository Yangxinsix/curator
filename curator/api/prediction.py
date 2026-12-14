"""Single-point predictions on unlabeled ASE structures."""

from __future__ import annotations

import json
import os
from collections.abc import Mapping, Sequence
from contextlib import closing
from itertools import chain, islice
from numbers import Integral
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import numpy as np
from ase.calculators.calculator import BaseCalculator, PropertyNotImplementedError, PropertyNotPresent
from ase.stress import full_3x3_to_voigt_6_stress

from .data import iter_frames


_UNITS = {
    "energy": "eV",
    "forces": "eV/Angstrom",
    "stress": "eV/Angstrom^3",
    "virial": "eV",
    "energy_sd": "eV",
    "force_sd": "eV/Angstrom",
}


def _predictor(model, device, cutoff, names):
    if isinstance(model, BaseCalculator):
        if cutoff is not None:
            raise ValueError("Set the cutoff on the ASE calculator itself")

        def calculate(frame):
            # Read raw model values before ASE applies its constraints.
            return {name: model.get_property(name, frame) for name in names}

        return calculate

    import torch

    from curator.data import AseDataReader, properties as p
    from .models import _model_cutoff, load_model

    with torch.inference_mode(False):
        model = load_model(model, device=device)
    if cutoff is None:
        cutoff = _model_cutoff(model)
    tensors = chain(model.parameters(), model.buffers())
    dtype = next((t.dtype for t in tensors if t.is_floating_point()), torch.get_default_dtype())
    reader = AseDataReader(
        cutoff=cutoff, compute_neighbor_list=bool(cutoff),
        return_cell_displacements=True, default_dtype=dtype,
    )

    @torch.inference_mode(False)
    @torch.enable_grad()
    def forward(frame):
        # Conservative potentials differentiate energy even in evaluation mode.
        graph = {key: value.to(device) for key, value in reader(frame).items()}
        for key in (p.positions, p.edge_diff):
            if key in graph:
                graph[key].requires_grad_()
        return model(graph)

    return forward


def _value(name, value, count, index):
    if hasattr(value, "detach"):
        value = value.detach().cpu().double().numpy()
    array = np.asarray(value, dtype=float)
    if not np.isfinite(array).all():
        raise ValueError(f"Frame {index}: non-finite {name} prediction")
    if name == "forces":
        if array.shape == (count, 3):
            return array.tolist()
    elif name in ("stress", "virial"):
        if array.shape in ((6,), (1, 6)):
            return array.reshape(6).tolist()
        if array.shape in ((3, 3), (1, 3, 3)):
            return full_3x3_to_voigt_6_stress(array.reshape(3, 3)).tolist()
    elif array.size == 1:
        return array.item()
    raise ValueError(f"Frame {index}: unexpected {name} shape {array.shape} for {count} atoms")


def _predict_frame(forward, atoms, names, index):
    if not len(atoms):
        raise ValueError(f"Frame {index}: no atoms")
    if "stress" in names:
        volume = atoms.get_volume() if atoms.cell.rank == 3 else 0
        if not np.isfinite(volume) or volume <= 0:
            raise ValueError(f"Frame {index}: stress requires a cell with positive volume")
    frame = atoms.copy()
    frame.calc = None
    # ASE inputs can carry reference labels in any of these three places.
    for key in _UNITS:
        frame.info.pop(key, None)
        frame.arrays.pop(key, None)
    frame_id = atoms.info.get("frame_id", index)
    row = {
        "index": index,
        "frame_id": int(frame_id) if isinstance(frame_id, Integral) else str(frame_id),
        "num_atoms": len(frame),
        "symbols": frame.get_chemical_symbols(),
    }
    try:
        output = forward(frame)
    except (PropertyNotImplementedError, PropertyNotPresent) as exc:
        raise ValueError(f"Frame {index}: missing calculator property: {exc}") from exc
    if not isinstance(output, Mapping):
        raise TypeError(f"Frame {index}: model must return a mapping of predictions")
    for name in names:
        if output.get(name) is None:
            raise ValueError(f"Frame {index}: model did not return {name}")
        row[name] = _value(name, output[name], len(frame), index)
    return row


def _write_predictions(target, rows):
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=target.parent) as tmp:
        staged = Path(tmp) / target.name
        count = 0
        with staged.open("w", encoding="utf-8") as stream:
            for count, row in enumerate(rows, 1):
                stream.write(json.dumps(row, allow_nan=False) + "\n")
        if count:
            # Only publish complete records. A competing writer wins safely.
            os.link(staged, target)
    return count


def predict(
    model,
    data,
    *,
    device="cpu",
    properties: str | Sequence[str] | None = None,
    cutoff: float | None = None,
    out: str | Path | None = None,
    limit: int | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Predict energy and forces for ASE frames, paths or selections such as a.traj@2:5.

    Accepts Curator Torch models, trusted checkpoints, external adapter specs
    and ASE calculators. Configure the device on prebuilt ASE calculators. JAX
    checkpoints require the JAX backend. Inputs and models must use ASE units.
    Set properties to explicitly select energy, forces, stress, virial,
    energy_sd or force_sd. All requested properties must be present. Forces
    are raw model predictions. Stress and virial use ASE Voigt order.

    index counts from zero after selection. frame_id comes from atoms.info
    or defaults to that index. The limit applies to the entire selection.
    With an output directory, stream one frame at a time into a new
    predictions.jsonl and return only a summary and its path. dry_run checks
    the request without loading weights or reading input structures.
    """
    if limit is not None:
        if isinstance(limit, bool) or not isinstance(limit, Integral) or limit <= 0:
            raise ValueError("limit must be a positive integer")
        limit = int(limit)
    if cutoff is not None:
        cutoff = float(cutoff)
        if not np.isfinite(cutoff) or cutoff <= 0:
            raise ValueError("cutoff must be finite and positive")
    if properties is None:
        properties = ("energy", "forces")
    names = [properties] if isinstance(properties, str) else list(properties)
    if not names or any(name not in _UNITS for name in names):
        raise ValueError(f"Select one or more properties from {', '.join(_UNITS)}")

    target = Path(out).expanduser().resolve() / "predictions.jsonl" if out is not None else None
    if target is not None and (target.exists() or target.is_symlink()):
        raise FileExistsError(target)
    if dry_run:
        return {
            "ok": True, "status": "preview", "command": "predict",
            "config": {
                "model": str(model) if isinstance(model, (str, os.PathLike)) else type(model).__name__,
                "data": str(data) if isinstance(data, (str, os.PathLike)) else type(data).__name__,
                "device": str(device), "properties": names, "cutoff": cutoff, "limit": limit,
                "out": str(target.parent) if target else None,
            },
            "artifacts": {"predictions": str(target)} if target else {},
        }
    forward = _predictor(model, device, cutoff, names)
    result = {
        "ok": True,
        "status": "completed",
        "units": {name: _UNITS[name] for name in names},
        "index_basis": "zero-based within selection",
        "artifacts": {},
    }
    if isinstance(data, (str, os.PathLike)):
        result["source"] = str(data)
    with closing(iter_frames(data)) as frames:
        rows = (_predict_frame(forward, frame, names, i) for i, frame in enumerate(islice(frames, limit)))
        if target is None:
            result["predictions"] = list(rows)
            count = len(result["predictions"])
        else:
            count = _write_predictions(target, rows)
            result["artifacts"]["predictions"] = str(target)
    if not count:
        raise ValueError("No structures selected for prediction")
    result.update(num_structures=count, limit=limit, scope="prefix" if count == limit else "all")
    return result
