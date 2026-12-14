"""Explicit v0/v1 inference comparison for trusted, full Curator checkpoints."""

from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from curator.data import AseDataReader, properties as p, read_trajectory
from curator.layer import GradientOutput, Strain

from .base import NeuralNetworkPotential
from .checkpoint_upgrade import _upgrade_legacy_checkpoint_model
from .compat import _register_legacy_outputspec
from .multi_domain import MultiDomainPotential


_VERSION = "energy_derivative_scaling_version"
_UNITS = {p.energy: "eV", p.forces: "eV/Angstrom", p.stress: "eV/Angstrom^3"}


def _sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _load_full_model(path, device):
    _register_legacy_outputspec()
    try:
        obj = torch.load(path, map_location=device, weights_only=False)
    except TypeError:  # Older torch without weights_only
        obj = torch.load(path, map_location=device)
    model = obj.get("model") if isinstance(obj, dict) else obj
    if not isinstance(model, NeuralNetworkPotential):
        raise TypeError("Energy scaling conversion requires a full Curator potential. "
                        "Weights-only checkpoints and TorchScript exports cannot be compared.")
    if isinstance(model, MultiDomainPotential):
        raise ValueError("Select a single domain with --multi-to-single before comparing energy scaling.")
    declared = obj.get(_VERSION) if isinstance(obj, dict) else None
    if declared not in (None, 0, 1) or model.energy_derivative_scaling_version not in (0, 1):
        raise ValueError("Unsupported energy derivative scaling version.")
    _upgrade_legacy_checkpoint_model(model)
    model.set_energy_derivative_scaling(1)
    if isinstance(obj, dict):
        obj[_VERSION] = 1
    return obj, model, declared


@torch.enable_grad()
def _predict(model, graph, version, keys):
    model.set_energy_derivative_scaling(version)
    data = {key: value.detach().clone() for key, value in graph.items()}
    for key in (p.positions, p.edge_diff, p.strain):
        data[key].requires_grad_()
    outputs = model(data)
    return {key: outputs[key].detach().cpu().double().reshape(-1) for key in keys}


def _compare(model, source, device, cutoff):
    """Compare only the scaling rule on a shared graph, never reference labels."""
    gradients = [m for m in model.output_modules if isinstance(m, GradientOutput)]
    if len(gradients) != 1 or gradients[0].compute_edge_forces_only:
        raise ValueError("Comparison requires one conservative GradientOutput producing atomic forces.")
    gradient = gradients[0]
    strain_enabled = (
        gradient.grad_on_edge_diff or p.stress in gradient.model_outputs
        or any(isinstance(m, Strain) for m in model.input_modules)
    )
    dtype = next((x.dtype for x in model.parameters() if x.is_floating_point()), torch.get_default_dtype())
    reader = AseDataReader(cutoff=cutoff, return_cell_displacements=True, default_dtype=dtype)
    model.eval()
    frames = read_trajectory(source)
    results = []
    summary = {key: {"unit": unit, "count": 0, "max_abs_delta": None} for key, unit in _UNITS.items()}
    try:
        for index, atoms in enumerate(frames):
            atoms = atoms.copy()
            atoms.info.clear()
            graph = reader(atoms)
            graph[p.strain] = torch.zeros((1, 3, 3), dtype=dtype)
            keys = [p.energy, p.forces]
            row = {"index": index}
            if strain_enabled and atoms.cell.rank == 3 and atoms.get_volume() > 0:
                graph[p.cell] = torch.as_tensor(atoms.cell.array, dtype=dtype)
                keys.append(p.stress)
            else:
                row["stress_unavailable"] = (
                    "No strain derivative in this model" if not strain_enabled else "No finite-volume cell"
                )
            # The artifact has already been staged. Request stress only for
            # diagnostics, preserving the saved model's original output list.
            gradient.model_outputs = keys[1:]
            model.model_outputs = keys
            graph = {key: value.to(device) for key, value in graph.items()}
            before = _predict(model, graph, 0, keys)
            after = _predict(model, graph, 1, keys)
            for key in keys:
                delta = (after[key] - before[key]).abs()
                if not delta.numel() or not torch.isfinite(delta).all():
                    raise ValueError(f"Invalid {key} comparison on frame {index}.")
                largest = int(delta.argmax())
                row[key] = {
                    "max_abs_delta": float(delta[largest]),
                    "component": largest,
                    "v0": float(before[key][largest]),
                    "v1": float(after[key][largest]),
                }
                stats = summary[key]
                stats["count"] += delta.numel()
                stats["max_abs_delta"] = max(stats["max_abs_delta"] or 0., row[key]["max_abs_delta"])
            results.append(row)
    finally:
        trajectory = getattr(frames, "trajectory", frames)
        if hasattr(trajectory, "close"):
            trajectory.close()
    if not results:
        raise ValueError("Comparison data contains no frames.")
    return {"cutoff": cutoff, "summary": summary, "frames": results}


def upgrade_energy_scaling(
    ckpt_path, comparison_data, *, output_path=None, report_path=None, device="cpu", cutoff=None,
) -> tuple[Path, Path]:
    """Write a v1 checkpoint and a comparison report, never replacing a file.

    The baseline is explicitly main@c589fa0 inference. An unversioned input
    need not have been trained or deployed using that convention.
    """
    source = Path(ckpt_path)
    suffix = ".model" if source.suffix == ".pt" else source.suffix
    target = Path(output_path) if output_path else source.with_name(f"{source.stem}_scaling_v1{suffix}")
    report = Path(report_path) if report_path else target.with_suffix(".comparison.json")
    if target.resolve() == report.resolve():
        raise ValueError("The comparison report and checkpoint need different paths.")
    for path in (target, report):
        if path.exists():
            raise FileExistsError(path)
        path.parent.mkdir(parents=True, exist_ok=True)

    obj, model, declared = _load_full_model(source, device)
    if cutoff is None:
        cutoff = getattr(model.representation, "cutoff", None)
    if cutoff is None or not math.isfinite(float(cutoff)) or float(cutoff) <= 0:
        raise ValueError("Supply a positive --comparison-cutoff for a model without a known cutoff.")

    # Link only completed artifacts. Exclusive creation protects old models,
    # including when multiple converter processes target the same file.
    with TemporaryDirectory(dir=target.parent) as work, TemporaryDirectory(dir=report.parent) as reports:
        staged = Path(work) / "model"
        staged_report = Path(reports) / "report"
        torch.save(obj, staged)
        comparison = _compare(model, comparison_data, device, float(cutoff))
        comparison.update({
            "input": str(source),
            "input_sha256": _sha256(source),
            "output": str(target),
            "output_sha256": _sha256(staged),
            "comparison_data": str(comparison_data),
            "declared_checkpoint_scaling_version": declared,
            "baseline": "v0 (main@c589fa0 inference)",
            "converted_scaling_version": 1,
            "components": "Largest absolute delta per frame. Forces use flattened xyz, stress xx yy zz yz xz xy.",
            "warning": "The v0 baseline makes no assumption about historical training labels. "
                       "Revalidate against independent labels before deployment. Fine-tuning may be needed.",
        })
        staged_report.write_text(json.dumps(comparison, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        os.link(staged_report, report)
        try:
            os.link(staged, target)
        except OSError:
            report.unlink()
            raise
    return target, report
