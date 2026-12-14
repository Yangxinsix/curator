"""Freeze a CPU reference batch and calibrated PaiNN weights from a quickstart run."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from ase.io.trajectory import Trajectory
import torch

from curator.native import neighbor_pairs


def make_reference(trajectory, split, checkpoint, output):
    split_path = output / "split.json"
    if split_path.exists() and json.loads(split_path.read_text()) != split:
        raise ValueError(f"Output directory already contains a different split at {split_path}")
    ids = split["train"] + split["validation"]
    with Trajectory(trajectory) as source:
        frames = [source[i] for i in ids]
    edges, shifts, counts = [], [], []
    n_atoms = np.array([len(f) for f in frames])
    ptr = np.r_[0, n_atoms.cumsum()]
    for start, frame in zip(ptr, frames):
        half = neighbor_pairs(frame.positions, 5., cell=frame.cell, pbc=frame.pbc, num_threads=1)
        ij = np.column_stack((half.i, half.j))
        pairs = np.concatenate((ij, ij[:, ::-1]))
        order = pairs[:, 0].argsort(kind="stable")
        edges.append(pairs[order] + start)
        shifts.append(np.concatenate((half.offsets, -half.offsets))[order])
        counts.append(len(order))
    forces = np.concatenate([f.get_forces() for f in frames])
    energy = np.array([f.get_potential_energy() for f in frames])
    n = len(split["train"])
    output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output / "reference.npz", ids=ids, n_atoms=n_atoms, _n_pairs=counts,
        positions=np.concatenate([f.positions for f in frames]),
        atomic_numbers=np.concatenate([f.numbers for f in frames]),
        pbc=np.stack([f.pbc for f in frames]), cell=np.stack([f.cell.array for f in frames]),
        _edge_index=np.concatenate(edges), _cell_shift=np.concatenate(shifts),
        _image_index=np.repeat(np.arange(len(ids)), n_atoms),
        energy=energy, forces=forces, energy_mask=np.isfinite(energy), forces_mask=np.isfinite(forces),
    )
    from curator._torch_compat import ensure_torch_safe_globals
    ensure_torch_safe_globals()
    saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
    state = {k.removeprefix("model."): v for k,v in saved["state_dict"].items() if k.startswith("model.")}
    if not state:
        raise ValueError("Expected a Curator Lightning checkpoint")
    torch.save(state, output / "painn.pt")
    metadata = {
        "trajectory_sha256": hashlib.sha256(trajectory.read_bytes()).hexdigest(),
        "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        "split": split, "cutoff": 5., "max_neighbors": None,
        "units": {"energy": "eV", "forces": "eV/angstrom", "stress": "eV/angstrom^3"},
        "weights": {"energy_per_atom": 1., "forces": 100.},
        "train_mean_energy_per_atom": float(np.mean(energy[:n] / n_atoms[:n])),
        "train_force_rms": float(np.sqrt(np.mean(forces[:ptr[n]] ** 2))),
        "calibration": {k: v.tolist() for k,v in state.items() if k.startswith("output_modules.")},
        "energy_derivative_scaling_version": saved["model"].energy_derivative_scaling_version,
    }
    if not split_path.exists():
        split_path.write_text(json.dumps(split, indent=2) + "\n")
    (output / "reference.json").write_text(json.dumps(metadata, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("trajectory", "split", "checkpoint", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    make_reference(args.trajectory, json.loads(args.split.read_text()), args.checkpoint, args.output)
