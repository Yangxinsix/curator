"""Static host graphs. Only the connectivity is fixed during differentiation."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from ase.calculators.calculator import PropertyNotImplementedError
from ase.io import read
from ase.io.trajectory import TrajectoryReader

from curator.core.batching import Bucket, pack_batches, smallest_bucket
from curator.core.splits import resolve_split
from curator.core.statistics import TrainingStatistics
from curator.core.topology import native_edges


@dataclass
class Frame:
    numbers: np.ndarray
    positions: np.ndarray
    cell: np.ndarray
    pbc: np.ndarray
    edges: np.ndarray
    shifts: np.ndarray
    targets: dict
    weight: float

    @classmethod
    def from_atoms(cls, atoms, cutoff, max_neighbors=None):
        if not len(atoms) or np.any((atoms.numbers < 1) | (atoms.numbers > 118)):
            raise ValueError("PaiNN requires nonempty frames with atomic numbers 1..118")
        targets = {}
        if atoms.calc is not None:
            try:
                targets["energy"] = atoms.get_potential_energy()
            except PropertyNotImplementedError:
                pass
            try:
                targets["forces"] = atoms.get_forces(apply_constraint=False)
            except PropertyNotImplementedError:
                pass
        weight = float(atoms.info.get("weight", 1.0))
        if not np.isfinite(weight) or weight < 0:
            raise ValueError("Frame weight must be finite and nonnegative")
        # Partially labeled vectors retain their component masks during batching.
        targets = {k: v for k, v in targets.items() if np.isfinite(v).any()}
        pos, cell = atoms.positions, atoms.cell.array
        edges, shifts = native_edges(pos, cell, atoms.pbc, cutoff, max_neighbors)
        if np.max(np.abs(shifts), initial=0) > np.iinfo(np.int32).max:
            raise OverflowError("JAX integer cell shifts must fit int32")
        vectors = pos[edges[:, 1]] - pos[edges[:, 0]] + shifts @ cell
        if np.any(np.linalg.norm(vectors, axis=1) == 0):
            raise ValueError("PaiNN cannot normalize zero-length edges")
        return cls(atoms.numbers, pos, cell, atoms.pbc, edges, shifts, targets, weight)


def read_frames(path, cutoff, max_neighbors, *, split_options=None):
    """Read selected frames in split order. Evaluation keeps input order."""
    path = Path(path)
    trajectory = TrajectoryReader(str(path)) if path.suffix == ".traj" else None
    try:
        source = trajectory if trajectory is not None else read(path, index=":")
        if split_options is None:
            splits = {"evaluation": list(range(len(source)))}
        else:
            splits = resolve_split(len(source), **split_options)
            if not splits["train"] or not splits["validation"]:
                raise ValueError("JAX training needs nonempty train and validation splits")
        frames = {}
        for subset, indices in splits.items():
            if subset != "test":
                frames[subset] = [
                    Frame.from_atoms(source[i], cutoff, max_neighbors) for i in indices
                ]
        return frames, splits
    finally:
        if trajectory is not None:
            trajectory.close()


def statistics(train_frames, *, normalize, scale_forces):
    stats = TrainingStatistics()
    for frame in train_frames:
        stats.update(frame.numbers, frame.targets, len(frame.edges))
    shift, scale = 0.0, 1.0
    if normalize:
        if any("energy" in f.targets for f in train_frames):
            shift, scale = stats.scale_shift("energy")
        if scale_forces and any("forces" in f.targets for f in train_frames):
            scale = stats.rms("forces") or 1.0
    return dict(shift=shift, scale=scale, version=1), stats.to_dict()


def capacities(frames, batch_size, buckets, *, max_atoms_per_batch=None, max_edges_per_batch=None):
    if buckets:
        return [Bucket(**bucket) for bucket in buckets]
    if not frames:
        raise ValueError("Empty dataset")
    size = min(batch_size, len(frames))
    atoms = size * max(len(frame.numbers) for frame in frames)
    edges = size * max(len(frame.edges) for frame in frames)
    if max_atoms_per_batch is not None:
        atoms = min(atoms, max_atoms_per_batch)
    if max_edges_per_batch is not None:
        edges = min(edges, max_edges_per_batch)
    return [Bucket(size + 1, atoms + 1, edges)]


def plan(frames, batch_size, buckets, *, seed=None, epoch=0, **budgets):
    order = np.arange(len(frames))
    if seed is not None:
        np.random.default_rng([seed, epoch]).shuffle(order)
    return pack_batches(
        order, [len(f.numbers) for f in frames], [len(f.edges) for f in frames],
        batch_size, buckets=buckets, **budgets,
    )


def collate(frames, buckets, dtype):
    """Leave one dummy graph and one safe endpoint, padding labels separately."""
    n = sum(len(f.numbers) for f in frames)
    e = sum(len(f.edges) for f in frames)
    capacity = smallest_bucket(buckets, len(frames), n, e)
    g, a, b = capacity.graphs, capacity.atoms, capacity.edges
    batch = {
        "atomic_numbers": np.zeros(a, np.int32),
        "positions": np.zeros((a, 3), dtype),
        "cell": np.zeros((g, 3, 3), dtype),
        "pbc": np.zeros((g, 3), bool),
        "n_atoms": np.zeros(g, np.int32),
        "_n_pairs": np.zeros(g, np.int32),
        "_image_index": np.full(a, len(frames), np.int32),
        "_edge_index": np.full((b, 2), n, np.int32),
        "_cell_shift": np.zeros((b, 3), np.int32),
        "graph_mask": np.arange(g) < len(frames),
        "node_mask": np.arange(a) < n,
        "edge_mask": np.arange(b) < e,
        "masks": {"energy": np.zeros(g, bool), "forces": np.zeros(g, bool)},
        "targets": {"energy": np.zeros(g, dtype), "forces": np.zeros((a, 3), dtype)},
        "weight": np.zeros(g, dtype),
    }
    i = j = 0
    for k, frame in enumerate(frames):
        nodes = slice(i, i + len(frame.numbers))
        edges = slice(j, j + len(frame.edges))
        batch["atomic_numbers"][nodes] = frame.numbers
        batch["positions"][nodes] = frame.positions
        batch["cell"][k] = frame.cell
        batch["pbc"][k] = frame.pbc
        batch["n_atoms"][k] = len(frame.numbers)
        batch["_n_pairs"][k] = len(frame.edges)
        batch["_image_index"][nodes] = k
        batch["_edge_index"][edges] = frame.edges + i
        batch["_cell_shift"][edges] = frame.shifts
        batch["weight"][k] = frame.weight
        for key, value in frame.targets.items():
            batch["targets"][key][k if key == "energy" else nodes] = value
            batch["masks"][key][k] = True
        i, j = nodes.stop, edges.stop
    return batch
