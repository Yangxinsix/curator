"""Static host graphs. Only the connectivity is fixed during differentiation."""

from dataclasses import dataclass
from functools import partial
from numbers import Integral

import numpy as np
from ase.data import atomic_numbers

from curator.core.artifacts import read_json, write_json
from curator.core.batching import Bucket, pack_batches, smallest_bucket
from curator.core.splits import resolve_split
from curator.core.statistics import TrainingStatistics
from curator.core.topology import native_edges
from .labels import collate_labels, read_labels
from .sources import check_geometry, dataset_sha256, open_sources
from .cache import load_cached_frames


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
    domain_id: int = 0
    domain_weight: float = 1.
    index: int = -1
    probes: np.ndarray | None = None
    total_charge: float = 0.

    @classmethod
    def from_atoms(cls, atoms, cutoff, max_neighbors=None, *, domain_id=0, domain_weight=1.,
                   index=-1, topology=None):
        if topology is None:
            check_geometry(atoms)
        targets, probes = read_labels(atoms)
        charge = float(np.asarray(atoms.info.get("total_charge", 0.)).item())
        if not np.isfinite(charge):
            raise ValueError("total_charge must be finite")
        weight = float(np.asarray(atoms.info.get("weight", 1.0)).item())
        if not np.isfinite(weight) or weight < 0:
            raise ValueError("Frame weight must be finite and nonnegative")
        if not np.isfinite(domain_weight) or domain_weight < 0:
            raise ValueError("Domain weight must be finite and nonnegative")
        pos, cell = atoms.positions, atoms.cell.array
        if topology is None:
            edges, shifts = native_edges(pos, cell, atoms.pbc, cutoff, max_neighbors)
        else:
            edges, shifts = topology
        if np.max(np.abs(shifts), initial=0) > np.iinfo(np.int32).max:
            raise OverflowError("JAX integer cell shifts must fit int32")
        vectors = pos[edges[:, 1]] - pos[edges[:, 0]] + shifts @ cell
        if np.any(np.linalg.norm(vectors, axis=1) == 0):
            raise ValueError("JAX cannot normalize zero-length edges")
        return cls(atoms.numbers, pos, cell, atoms.pbc, edges, shifts, targets, weight,
                   domain_id, domain_weight, index, probes, charge)


def read_frames(path, cutoff, max_neighbors=None, *, split_options=None, domain_id=0,
                domain_weight=1., indices=None, cache_dir=None, cache_topology=False,
                source_digest=None, domain_name="default", split_name="evaluation"):
    """Read selected frames in split order. Evaluation keeps the given order."""
    if max_neighbors is not None and (type(max_neighbors) is not int or max_neighbors < 1):
        raise ValueError("max_neighbors must be a positive integer")
    if cache_topology and not cache_dir:
        raise ValueError("data.cache_topology requires data.cache_dir")
    if cache_topology and source_digest is None:
        source_digest = dataset_sha256(path)
    make_frame = partial(Frame.from_atoms, cutoff=cutoff, max_neighbors=max_neighbors,
                         domain_id=domain_id, domain_weight=domain_weight)
    with open_sources(path) as (size, frame_at):
        if split_options is None:
            ids = range(size) if indices is None else list(indices)
            if any(isinstance(i, bool) or not isinstance(i, Integral) for i in ids):
                raise ValueError("Evaluation frame ids must be integers")
            splits = {"evaluation": list(map(int, ids))}
        else:
            if indices is not None:
                raise ValueError("Use either evaluation indices or training split options")
            splits = resolve_split(size, **split_options)
            if not splits["train"] or not splits["validation"]:
                raise ValueError("JAX training needs nonempty train and validation splits")
        frames = {}
        for subset, ids in splits.items():
            if subset == "test":
                continue
            if cache_topology:
                frames[subset] = load_cached_frames(
                    cache_dir, source_digest, split_name if subset == "evaluation" else subset,
                    ids, domain_name, dict(cutoff=cutoff, max_neighbors=max_neighbors), frame_at, make_frame,
                )
            else:
                frames[subset] = [make_frame(frame_at(i), index=i) for i in ids]
        return frames, splits


def species_number(species):
    if isinstance(species, str) and atomic_numbers.get(species, 0) > 0:
        return atomic_numbers[species]
    if str(species).isdigit() and 1 <= int(species) <= 118:
        return int(species)
    raise ValueError(f"Expected an element symbol or integer atomic number, got {species!r}")


def _atomic_references(value, stats):
    if value is None:
        return {}
    if value == "auto":
        return stats.reference("energy") or {}
    if not isinstance(value, dict):
        raise ValueError("atomic_energies must be 'auto', null, or a mapping by species")
    refs = {}
    for name, shift in value.items():
        z = species_number(name)
        if z in refs or not np.isfinite(float(shift)):
            raise ValueError(f"Duplicate or non-finite atomic_energies entry for {name!r}")
        refs[z] = float(shift)
    return refs


def statistics(train_frames, *, normalize, scale_forces, atomic_energies=None, cache=None):
    if cache is not None and cache.is_file():
        summary = read_json(cache)
        stats = TrainingStatistics.from_dict(summary)
    else:
        stats = TrainingStatistics()
        for frame in train_frames:
            # Teacher targets and Hessians are not observations for energy calibration.
            targets = {k: v for k, v in frame.targets.items() if k in ("energy", "forces")}
            stats.update(frame.numbers, targets, len(frame.edges))
        summary = stats.to_dict()
        if cache is not None:
            write_json(cache, summary, atomic=True)
    refs = _atomic_references(atomic_energies, stats)
    shift, scale = 0.0, 1.0
    if normalize:
        if "energy" in summary["moments"]:
            shift, scale = stats.scale_shift("energy", per_species_shift=refs)
        if scale_forces and "forces" in summary["moments"]:
            scale = stats.rms("forces") or 1.0
    calibration = dict(shift=shift, scale=scale, version=1)
    if refs:
        calibration["atomic_energies"] = [refs.get(z, 0.) for z in range(119)]
    return calibration, summary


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


def plan(frames, batch_size, buckets, *, seed=None, epoch=0, bucket_width=None,
         bucket_by_pbc=False, **budgets):
    """Pack compatible training groups. Pass no grouping flags for ordered evaluation."""
    if bucket_width is not None and (type(bucket_width) is not int or bucket_width < 1):
        raise ValueError("bucket_width must be a positive integer")
    sizes = [len(f.numbers) for f in frames]
    edges = [len(f.edges) for f in frames]
    groups = {}
    for i, frame in enumerate(frames):
        boundary = tuple(frame.pbc) if bucket_by_pbc else None
        size = (sizes[i] - 1) // bucket_width if bucket_width else None
        groups.setdefault((frame.domain_id, boundary, size), []).append(i)
    rng = np.random.default_rng([seed, epoch]) if seed is not None else None
    batches = []
    for ids in groups.values():
        if rng is not None:
            rng.shuffle(ids)
        batches.extend(pack_batches(ids, sizes, edges, batch_size, buckets=buckets, **budgets))
    if rng is not None and len(groups) > 1:
        rng.shuffle(batches)
    return batches


def collate(frames, buckets, dtype, *, target_keys=(), num_probes=None, include_extra_labels=True):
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
        "_domain": np.full(g, frames[0].domain_id, np.int32),
        "frame_index": np.full(g, -1, np.int32),
        "domain_weight": np.zeros(g, dtype),
        "total_charge": np.zeros(g, dtype),
        "weight": np.zeros(g, dtype),
    }
    batch.update(collate_labels(frames, capacity, dtype, target_keys=target_keys, num_probes=num_probes,
                                include_extra_labels=include_extra_labels))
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
        batch["_domain"][k] = frame.domain_id
        batch["domain_weight"][k] = frame.domain_weight
        batch["total_charge"][k] = frame.total_charge
        batch["frame_index"][k] = frame.index
        i, j = nodes.stop, edges.stop
    return batch
