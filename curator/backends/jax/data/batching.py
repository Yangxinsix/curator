"""Plan batches and pad fixed-size graphs on the host."""

import numpy as np
from ase.cell import Cell

from curator.core.batching import Bucket, pack_batches, smallest_bucket
from .labels import collate_labels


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


def _periodic_geometry(frame):
    """Choose small FP64 coordinates after neighbor selection, before the FP32 cast.

    Match native's completion of partial cells, including wires and slabs.
    Frame coordinates and integer topology stay in the source images for
    teacher labels and FP64 replays. The model still builds vectors from
    differentiable positions and cell, including under homogeneous strain.
    """
    cell = Cell(frame.cell).uncomplete(frame.pbc)
    scaled = cell.scaled_positions(frame.positions)
    # A fixed image boundary can split a molecule across a large vacuum
    # region. If an axis fits inside half a period, choose images near atom
    # zero and subtract the common origin *before* storing FP32 coordinates.
    # Leave densely occupied axes in the conventional [0, 1) images.
    relative = scaled - scaled[0]
    nearest = np.floor(relative + .5)
    compact = frame.pbc & (np.ptp(relative - nearest, axis=0) < .5 - 1.e-10)
    offsets = np.where(compact, nearest, np.floor(scaled + 1.e-10))
    offsets[:, ~frame.pbc] = 0
    positions = np.asarray(frame.positions, dtype=np.float64)
    if compact.any():
        origin = positions[0] if compact.all() else (scaled[0] * compact) @ frame.cell
        positions = positions - origin
    if not offsets.any():
        return positions, frame.shifts
    if not np.all(np.abs(offsets) < 2**53):
        raise OverflowError("Periodic translations exceed exact FP64 integer precision")
    offsets = offsets.astype(np.int64)
    i, j = frame.edges.T
    # r_j - r_i + S C is invariant for r' = r - W C and S' = S + W_j - W_i.
    shifts = frame.shifts + offsets[j] - offsets[i]
    if np.max(np.abs(shifts), initial=0) > np.iinfo(np.int32).max:
        raise OverflowError("Wrapped JAX integer cell shifts must fit int32")
    return positions - offsets @ frame.cell, shifts


def _check_fp32_edges(frame, positions, cell, shifts):
    """Reject collapsed or severely distorted FP32 edges before JIT."""
    if not len(shifts):
        return
    fp32 = np.finfo(np.float32)
    # Require at least half the significant bits of a single-precision vector.
    tolerance = np.sqrt(fp32.eps)
    # Bound roundoff from two coordinates, three shift products and their
    # additions. Skip a second edge pass if the shortest bond is safe.
    scale = max(1., np.abs(positions).max(), np.abs(cell).max() * np.abs(shifts).max())
    if 32 * fp32.eps * scale < tolerance * frame._shortest_edge:
        return
    i, j = frame.edges.T
    vectors = positions[j] - positions[i] + shifts.astype(np.float32) @ cell
    source = np.asarray(frame.positions, dtype=np.float64)
    exact = source[j] - source[i] + frame.shifts @ frame.cell
    error = np.linalg.norm(vectors - exact, axis=1)
    squared = (vectors ** 2).sum(axis=1)
    valid = np.isfinite(squared) & (squared >= fp32.tiny)
    if not np.all(valid & (error <= tolerance * np.linalg.norm(exact, axis=1))):
        raise ValueError("Cannot resolve edge vectors in FP32. Use jax.dtype=float64 "
                         "or a float64 checkpoint for teacher inference.")


def _put_geometry(batch, k, frame, nodes, edges):
    positions, shifts = frame.positions, frame.shifts
    if batch["positions"].dtype == np.float32 and frame.pbc.any():
        positions, shifts = _periodic_geometry(frame)
    batch["positions"][nodes] = positions
    batch["cell"][k] = frame.cell
    batch["_cell_shift"][edges] = shifts
    batch["total_charge"][k] = frame.total_charge
    if batch["positions"].dtype == np.float32:
        _check_fp32_edges(frame, batch["positions"][nodes], batch["cell"][k], shifts)


def repack_geometry(batch, frames, dtype):
    """Reuse an ordered batch's topology and padding at a different precision."""
    if len(frames) != batch["graph_mask"].sum():
        raise ValueError("Expected one source frame per unpadded graph")
    graph = dict(batch)
    for key in ("positions", "cell", "total_charge"):
        graph[key] = np.zeros_like(batch[key], dtype=dtype)
    graph["_cell_shift"] = np.zeros_like(batch["_cell_shift"])
    i = j = 0
    for k, frame in enumerate(frames):
        if (frame.index != batch["frame_index"][k] or len(frame.numbers) != batch["n_atoms"][k]
                or len(frame.edges) != batch["_n_pairs"][k]):
            raise ValueError("Source frame order or topology differs from the packed batch")
        nodes = slice(i, i + len(frame.numbers))
        edges = slice(j, j + len(frame.edges))
        _put_geometry(graph, k, frame, nodes, edges)
        i, j = nodes.stop, edges.stop
    return graph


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
        _put_geometry(batch, k, frame, nodes, edges)
        batch["pbc"][k] = frame.pbc
        batch["n_atoms"][k] = len(frame.numbers)
        batch["_n_pairs"][k] = len(frame.edges)
        batch["_image_index"][nodes] = k
        batch["_edge_index"][edges] = frame.edges + i
        batch["weight"][k] = frame.weight
        batch["_domain"][k] = frame.domain_id
        batch["domain_weight"][k] = frame.domain_weight
        batch["frame_index"][k] = frame.index
        i, j = nodes.stop, edges.stop
    return batch
