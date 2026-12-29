"""Native CPU topology in original coordinates, independent of tensor frameworks."""
from __future__ import annotations

import numpy as np


def neighbor_order(edges, vectors, max_neighbors):
    """Indices in stable center/distance order, with a physical per-center cap.

    Use the same CPU operation for NumPy and Torch loaders. At near-degenerate
    shell boundaries, even a one-ulp norm difference can change connectivity.
    """
    if max_neighbors <= 0:
        raise ValueError("max_neighbors must be positive")
    if not len(edges):
        return np.empty(0, dtype=np.int64)
    distance = np.linalg.norm(vectors, axis=1)
    order = np.lexsort((distance, edges[:, 0]))
    center = edges[order, 0]
    starts = np.flatnonzero(np.r_[True, center[1:] != center[:-1]])
    rank = np.arange(len(center)) - np.repeat(starts, np.diff(np.r_[starts, len(center)]))
    return order[rank < max_neighbors]


def native_edges(positions, cell, pbc, cutoff, max_neighbors=None, num_threads=0):
    """Return directed (center, neighbor) pairs and integer lattice translations.

    The order matches the default CPU DataModule: expand half-pairs, stable sort by
    center and, only when requested, stable sort each center by distance.
    """
    from curator.native import neighbor_pairs

    positions = np.asarray(positions)
    pbc = np.asarray(pbc, dtype=bool).reshape(3) if pbc is not None else None
    pairs = neighbor_pairs(positions, cutoff, cell=cell, pbc=pbc, num_threads=num_threads)
    return expand_half_edges(pairs.i, pairs.j, pairs.offsets, positions, cell, max_neighbors)


def expand_half_edges(i, j, offsets, positions=None, cell=None, max_neighbors=None):
    """Expand compact topology, without a neighbor search."""
    half = np.column_stack((i, j))
    edges = np.concatenate((half, half[:, ::-1])).astype(np.int64, copy=False)
    shifts = np.concatenate((offsets, -offsets)).astype(np.int64, copy=False)
    if max_neighbors is None:
        from curator.native.neighbors.csr import csr_layout

        rows = len(positions) if positions is not None else int(edges.max(initial=-1)) + 1
        _, order = csr_layout(edges[:, 0], rows)
    else:
        pos = positions.astype(np.float64, copy=False)
        delta = pos[half[:, 1]] - pos[half[:, 0]]
        if cell is not None:
            delta += offsets @ np.asarray(cell, dtype=np.float64)
        if positions.dtype.kind == "f":
            delta = delta.astype(positions.dtype, copy=False)
        order = neighbor_order(edges, np.concatenate((delta, -delta)), max_neighbors)
    return edges[order], shifts[order]
