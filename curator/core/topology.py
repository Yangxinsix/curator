"""Native CPU topology in original coordinates, independent of tensor frameworks."""
from __future__ import annotations

import numpy as np


def native_edges(positions, cell, pbc, cutoff, max_neighbors=None, num_threads=0):
    """Return directed (center, neighbor) pairs and integer lattice translations.

    The order matches NativeNeighborList: expand half-pairs, stable sort by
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
    order = np.argsort(edges[:, 0], kind="stable")
    if max_neighbors is not None:
        if max_neighbors <= 0:
            raise ValueError("max_neighbors must be positive")
        if len(half):
            pos = positions.astype(np.float64, copy=False)
            delta = pos[half[:, 1]] - pos[half[:, 0]]
            if cell is not None:
                delta += offsets @ np.asarray(cell, dtype=np.float64)
            if positions.dtype.kind == "f":
                delta = delta.astype(positions.dtype, copy=False)
            distance = np.linalg.norm(delta, axis=1)
            order = np.lexsort((np.tile(distance, 2), edges[:, 0]))
            center = edges[order, 0]
            starts = np.flatnonzero(np.r_[True, center[1:] != center[:-1]])
            rank = np.arange(len(center)) - np.repeat(starts, np.diff(np.r_[starts, len(center)]))
            order = order[rank < max_neighbors]
    return edges[order], shifts[order]
