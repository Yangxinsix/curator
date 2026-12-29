"""Zero-copy views of the CPython neighbor search results."""
from __future__ import annotations

import numpy as np

from .. import _neighbors
from .api import NeighborGraph


def geometry(positions, cell, pbc):
    positions = np.ascontiguousarray(positions, dtype=np.float64)
    if positions.ndim != 2 or positions.shape[1] != 3 or not np.isfinite(positions).all():
        raise ValueError("positions must be a finite array of shape (N, 3)")
    periodic = np.zeros(3, dtype=bool) if pbc is None else np.asarray(pbc, dtype=bool)
    if periodic.shape != (3,):
        raise ValueError("pbc must be a length-3 sequence")
    lattice = None if cell is None else np.ascontiguousarray(cell, dtype=np.float64)
    if periodic.any():
        if lattice is None or lattice.shape != (3, 3) or not np.isfinite(lattice).all():
            raise ValueError("periodic positions require a finite cell of shape (3, 3)")
        if not periodic.all():
            from ase.cell import Cell
            if np.linalg.matrix_rank(lattice[periodic]) != int(periodic.sum()):
                raise ValueError("periodic cell vectors must be linearly independent")
            lattice = lattice.copy()
            lattice[~periodic] = 0.
            lattice = np.ascontiguousarray(Cell(lattice).complete(), dtype=np.float64)
    return positions, lattice, periodic.tolist()


def native_options(request, rank_float32, capacity=0):
    return (float(request.cutoff), bool(request.directed), bool(request.group_images),
            bool(request.csr), int(request.max_neighbors or 0), bool(request.distance),
            bool(rank_float32), bool(request.include_coincident), capacity, bool(request.strict_cutoff))


def shift_view(buffer, length):
    """Use 32-bit shifts when the native coordinate range permits it."""
    dtype = np.int32 if len(buffer) == length * 3 * np.dtype(np.int32).itemsize else np.int64
    return np.frombuffer(buffer, dtype).reshape(length, 3)


def _graph(record, request, elide_identity):
    endpoints, shifts, ids, unique, ptr, distances, valid = record
    edges = np.frombuffer(endpoints, np.int32).reshape(-1, 2)
    if ids is not None:
        ids = np.frombuffer(ids, np.int32)
        unique = np.frombuffer(unique, np.int32).reshape(-1, 2)
    elif request.group_images and not elide_identity:
        unique = edges[:valid]
        ids = np.arange(len(edges), dtype=np.int32)
        ids[valid:] = 0
    counts = np.array((valid, 0 if unique is None else len(unique), 0), dtype=np.int32)
    return NeighborGraph(edges, shift_view(shifts, len(edges)), ids, unique,
                         None if ptr is None else np.frombuffer(ptr, np.int64),
                         None if distances is None else np.frombuffer(distances, np.float64), counts)


def cpu_graphs(positions, requests, cell, pbc, num_threads, elide_identity, capacities=None):
    xyz = np.asarray(positions)
    positions, lattice, periodic = geometry(xyz, cell, pbc)
    specs = [native_options(r, xyz.dtype == np.float32, capacities[k] if capacities else 0)
             for k, r in enumerate(requests)]
    arrays = _neighbors.neighbor_graphs(positions, specs, lattice, periodic, num_threads)
    return tuple(_graph(a, r, elide_identity) for a, r in zip(arrays, requests, strict=True))
