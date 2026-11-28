from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from curator.native._neighbors import neighbor_pairs as _neighbor_pairs


@dataclass(frozen=True)
class NeighborPairs:
    i: np.ndarray
    j: np.ndarray
    offsets: np.ndarray
    distance: np.ndarray

    @property
    def count(self) -> int:
        return int(self.i.shape[0])

    def as_dict(self) -> dict[str, np.ndarray]:
        return {
            "i": self.i,
            "j": self.j,
            "offsets": self.offsets,
            "distance": self.distance,
        }


def neighbor_pairs(
    positions: Any,
    cutoff: float,
    *,
    cell: Any | None = None,
    pbc: Any | None = None,
    atomic_numbers: Any | None = None,
    pair_cutoffs: Any | None = None,
    num_threads: int = 0,
) -> NeighborPairs:
    """Build undirected neighbor pairs with optional periodic offsets.

    Each integer offset refers to the input coordinates: the pair vector is
    `positions[j] - positions[i] + offsets @ cell`.

    ``num_threads=0`` selects CURATOR's bounded automatic policy. A positive
    value is treated as an upper bound; negative values are invalid.
    """
    periodic = np.zeros(3, dtype=bool) if pbc is None else np.asarray(pbc, dtype=bool)
    if periodic.shape != (3,):
        raise ValueError("pbc must be a length-3 sequence")
    lattice = None if cell is None else np.ascontiguousarray(cell, dtype=np.float64)
    if periodic.any():
        if lattice is None or lattice.shape != (3, 3):
            raise ValueError("periodic positions require a cell of shape (3, 3)")
        if not periodic.all():
            from ase.cell import Cell

            if np.linalg.matrix_rank(lattice[periodic]) != int(periodic.sum()):
                raise ValueError("periodic cell vectors must be linearly independent")
            # Unused lattice rows may be omitted in slab and wire inputs.
            lattice = lattice.copy()
            lattice[~periodic] = 0.0
            lattice = np.ascontiguousarray(Cell(lattice).complete(), dtype=np.float64)
    result = _neighbor_pairs(
        np.ascontiguousarray(positions, dtype=np.float64),
        float(cutoff),
        lattice,
        periodic.tolist(),
        None if atomic_numbers is None else np.ascontiguousarray(atomic_numbers, dtype=np.int32),
        None if pair_cutoffs is None else np.ascontiguousarray(pair_cutoffs, dtype=np.float64),
        int(num_threads),
    )
    i = np.frombuffer(result["i"], dtype=np.int32)
    j = np.frombuffer(result["j"], dtype=np.int32)
    sx = np.frombuffer(result["sx"], dtype=np.int64)
    sy = np.frombuffer(result["sy"], dtype=np.int64)
    sz = np.frombuffer(result["sz"], dtype=np.int64)
    offsets = np.stack([sx, sy, sz], axis=1)
    return NeighborPairs(
        i=i,
        j=j,
        offsets=offsets,
        distance=np.frombuffer(result["distance"], dtype=np.float64),
    )


__all__ = ["NeighborPairs", "neighbor_pairs"]
