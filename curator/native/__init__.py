from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from .neighbors import NeighborGraph, NeighborRequest, neighbor_list, single_image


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
    from ._neighbors import neighbor_pairs as _neighbor_pairs
    from .neighbors.cpu import geometry

    positions, lattice, periodic = geometry(positions, cell, pbc)
    result = _neighbor_pairs(
        positions,
        float(cutoff),
        lattice,
        periodic,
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


__all__ = ["NeighborPairs", "neighbor_pairs", "NeighborGraph", "NeighborRequest", "neighbor_list", "single_image"]
