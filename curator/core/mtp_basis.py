"""Shared MTP contraction ordering for the Torch, native CUDA and JAX evaluators."""

from itertools import combinations_with_replacement, product
from typing import Dict, Iterable, List, Tuple

import numpy as np


FAMILIES = (
    "moment_0",
    "trace_2",
    "moment_0_0",
    "moment_0_trace_2",
    "trace_2_2",
    "dot_1_1",
    "frob_2_2",
    "moment_0_0_0",
    "moment_0_0_trace_2",
    "moment_0_trace_2_2",
    "trace_2_2_2",
    "moment_0_dot_1_1",
    "trace_2_dot_1_1",
    "moment_0_frob_2_2",
    "trace_2_frob_2_2",
    "vector_tensor_vector",
    "trace_2_2_2_connected",
)


def enumerate_basis(
    num_channels: int,
    n_max: int,
    max_rank: int,
    max_correlation: int,
    max_level: int,
) -> Tuple[Dict[str, np.ndarray], np.ndarray]:
    """Enumerate all rank<=2 contraction graphs with at most three vertices."""
    channels = range(num_channels)
    pairs = list(combinations_with_replacement(channels, 2))
    candidates: Dict[str, Tuple[Tuple[int, ...], Iterable[Tuple[int, ...]]]] = {
        "moment_0": ((0,), ((a,) for a in channels)),
        "trace_2": ((2,), ((a,) for a in channels)),
        "moment_0_0": ((0, 0), iter(pairs)),
        "moment_0_trace_2": ((0, 2), product(channels, channels)),
        "trace_2_2": ((2, 2), iter(pairs)),
        "dot_1_1": ((1, 1), iter(pairs)),
        "frob_2_2": ((2, 2), iter(pairs)),
        "moment_0_0_0": ((0, 0, 0), combinations_with_replacement(channels, 3)),
        "moment_0_0_trace_2": (
            (0, 0, 2),
            ((a, b, c) for a, b in pairs for c in channels),
        ),
        "moment_0_trace_2_2": (
            (0, 2, 2),
            ((a, b, c) for a in channels for b, c in pairs),
        ),
        "trace_2_2_2": ((2, 2, 2), combinations_with_replacement(channels, 3)),
        "moment_0_dot_1_1": (
            (0, 1, 1),
            ((a, b, c) for a in channels for b, c in pairs),
        ),
        "trace_2_dot_1_1": (
            (2, 1, 1),
            ((a, b, c) for a in channels for b, c in pairs),
        ),
        "moment_0_frob_2_2": (
            (0, 2, 2),
            ((a, b, c) for a in channels for b, c in pairs),
        ),
        "trace_2_frob_2_2": (
            (2, 2, 2),
            ((a, b, c) for a in channels for b, c in pairs),
        ),
        "vector_tensor_vector": (
            (1, 2, 1),
            ((a, c, b) for a, b in pairs for c in channels),
        ),
        "trace_2_2_2_connected": ((2, 2, 2), combinations_with_replacement(channels, 3)),
    }
    indices: Dict[str, np.ndarray] = {}
    levels: List[int] = []
    for name in FAMILIES:
        ranks, tuples = candidates[name]
        selected: List[Tuple[int, ...]] = []
        if len(ranks) <= max_correlation and max(ranks) <= max_rank:
            for item in tuples:
                level = sum(
                    2 + 4 * (channel % n_max) + rank
                    for channel, rank in zip(item, ranks)
                )
                if level <= max_level:
                    selected.append(item)
                    levels.append(level)
        indices[name] = np.asarray(selected, dtype=np.int64).reshape(-1, len(ranks))
    return indices, np.asarray(levels, dtype=np.int64)
