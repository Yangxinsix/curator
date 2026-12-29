"""Static DPA4C descriptor layout and ordered bispectrum indices."""

from collections.abc import Sequence
from itertools import combinations_with_replacement
from math import ceil, factorial, sqrt
from numbers import Integral

import numpy as np


def degree_channels(channels: int, l_max: int) -> list[int]:
    if not isinstance(channels, Integral) or channels not in {8, 16, 32, 64, 128}:
        raise ValueError("DPA4C channels must be one of 8, 16, 32, 64, or 128")
    if not isinstance(l_max, Integral) or l_max not in {2, 3, 4}:
        raise ValueError("DPA4C l_max must be 2, 3, or 4")
    degree_one = max(4, 2 ** ceil(0.5 * np.log2(channels)))
    return [channels, degree_one, max(4, degree_one // 2)] + [1] * (l_max - 2)


def degree_triples(l_max: int) -> list[tuple[int, int, int]]:
    return [
        (left, middle, right)
        for left in range(1, l_max + 1)
        for middle in range(left, l_max + 1)
        for right in range(middle, l_max + 1)
        if right <= left + middle and (left + middle + right) % 2 == 0
    ]


def probe_entries(
    degrees: tuple[int, int, int], ranks: Sequence[int],
) -> tuple[list[tuple[int, int, int]], list[float]]:
    widths = [ranks[degree - 1] for degree in degrees]
    entries: list[tuple[int, int, int]] = []
    scales: list[float] = []
    if degrees[0] == degrees[2]:
        for entry in combinations_with_replacement(range(widths[0]), 3):
            multiplicity = factorial(3)
            for value in set(entry):
                multiplicity //= factorial(entry.count(value))
            entries.append(entry)
            scales.append(sqrt(float(multiplicity)))
    elif degrees[0] == degrees[1]:
        for first, second in combinations_with_replacement(range(widths[0]), 2):
            for third in range(widths[2]):
                entries.append((first, second, third))
                scales.append(1.0 if first == second else sqrt(2.0))
    elif degrees[1] == degrees[2]:
        for first in range(widths[0]):
            for second, third in combinations_with_replacement(range(widths[1]), 2):
                entries.append((first, second, third))
                scales.append(1.0 if second == third else sqrt(2.0))
    else:
        for first in range(widths[0]):
            for second in range(widths[1]):
                for third in range(widths[2]):
                    entries.append((first, second, third))
                    scales.append(1.0)
    return entries, scales
