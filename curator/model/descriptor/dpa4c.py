"""Angular basis and bispectrum constants shared by DPA4C evaluators."""

from itertools import combinations_with_replacement
from math import ceil, factorial, sqrt

import numpy as np
import torch


def _degree_channels(channels: int, l_max: int) -> list[int]:
    if channels not in {8, 16, 32, 64, 128}:
        raise ValueError("DPA4C channels must be one of 8, 16, 32, 64, or 128")
    if l_max not in {2, 3, 4}:
        raise ValueError("DPA4C l_max must be 2, 3, or 4")
    degree_one = max(4, 2 ** ceil(0.5 * np.log2(channels)))
    return [channels, degree_one, max(4, degree_one // 2)] + [1] * (l_max - 2)


def _angular_basis(direction: torch.Tensor, l_max: int) -> torch.Tensor:
    """Real solid harmonics in DPA4C Supplementary Eq. (S1)."""
    x, y, z = direction.unbind(-1)
    squared_norm = direction.square().sum(dim=-1)
    blocks: list[torch.Tensor] = [torch.ones_like(x).unsqueeze(-1)]
    blocks.append(torch.stack((x, y, z), dim=-1))
    blocks.append(
        torch.stack(
            (
                sqrt(3.0) * x * y,
                sqrt(3.0) * y * z,
                0.5 * (3.0 * z.square() - squared_norm),
                sqrt(3.0) * x * z,
                0.5 * sqrt(3.0) * (x.square() - y.square()),
            ),
            dim=-1,
        )
    )
    if l_max >= 3:
        blocks.append(
            torch.stack(
                (
                    sqrt(5.0 / 8.0) * y * (3.0 * x.square() - y.square()),
                    sqrt(15.0) * x * y * z,
                    sqrt(3.0 / 8.0) * y * (5.0 * z.square() - squared_norm),
                    0.5 * z * (5.0 * z.square() - 3.0 * squared_norm),
                    sqrt(3.0 / 8.0) * x * (5.0 * z.square() - squared_norm),
                    0.5 * sqrt(15.0) * z * (x.square() - y.square()),
                    sqrt(5.0 / 8.0) * x * (x.square() - 3.0 * y.square()),
                ),
                dim=-1,
            )
        )
    if l_max >= 4:
        z2 = z.square()
        x2_minus_y2 = x.square() - y.square()
        blocks.append(
            torch.stack(
                (
                    0.5 * sqrt(35.0) * x * y * x2_minus_y2,
                    0.25 * sqrt(70.0) * y * z * (3.0 * x.square() - y.square()),
                    0.5 * sqrt(5.0) * x * y * (7.0 * z2 - squared_norm),
                    0.25 * sqrt(10.0) * y * z * (7.0 * z2 - 3.0 * squared_norm),
                    0.125 * (35.0 * z2.square() - 30.0 * z2 * squared_norm + 3.0 * squared_norm.square()),
                    0.25 * sqrt(10.0) * x * z * (7.0 * z2 - 3.0 * squared_norm),
                    0.25 * sqrt(5.0) * x2_minus_y2 * (7.0 * z2 - squared_norm),
                    0.25 * sqrt(70.0) * x * z * (x.square() - 3.0 * y.square()),
                    0.125 * sqrt(35.0) * (x.pow(4) - 6.0 * x.square() * y.square() + y.pow(4)),
                ),
                dim=-1,
            )
        )
    return torch.cat(blocks, dim=-1)


def _packed_l2_to_stf(packed: torch.Tensor) -> torch.Tensor:
    """DPA4C Eq. (15), preserving the Euclidean/Frobenius inner product."""
    q0, q1, q2, q3, q4 = packed.unbind(-1)
    inv_sqrt_two = 1.0 / sqrt(2.0)
    inv_sqrt_six = 1.0 / sqrt(6.0)
    qxy = q0 * inv_sqrt_two
    qyz = q1 * inv_sqrt_two
    qxz = q3 * inv_sqrt_two
    qxx = -q2 * inv_sqrt_six + q4 * inv_sqrt_two
    qyy = -q2 * inv_sqrt_six - q4 * inv_sqrt_two
    qzz = 2.0 * q2 * inv_sqrt_six
    return torch.stack(
        (
            torch.stack((qxx, qxy, qxz), dim=-1),
            torch.stack((qxy, qyy, qyz), dim=-1),
            torch.stack((qxz, qyz, qzz), dim=-1),
        ),
        dim=-2,
    )


def _degree_triples(l_max: int) -> list[tuple[int, int, int]]:
    return [
        (left, middle, right)
        for left in range(1, l_max + 1)
        for middle in range(left, l_max + 1)
        for right in range(middle, l_max + 1)
        if right <= left + middle and (left + middle + right) % 2 == 0
    ]


def _probe_entries(
    degrees: tuple[int, int, int], ranks: list[int], *, dtype: torch.dtype | None = None
) -> tuple[torch.Tensor, torch.Tensor]:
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
    return torch.tensor(entries, dtype=torch.long), torch.tensor(scales, dtype=dtype)


def _gaunt_coupling(degrees: tuple[int, int, int], l_max: int) -> torch.Tensor:
    """Evaluate Eq. (25) with a polynomial-exact product quadrature."""
    z, weights = np.polynomial.legendre.leggauss(16)
    phi = np.arange(32, dtype=np.float64) * (2.0 * np.pi / 32.0)
    radius = np.sqrt(1.0 - z[:, None] ** 2)
    points = np.stack(
        (
            (radius * np.cos(phi)[None, :]).reshape(-1),
            (radius * np.sin(phi)[None, :]).reshape(-1),
            np.broadcast_to(z[:, None], (16, 32)).reshape(-1),
        ),
        axis=-1,
    )
    quadrature = torch.from_numpy(np.repeat(weights, 32) * (2.0 * np.pi / 32.0))
    basis = _angular_basis(torch.from_numpy(points), l_max)
    blocks = [basis[:, degree**2 : (degree + 1) ** 2] for degree in degrees]
    coupling = torch.einsum("n,na,nb,nc->abc", quadrature, *blocks)
    coupling = coupling / torch.linalg.vector_norm(coupling)
    significant = coupling.flatten().abs() > 1.0e-13
    first = coupling.flatten()[significant][0]
    return coupling * torch.where(first < 0.0, -1.0, 1.0)
