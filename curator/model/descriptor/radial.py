"""Stable radial terms shared by local descriptors and force training."""

import torch

from curator.layer import BesselBasis, PolynomialCutoff


class StableBesselBasis(BesselBasis):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Direct differentiation of sin(w*r)/r loses curvature near zero.
        angle = x.unsqueeze(-1) * self.bessel_weights
        small = angle.abs() < 0.05
        x2 = angle.square()
        series = 1.0 + x2 * (-1.0 / 6.0 + x2 * (1.0 / 120.0 - x2 / 5040.0))
        safe = torch.where(small, 1.0, angle)
        return (self.prefactor * self.bessel_weights) * torch.where(
            small, series, torch.sin(safe) / safe
        )


class StablePolynomialCutoff(PolynomialCutoff):
    def forward(self, distance: torch.Tensor) -> torch.Tensor:
        x = torch.clamp(distance / self.cutoff, max=1.0)
        y = 1.0 - x
        # Factor out the triple root at the cutoff for the default power.
        if self.p == 6.0:
            return y**3 * (1.0 + x * (3.0 + x * (6.0 + x * (10.0 + x * (15.0 + x * 21.0)))))
        c = self.p * (self.p + 1.0) * 0.5
        return 1.0 - x**self.p * (1.0 + y * (self.p + c * y))


def active_geometry(diff: torch.Tensor, cutoff: float) -> tuple[torch.Tensor, torch.Tensor]:
    """Use a nonzero direction outside the cutoff for zero-length (masked) edges.

    Mask before computing the norm and angular terms. A zero edge contributes
    no energy and must also have finite first and second derivatives.
    """
    active = diff.square().sum(-1, keepdim=True) > 0
    safe = torch.where(active, diff, cutoff)
    return safe, torch.linalg.vector_norm(safe, dim=-1)
