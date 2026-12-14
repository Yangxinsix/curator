"""Cutoff functions for eager training and recursive TorchScript export.

Scripting these helpers before training can corrupt parameter gradients of
vectorized Hessian losses after JIT warmup. Export scripts them recursively.
"""

import torch
import abc

class CutoffFunction(torch.nn.Module, metaclass=abc.ABCMeta):
    @abc.abstractmethod
    def forward(self):
        pass


def _cosine_cutoff(edge_dist: torch.Tensor, cutoff: float) -> torch.Tensor:
    """
    Calculate cutoff value based on distance.
    This uses the cosine Behler-Parinello cutoff function:

    f(d) = 0.5*(cos(pi*d/d_cut)+1) for d < d_cut and 0 otherwise
    """

    return torch.where(
        edge_dist < cutoff,
        0.5 * (torch.cos(torch.pi * edge_dist / cutoff) + 1),
        torch.tensor(0.0, device=edge_dist.device, dtype=edge_dist.dtype),
    )

class CosineCutoff(CutoffFunction):
    def __init__(self, cutoff: float):
        super().__init__()
        self.cutoff = cutoff
    
    def forward(self, edge_dist: torch.Tensor) -> torch.Tensor:
        return _cosine_cutoff(edge_dist, self.cutoff)


def _poly_cutoff(x: torch.Tensor, factor: float, p: float = 6.0) -> torch.Tensor:
    x = x * factor

    out = 1.0
    out = out - (((p + 1.0) * (p + 2.0) / 2.0) * torch.pow(x, p))
    out = out + (p * (p + 2.0) * torch.pow(x, p + 1.0))
    out = out - ((p * (p + 1.0) / 2) * torch.pow(x, p + 2.0))

    return out * (x < 1.0)


class PolynomialCutoff(CutoffFunction):
    _factor: float
    p: float

    def __init__(self, cutoff: float, power: float = 6):
        r"""Polynomial cutoff, as proposed in DimeNet: https://arxiv.org/abs/2003.03123


        Parameters
        ----------
        cutoff : float
            Cutoff radius

        power : int
            Power used in envelope function
        """
        super().__init__()
        assert power >= 2.0
        self.cutoff = cutoff
        self.p = float(power)
        self._factor = 1.0 / float(cutoff)

    def forward(self, x):
        """
        Evaluate cutoff function.

        x: torch.Tensor, input distance
        """
        return _poly_cutoff(x, self._factor, p=self.p)
    
    def __repr__(self):
        return f"{self.__class__.__name__}(cutoff={self.cutoff}, power={self.p})"
