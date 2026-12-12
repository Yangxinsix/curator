import abc
import math
from typing import Dict

import torch

from . import properties


class Transform(torch.nn.Module, metaclass=abc.ABCMeta):
    @abc.abstractmethod
    def forward(self, data: properties.Type) -> properties.Type:
        raise NotImplementedError


class UnitTransform(Transform):
    """Multiply observed fields by source-to-model unit factors before graph construction.

    Position and lattice units are shared. Supply an explicit factor for
    each independent label that needs conversion.
    """

    def __init__(self, unit_dict: Dict[str, float]) -> None:
        super().__init__()
        factors = {key: float(value) for key, value in unit_dict.items()}
        if not all(math.isfinite(value) for value in factors.values()):
            raise ValueError("Unit factors must be finite")
        length = factors.get(properties.positions, factors.get(properties.cell, 1.0))
        if length <= 0 or factors.get(properties.cell, length) != length:
            raise ValueError("positions and cell must share a positive length factor")
        if length != 1.0:
            factors[properties.positions] = factors[properties.cell] = length
        self.unit_dict = dict(sorted(factors.items()))

    def extra_repr(self) -> str:
        return repr(self.unit_dict)

    def forward(self, data: properties.Type) -> properties.Type:
        if self.unit_dict.get(properties.positions, 1.0) != 1.0 and properties.edge_idx in data:
            raise ValueError("Convert lengths before building the neighbor list")
        for key, factor in self.unit_dict.items():
            if key in data:
                if not data[key].is_floating_point():
                    raise ValueError(f"Cannot rescale a discrete field '{key}'")
                data[key] = data[key] * factor
        return data
