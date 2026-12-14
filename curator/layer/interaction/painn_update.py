"""PaiNN intra-atomic scalar and vector mixing."""

from typing import Callable, Optional

import torch
from torch import nn

from .._ops import ScalarLinear
from ..norm import safe_norm


class PainnUpdate(nn.Module):
    def __init__(
        self,
        num_features: int,
        activation: Optional[nn.Module] = None,
        inner_product_scale: float = 1.0,
        scalar_update_scale: float = 1.0,
        eps: float = 1e-8,
        vector_bias: bool = False,
        scalar_first: bool = False,
        resnet: bool = True,
        linear_initializer: Optional[Callable[[nn.Module], None]] = None,
    ) -> None:
        super().__init__()
        if vector_bias:
            raise ValueError("A fixed Cartesian vector bias breaks rotation equivariance.")
        if eps < 0.0:
            raise ValueError("eps must be nonnegative.")
        self.num_features = num_features
        self.inner_product_scale = float(inner_product_scale)
        self.scalar_update_scale = float(scalar_update_scale)
        self.eps = float(eps)
        self.resnet = resnet
        self.scalar_first = bool(scalar_first)
        self.update_U = ScalarLinear(num_features, num_features, bias=False)
        self.update_V = ScalarLinear(num_features, num_features, bias=False)
        self.update_mlp = nn.Sequential(
            ScalarLinear(2 * num_features, num_features, bias=True),
            nn.SiLU() if activation is None else activation,
            ScalarLinear(num_features, 3 * num_features, bias=True),
        )
        if linear_initializer is not None:
            for layer in (self.update_U, self.update_V, self.update_mlp[0], self.update_mlp[2]):
                linear_initializer(layer)

    def _load_from_state_dict(self, state_dict, prefix, *args):
        # Historical checkpoints stored a fixed Cartesian bias in both maps.
        state_dict.pop(prefix + "update_U.bias", None)
        state_dict.pop(prefix + "update_V.bias", None)
        super()._load_from_state_dict(state_dict, prefix, *args)

    def __setstate__(self, state):
        super().__setstate__(state)
        # Pickled model objects bypass __init__ and state-dict loading.
        self.update_U.bias = None
        self.update_V.bias = None
        self.inner_product_scale = state.get("inner_product_scale", 1.0)
        self.scalar_update_scale = state.get("scalar_update_scale", 1.0)
        self.eps = state.get("eps", 1e-8)
        self.resnet = state.get("resnet", True)
        self.scalar_first = state.get("scalar_first", False)

    def forward(self, node_feat: torch.Tensor) -> torch.Tensor:
        node_scalar, node_vector = torch.split(
            node_feat, [self.num_features, 3 * self.num_features], dim=1,
        )
        node_vector = node_vector.reshape(-1, 3, self.num_features)
        Uv = self.update_U(node_vector)
        Vv = self.update_V(node_vector)
        vector_norm = safe_norm(Vv, dim=1, eps=self.eps)
        update_input = (
            torch.cat((node_scalar, vector_norm), dim=1)
            if self.scalar_first
            else torch.cat((vector_norm, node_scalar), dim=1)
        )
        a_vv, a_sv, a_ss = self.update_mlp(update_input).split(self.num_features, dim=1)
        delta_v = a_vv.unsqueeze(1) * Uv
        inner_product = torch.sum(Uv * Vv, dim=1)
        if self.inner_product_scale != 1.0:
            inner_product = inner_product * self.inner_product_scale
        delta_s = a_sv * inner_product + a_ss
        if self.scalar_update_scale != 1.0:
            delta_s = delta_s * self.scalar_update_scale
        residual = torch.cat([delta_s, delta_v.reshape(-1, 3 * self.num_features)], dim=1)
        return node_feat + residual if self.resnet else residual
