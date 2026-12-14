import os

import torch
from torch import nn
from .._ops import ScalarLinear
from .base import Interaction
from ..cutoff import CosineCutoff
from ..radial_basis import SineBasis
from typing import Any, Callable, Optional, Tuple
try:
    from torch_scatter import scatter_add
except ImportError:
    from curator.utils import scatter_add

class PainnMessage(Interaction):
    """Message function"""
    def __init__(
        self, 
        num_features: int,
        num_basis: int,
        cutoff: float,
        cutoff_fn: Optional[nn.Module] = None,
        radial_basis: Optional[nn.Module] = None,
        resnet: bool = True,
        *,
        activation: Optional[nn.Module] = None,
        scalar_norm: Optional[nn.Module] = None,
        state_vector_scale: float = 1.0,
        message_vector_scale: float = 1.0,
        linear_initializer: Optional[Callable[[nn.Module], None]] = None,
        cutoff_before_filter: bool = False,
    ):
        super().__init__()
        
        self.num_basis = num_basis
        self.num_features = num_features
        self.cutoff = cutoff
        self.resnet = resnet
        self.state_vector_scale = float(state_vector_scale)
        self.message_vector_scale = float(message_vector_scale)
        self.scalar_norm = nn.Identity() if scalar_norm is None else scalar_norm
        self.cutoff_before_filter = bool(cutoff_before_filter)
        
        if cutoff_fn is None:
            cutoff_fn = CosineCutoff(cutoff=self.cutoff)
        if radial_basis is None:
            radial_basis = SineBasis(cutoff=self.cutoff, num_basis=self.num_basis)
        self.cutoff_fn = cutoff_fn
        self.radial_basis = radial_basis
        
        self.scalar_message_mlp = nn.Sequential(
            ScalarLinear(num_features, num_features, bias=True),
            nn.SiLU() if activation is None else activation,
            ScalarLinear(num_features, num_features * 3, bias=True),
        )
        
        self.filter_layer = ScalarLinear(num_basis, num_features * 3, bias=True)
        if linear_initializer is not None:
            for layer in (self.scalar_message_mlp[0], self.scalar_message_mlp[2], self.filter_layer):
                linear_initializer(layer)

    def __setstate__(self, state):
        super().__setstate__(state)
        self.state_vector_scale = state.get("state_vector_scale", 1.0)
        self.message_vector_scale = state.get("message_vector_scale", 1.0)
        self.cutoff_before_filter = state.get("cutoff_before_filter", False)
        if not hasattr(self, "scalar_norm"):
            self.scalar_norm = nn.Identity()

    def geometry(
        self, edge_dist: torch.Tensor, edge_diff: torch.Tensor,
        edge_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        envelope = self.cutoff_fn(edge_dist)
        if edge_mask is not None:
            envelope = torch.where(edge_mask & (edge_dist < self.cutoff), envelope, 0.0)
        return self.radial_basis(edge_dist), envelope.unsqueeze(-1), edge_diff / edge_dist.unsqueeze(-1)

    @torch.jit.unused
    def _fused_messages(self, node_scalar, node_vector, filter_weight, direction, edge_idx):
        if os.environ.get("CURATOR_PAINN_FUSED") != "1" or torch.jit.is_tracing():
            return None
        if hasattr(getattr(torch, "compiler", None), "is_compiling") and torch.compiler.is_compiling():
            return None
        try:
            from curator.native.painn import fused_painn_messages
        except ImportError as exc:
            if exc.name == "curator.native._neighbors":
                return None
            raise
        return fused_painn_messages(
            node_scalar, node_vector, filter_weight, direction, edge_idx,
            fallback=self._sum_messages,
        )

    def _sum_messages(self, node_scalar, node_vector, filter_weight, direction, edge_idx):
        filter_out = filter_weight * node_scalar[edge_idx[:, 1]]
        gate_state_vector, gate_edge_vector, message_scalar = torch.split(
            filter_out,
            self.num_features,
            dim=1,
        )

        # num_pairs * 3 * num_features, num_pairs * num_features
        message_vector = node_vector[edge_idx[:, 1]].reshape(-1, 3, self.num_features) * gate_state_vector.unsqueeze(1)
        edge_vector = gate_edge_vector.unsqueeze(1) * direction.unsqueeze(-1)
        message_vector = (message_vector + edge_vector).reshape(-1, self.num_features * 3)

        # sum message
        out_scalar = torch.zeros(
            (node_scalar.shape[0], message_scalar.shape[1]),
            device=message_scalar.device,
            dtype=message_scalar.dtype,
        )
        out_vector = torch.zeros(
            (node_vector.shape[0], message_vector.shape[1]),
            device=message_vector.device,
            dtype=message_vector.dtype,
        )
        residual_scalar = scatter_add(message_scalar, edge_idx[:, 0], dim=0, out=out_scalar)
        residual_vector = scatter_add(message_vector, edge_idx[:, 0], dim=0, out=out_vector)
        return torch.cat([residual_scalar, residual_vector], dim=-1)

    def forward(
        self, 
        node_feat,
        edge_idx,
        edge_dist,
        edge_diff,
        lammps_data: Optional[Any] = None,
        n_local: Optional[int] = None,
        n_ghost: Optional[int] = None,
        geometry: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None,
        edge_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if not torch.jit.is_scripting() and lammps_data is not None:
            # Halo exchange appends ghost rows. A first block can already
            # have ghost species in its input, so send owned rows only.
            node_feat = self.truncate_ghost(node_feat, n_local)
        if geometry is None:
            geometry = self.geometry(edge_dist, edge_diff, edge_mask)
        basis, envelope, direction = geometry
        if self.cutoff_before_filter:
            # Old agent-curator models multiplied the basis before the affine
            # map. Their bias is active on real edges, never on padding.
            filter_weight = self.filter_layer(basis * envelope)
            if edge_mask is not None:
                active = edge_mask & (edge_dist < self.cutoff)
                filter_weight = torch.where(active[:, None], filter_weight, 0.0)
        else:
            filter_weight = self.filter_layer(basis) * envelope

        node_scalar, node_vector = torch.split(node_feat, [self.num_features * 1, self.num_features * 3], dim=-1)
        node_scalar = self.scalar_message_mlp(self.scalar_norm(node_scalar.clone()))
        # Apply constant factors per node so the reference and fused message
        # reductions use identical operands without allocating edge temporaries.
        if self.state_vector_scale != 1.0:
            node_vector = node_vector * self.state_vector_scale
        if self.message_vector_scale != 1.0:
            vector_gates, scalar = node_scalar.split([2 * self.num_features, self.num_features], dim=1)
            node_scalar = torch.cat((vector_gates * self.message_vector_scale, scalar), dim=1)

        # exchange node features between processors
        new_node_feat = torch.cat([node_scalar, node_vector], dim=-1)
        new_node_feat = self.exchange_info(new_node_feat, lammps_data, n_ghost)
        node_scalar, node_vector = new_node_feat.split([self.num_features * 3, self.num_features * 3], dim=-1)

        residual: Optional[torch.Tensor] = None
        if not torch.jit.is_scripting():
            if not self.training and node_scalar.is_cuda:
                residual = self._fused_messages(node_scalar, node_vector, filter_weight, direction, edge_idx)
        if residual is None:
            residual = self._sum_messages(node_scalar, node_vector, filter_weight, direction, edge_idx)

        residual = self.truncate_ghost(residual, n_local)
        if not self.resnet:
            return residual
        return self.truncate_ghost(node_feat, n_local) + residual
