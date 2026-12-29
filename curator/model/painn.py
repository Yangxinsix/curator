"""PaiNN with shared geometry and optional scalar/vector calibration."""

import copy
import os
from collections import OrderedDict
from functools import partial
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Type, Union

import torch
from torch import nn

from curator.data import properties
from curator.layer import (
    AtomwiseNN,
    CosineCutoff,
    PainnMessage,
    PainnUpdate,
    ResidualAdd,
    SineBasis,
    VarianceScale,
)
from curator.model.base import ParameterGroup, Representation
from curator.model.features import ScalarVectorFeatureSpec


ModuleFactory = Union[nn.Module, Callable[..., nn.Module]]
LayerScaleSpec = Union[nn.Module, float, None]


def _make_module(spec: ModuleFactory, *args) -> nn.Module:
    """Hydra can supply a module instance or a partial constructor."""
    return copy.deepcopy(spec) if isinstance(spec, nn.Module) else spec(*args)


class Painn(Representation):
    """PaiNN representation with optional scalar normalization and residual scales.

    The standard embedding uses the atomic number as its row. Use
    ``atomic_number_offset=1`` for embeddings whose first row represents H.
    ``layer_scales`` takes one multiplier, module or unfitted entry per block.
    """

    def __init__(
        self,
        num_interactions: int,
        num_features: int,
        cutoff: float,
        num_basis: int = 20,
        cutoff_fn: Optional[nn.Module] = None,
        radial_basis: Optional[nn.Module] = None,
        readout: Union[AtomwiseNN, Type[AtomwiseNN], partial] = AtomwiseNN,
        heads: Optional[list] = None,
        num_elements: int = 119,
        atomic_number_offset: int = 0,
        atom_embedding: Optional[nn.Module] = None,
        activation: ModuleFactory = nn.SiLU,
        scalar_norm: Optional[ModuleFactory] = None,
        message_residual_scale: float = 1.0,
        state_vector_scale: float = 1.0,
        message_vector_scale: float = 1.0,
        inner_product_scale: float = 1.0,
        scalar_update_scale: float = 1.0,
        norm_eps: float = 1e-8,
        vector_bias: bool = False,
        update_scalar_first: bool = False,
        layer_scales: Optional[Sequence[LayerScaleSpec]] = None,
        linear_initializer: Optional[Callable[[nn.Module], None]] = None,
        reuse_geometry: Optional[bool] = None,
        cutoff_before_filter: bool = False,
        **kwargs,
    ) -> None:
        super().__init__(heads=heads)
        if min(num_interactions, num_features, num_basis, num_elements) <= 0:
            raise ValueError("PaiNN interaction, feature, basis and element counts must be positive.")
        if layer_scales is not None and len(layer_scales) != num_interactions:
            raise ValueError("layer_scales must contain one entry per PaiNN interaction.")
        self.num_elements = int(num_elements)
        self.atomic_number_offset = int(atomic_number_offset)
        self.cutoff = float(cutoff)
        self.num_interactions = int(num_interactions)
        self.num_features = int(num_features)
        self.num_basis = int(num_basis)
        self.message_residual_scale = float(message_residual_scale)
        self.norm_eps = float(norm_eps)
        self.cutoff_before_filter = bool(cutoff_before_filter)
        self.linear_initializer = linear_initializer
        # Custom layers can carry independent learned parameters, hooks or
        # stochastic state. Only share them when explicitly requested.
        self._reuse_geometry = (
            (cutoff_fn is None or type(cutoff_fn) is CosineCutoff)
            and (radial_basis is None or type(radial_basis) is SineBasis)
        ) if reuse_geometry is None else bool(reuse_geometry)
        self.cutoff_fn = cutoff_fn
        self.radial_basis = radial_basis
        self.atom_embedding = (
            nn.Embedding(self.num_elements, self.num_features)
            if atom_embedding is None else atom_embedding
        )
        self.message_layers = nn.ModuleList([
            PainnMessage(
                self.num_features, self.num_basis, self.cutoff, cutoff_fn, radial_basis,
                resnet=self.message_residual_scale == 1.0,
                activation=_make_module(activation),
                scalar_norm=None if scalar_norm is None else _make_module(scalar_norm, self.num_features),
                state_vector_scale=state_vector_scale,
                message_vector_scale=message_vector_scale,
                linear_initializer=linear_initializer,
                cutoff_before_filter=self.cutoff_before_filter,
            )
            for _ in range(self.num_interactions)
        ])
        self.update_layers = nn.ModuleList([
            PainnUpdate(
                self.num_features,
                activation=_make_module(activation),
                inner_product_scale=inner_product_scale,
                scalar_update_scale=scalar_update_scale,
                eps=self.norm_eps,
                vector_bias=vector_bias,
                scalar_first=update_scalar_first,
                linear_initializer=linear_initializer,
            )
            for _ in range(self.num_interactions)
        ])
        self.message_residuals = nn.ModuleList([
            ResidualAdd(self.message_residual_scale) for _ in range(self.num_interactions)
        ])
        self.layer_scales = nn.ModuleList(
            [nn.Identity() for _ in range(self.num_interactions)] if layer_scales is None else
            [copy.deepcopy(spec) if isinstance(spec, nn.Module) else VarianceScale(spec)
             for spec in layer_scales]
        )
        self._has_layer_scales = any(type(m) is not nn.Identity for m in self.layer_scales)
        self.readout = self._instantiate_readout(
            self._normalize_readout_factory(readout, base_cls=AtomwiseNN),
            heads=self.heads,
            in_features=self.num_features,
        )

    def __getstate__(self):
        state = super().__getstate__()
        state.pop("_lammps_blocks", None)
        return state

    @torch.jit.unused
    def compile_lammps_blocks(self, backend="inductor") -> None:
        """Compile just the tensor operations for the folded single-rank ML-IAP path."""
        if self.training:
            raise RuntimeError("PaiNN LAMMPS compilation requires eval mode.")
        if not callable(getattr(torch, "compile", None)):
            raise RuntimeError("CURATOR_PAINN_COMPILE requires torch.compile. Disable it to run eager inference.")
        options = {}
        if backend == "inductor":
            options["options"] = {"compile_threads": int(os.getenv("TORCHINDUCTOR_COMPILE_THREADS", "1"))}
        self._lammps_blocks = [
            tuple(torch.compile(layer, backend=backend, fullgraph=True, dynamic=True, **options)
                  for layer in pair)
            for pair in zip(self.message_layers, self.update_layers)
        ]

    def __setstate__(self, state):
        super().__setstate__(state)
        self.num_elements = state.get("num_elements", 119)
        self.atomic_number_offset = state.get("atomic_number_offset", 0)
        self.message_residual_scale = state.get("message_residual_scale", 1.0)
        self.norm_eps = state.get("norm_eps", 1e-8)
        self.linear_initializer = state.get("linear_initializer")
        self.cutoff_before_filter = state.get("cutoff_before_filter", False)
        self._reuse_geometry = state.get("_reuse_geometry", False)
        # Original agent-curator pickles put the radial encoding on the parent
        # and applied both residuals outside the message and update modules.
        if hasattr(self, "radial_encoding"):
            self.cutoff_fn = self.radial_encoding.cutoff_fn
            self.radial_basis = self.radial_encoding.basis
            del self.radial_encoding
            self._reuse_geometry = True
            self.cutoff_before_filter = True
            for message, update in zip(self.message_layers, self.update_layers):
                message.cutoff = self.cutoff
                message.cutoff_fn = self.cutoff_fn
                message.radial_basis = self.radial_basis
                message.cutoff_before_filter = True
                message.resnet = self.message_residual_scale == 1.0
                update.resnet = True
        if not hasattr(self, "message_residuals"):
            self.message_residuals = nn.ModuleList([
                ResidualAdd(self.message_residual_scale) for _ in range(self.num_interactions)
            ])
        if not hasattr(self, "layer_scales"):
            self.layer_scales = nn.ModuleList([nn.Identity() for _ in range(self.num_interactions)])
        self._has_layer_scales = any(type(m) is not nn.Identity for m in self.layer_scales)

    def export_init_kwargs(self) -> Dict[str, Any]:
        message, update = self.message_layers[0], self.update_layers[0]
        rep_config = {
            "num_interactions": self.num_interactions,
            "num_features": self.num_features,
            "cutoff": self.cutoff,
            "num_basis": self.num_basis,
            "num_elements": self.num_elements,
            "atomic_number_offset": self.atomic_number_offset,
            "atom_embedding": copy.deepcopy(self.atom_embedding),
            "cutoff_fn": copy.deepcopy(self.cutoff_fn),
            "radial_basis": copy.deepcopy(self.radial_basis),
            "reuse_geometry": self._reuse_geometry,
            "cutoff_before_filter": self.cutoff_before_filter,
            "activation": copy.deepcopy(message.scalar_message_mlp[1]),
            "scalar_norm": copy.deepcopy(message.scalar_norm),
            "message_residual_scale": self.message_residual_scale,
            "state_vector_scale": message.state_vector_scale,
            "message_vector_scale": message.message_vector_scale,
            "inner_product_scale": update.inner_product_scale,
            "scalar_update_scale": update.scalar_update_scale,
            "norm_eps": self.norm_eps,
            "update_scalar_first": update.scalar_first,
            "layer_scales": copy.deepcopy(list(self.layer_scales)) if self._has_layer_scales else None,
            "linear_initializer": self.linear_initializer,
        }
        if hasattr(self.readout, "heads"):
            readout_kwargs: Dict[str, Any] = {"heads": list(self.readout.heads)}
            if getattr(self.readout, "separate_heads", False):
                readout_kwargs["separate_heads"] = True
            rep_config["readout"] = partial(self.readout.__class__, **readout_kwargs)
        return rep_config

    def forward(self, data: properties.Type) -> properties.Type:
        mask = data.get("edge_mask")
        edge_cache = self._apply_cutoff_mask(data, self.cutoff)
        geometry: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None
        atom_types = data[properties.Z]
        if self.atomic_number_offset:
            atom_types = atom_types - self.atomic_number_offset
            if "node_mask" in data:
                atom_types = torch.where(data["node_mask"], atom_types, 0)
        node_scalar = self.atom_embedding(atom_types)
        node_vector = data[properties.edge_diff].new_zeros((node_scalar.shape[0], self.num_features * 3))
        node_feat = torch.cat([node_scalar, node_vector], dim=-1)
        data[properties.node_embedding] = node_scalar

        for index, (message, update, residual, layer_scale) in enumerate(zip(
            self.message_layers, self.update_layers, self.message_residuals, self.layer_scales,
        )):
            if self._reuse_geometry and geometry is None:
                geometry = message.geometry(data[properties.edge_dist], data[properties.edge_diff], mask)
            resnet = message.resnet
            if not torch.jit.is_scripting():
                # Keep the original modules for training and halo or feature hooks.
                blocks = None if self.training else getattr(self, "_lammps_blocks", None)
                if (blocks is not None and not message._forward_pre_hooks and not message._forward_hooks
                        and not update._forward_pre_hooks and not update._forward_hooks):
                    message, update = blocks[index]
            result = message(
                node_feat,
                data[properties.edge_idx],
                data[properties.edge_dist],
                data[properties.edge_diff],
                geometry=geometry,
                edge_mask=mask,
            )
            if not resnet:
                # The message is a delta. Only scalar residuals are scaled.
                scalar = residual(node_feat[:, :self.num_features], result[:, :self.num_features])
                vector = node_feat[:, self.num_features:] + result[:, self.num_features:]
                result = torch.cat([scalar, vector], dim=-1)
            node_feat = update(result)
            if self._has_layer_scales:
                scalar = node_feat[:, :self.num_features]
                if torch.jit.is_scripting():
                    scalar = layer_scale(scalar)
                elif isinstance(layer_scale, VarianceScale):
                    scalar = layer_scale(scalar, mask=data.get("node_mask"))
                else:
                    scalar = layer_scale(scalar)
                node_feat = torch.cat([scalar, node_feat[:, self.num_features:]], dim=-1)

        data[properties.node_feat] = node_feat[:, :self.num_features]
        data[properties.node_final_feature] = data[properties.node_feat]
        data[properties.node_vect] = node_feat[:, self.num_features:].reshape(-1, 3, self.num_features)
        data = self.readout(data)
        self._restore_cutoff_mask(data, edge_cache)
        return data

    @torch.jit.unused
    def direct_force_feature_spec(self) -> ScalarVectorFeatureSpec:
        return ScalarVectorFeatureSpec(
            scalar_key=properties.node_feat,
            vector_key=properties.node_vect,
            scalar_channels=self.num_features,
            vector_channels=self.num_features,
        )

    def module_groups(self):
        return OrderedDict(
            (
                ("embedding", [self.atom_embedding]),
                ("message_layers", [self.message_layers]),
                ("update_layers", [self.update_layers]),
                ("readout", [self.readout]),
            )
        )

    def parameter_groups(self) -> List[ParameterGroup]:
        return super().parameter_groups()
