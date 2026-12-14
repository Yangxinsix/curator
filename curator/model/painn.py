import copy
import torch
from collections import OrderedDict
from torch import nn
from typing import Tuple, List, Optional, Dict, Type, Union, Any
from functools import partial

from curator.data import (
    properties,
)
from curator.layer import (
    PainnMessage, 
    PainnUpdate,
    AtomwiseNN,
    CosineCutoff,
    SineBasis,
)
from curator.model.base import ParameterGroup, Representation
from curator.model.features import ScalarVectorFeatureSpec


class Painn(Representation):
    """Painn without edge updating"""
    def __init__(
        self, 
        num_interactions: int, 
        num_features: int,
        cutoff: float,
        num_basis: int = 20,
        cutoff_fn: Optional[nn.Module]=None,
        radial_basis: Optional[nn.Module]=None,
        readout: Union[AtomwiseNN, Type[AtomwiseNN], partial] = AtomwiseNN,
        heads: Optional[list] = None,
        num_elements: int = 119,
        atomic_number_offset: int = 0,
        atom_embedding: Optional[nn.Module] = None,
        **kwargs,
    ):
        """Painn without edge updating

        Args:
            num_interactions (int): Number of interaction blocks
            num_features (int): Number of features
            cutoff (float): Cutoff radius
            num_basis (int, optional): Number of radial basis. Defaults to 20.
            cutoff_fn (Optional[nn.Module], optional): Cutoff function. Defaults to None.
            radial_basis (Optional[nn.Module], optional): Radial basis. Defaults to None.
        """
        super().__init__(heads=heads)
        
        if num_elements <= 0:
            raise ValueError("num_elements must be positive.")
        self.num_elements = int(num_elements)
        self.atomic_number_offset = int(atomic_number_offset)
        self.cutoff = cutoff
        self.num_interactions = num_interactions
        self.num_features = num_features
        self.num_basis = num_basis
        # Share only the standard stateless geometry. Custom layers can carry
        # independent learned parameters, hooks or stochastic state.
        self._reuse_geometry = (
            (cutoff_fn is None or type(cutoff_fn) is CosineCutoff)
            and (radial_basis is None or type(radial_basis) is SineBasis)
        )
        self.cutoff_fn = cutoff_fn
        self.radial_basis = radial_basis

        # Setup atom embeddings
        self.atom_embedding = (
            nn.Embedding(self.num_elements, num_features)
            if atom_embedding is None else atom_embedding
        )

        # Setup message-passing layers
        self.message_layers = nn.ModuleList(
            [
                PainnMessage(self.num_features, self.num_basis, self.cutoff, cutoff_fn, radial_basis)
                for _ in range(self.num_interactions)
            ]
        )
        self.update_layers = nn.ModuleList(
            [
                PainnUpdate(self.num_features)
                for _ in range(self.num_interactions)
            ]            
        )
        
        readout = self._normalize_readout_factory(
            readout,
            base_cls=AtomwiseNN,
        )

        # Setup readout function
        self.readout = self._instantiate_readout(
            readout,
            heads=self.heads,
            in_features=self.num_features,
        )

    def export_init_kwargs(self) -> Dict[str, Any]:
        rep_config = {
            "num_interactions": self.num_interactions,
            "num_features": self.num_features,
            "cutoff": self.cutoff,
            "num_basis": self.num_basis,
            "num_elements": getattr(self, "num_elements", 119),
            "atomic_number_offset": getattr(self, "atomic_number_offset", 0),
            "atom_embedding": copy.deepcopy(self.atom_embedding),
            "cutoff_fn": self.cutoff_fn,
            "radial_basis": self.radial_basis,
        }
        readout = getattr(self, "readout", None)
        if readout is not None and hasattr(readout, "heads"):
            readout_kwargs: Dict[str, Any] = {"heads": list(readout.heads)}
            if getattr(readout, "separate_heads", False):
                readout_kwargs["separate_heads"] = True
            rep_config["readout"] = partial(readout.__class__, **readout_kwargs)
        return rep_config

    def forward(
        self, 
        data: properties.Type,
        lammps_data: Optional[Any] = None,
        n_local: Optional[int] = None,
        n_ghost: Optional[int] = None,
    ) -> properties.Type:
        # add mask for local interaction part
        mask = data.get("edge_mask")
        edge_cache = self._apply_cutoff_mask(data, self.cutoff) if mask is None else None
        geometry: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None
        atom_types = data[properties.Z]
        offset = getattr(self, "atomic_number_offset", 0)
        if offset:
            atom_types = atom_types - offset
            if "node_mask" in data:
                atom_types = torch.where(data["node_mask"], atom_types, 0)
        node_scalar = self.atom_embedding(atom_types)
        total_atoms = node_scalar.shape[0]
        node_vector = torch.zeros(
            (total_atoms, self.num_features * 3),
            device=data[properties.edge_diff].device,
            dtype=data[properties.edge_diff].dtype,
        )
        node_feat = torch.cat([node_scalar, node_vector], dim=-1)
        data[properties.node_embedding] = node_scalar        # store node embedding for some modules (charge equilibration)
        
        for message_layer, update_layer in zip(self.message_layers, self.update_layers):
            if getattr(self, "_reuse_geometry", False) and geometry is None:
                geometry = message_layer.geometry(data[properties.edge_dist], data[properties.edge_diff], mask)
            node_feat = message_layer(
                node_feat,
                data[properties.edge_idx],
                data[properties.edge_dist],
                data[properties.edge_diff],
                lammps_data=lammps_data,
                n_local=n_local,
                n_ghost=n_ghost,
                geometry=geometry,
                edge_mask=mask,
            )
            node_feat = update_layer(node_feat)
        
        data[properties.node_feat] = node_feat[:, :self.num_features]
        data[properties.node_final_feature] = data[properties.node_feat]
        data[properties.node_vect] = node_feat[:, self.num_features:].reshape(-1, 3, self.num_features)
        data = self.readout(data)

        # restore neighbor list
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
