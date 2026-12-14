from __future__ import annotations

from collections import OrderedDict
from functools import lru_cache
from itertools import combinations_with_replacement
from typing import Any, Dict, List, Optional, Union

import torch
from ase.data import atomic_numbers
from e3nn import o3
from torch import nn

from curator.data import properties
from curator.layer import (
    CosineCutoff,
    GaussianBasis,
    OneHotAtomEncoding,
    RadialBasisEdgeEncoding,
    SineBasis,
    SphericalHarmonicEdgeAttrs,
)
from curator.layer.utils import U_matrix_real
from curator.model.base import ParameterGroup, Representation
from curator.model.descriptor import neighbor_density
from curator.model.descriptor.outputs import descriptor_edges, descriptor_outputs
from curator.model.descriptor.radial import StableBesselBasis, StablePolynomialCutoff, active_geometry


@lru_cache(maxsize=None)
def _angular_contractions(
    l_max: int,
    correlation: int,
    dtype: torch.dtype,
) -> tuple[torch.Tensor, ...]:
    irreps = o3.Irreps.spherical_harmonics(l_max)
    return tuple(
        U_matrix_real(
            irreps_in=irreps,
            irreps_out="1x0e",
            correlation=order,
            dtype=dtype,
        )[-1]
        for order in range(1, correlation + 1)
    )


class ACE(Representation):
    """Strictly local linear atomic cluster expansion.

    Neighbor density channels are the Cartesian product of neighbor species
    and radial basis index. Angular products are contracted to real scalars by
    the same ``U_matrix_real`` convention already used by Curator's MACE
    layers. Atomic energy is linear in the resulting invariant basis.

    ``correlation`` is the maximum polynomial degree in the neighbor density;
    the corresponding maximum body order is ``correlation + 1`` after adding
    the center atom. ``inference_backend="native"`` selects the analytic CUDA
    evaluator. Its private autograd wrapper uses a CUDA parameter backward for
    pure energy loss; force, virial, feature, and coordinate losses replay the
    reference formula so they remain trainable.
    """

    requires_neighbor_species = True

    def __init__(
        self,
        cutoff: float = 5.0,
        n_max: int = 4,
        l_max: int = 2,
        correlation: int = 3,
        species: Optional[List[str]] = None,
        radial_basis: str = "bessel",
        cutoff_fn: str = "polynomial",
        cutoff_power: float = 6.0,
        avg_num_neighbors: Optional[Union[float, str]] = 1.0,
        inference_backend: str = "reference",
        heads: Optional[list] = None,
    ) -> None:
        super().__init__(heads=heads)
        if cutoff <= 0.0:
            raise ValueError("ACE cutoff must be positive")
        if n_max < 1:
            raise ValueError("ACE n_max must be positive")
        if l_max < 0:
            raise ValueError("ACE l_max must be non-negative")
        if l_max > 4:
            raise ValueError("ACE currently supports l_max up to 4")
        if not 1 <= correlation <= 4:
            raise ValueError("ACE correlation must be between 1 and 4")
        if correlation >= 3 and l_max > 3:
            raise ValueError(
                "ACE correlation>=3 currently supports l_max up to 3; the "
                "dense coupling construction is impractical above that"
            )
        if correlation == 4 and l_max > 2:
            raise ValueError(
                "ACE correlation=4 currently supports l_max up to 2; the "
                "dense coupling construction is impractical above that"
            )
        if not species or len(set(species)) != len(species):
            raise ValueError("ACE species must contain unique element symbols")
        infer_avg_neighbors = avg_num_neighbors is None or avg_num_neighbors == "auto"
        avg_neighbors = 1.0 if infer_avg_neighbors else float(avg_num_neighbors)
        if avg_neighbors <= 0.0:
            raise ValueError("ACE avg_num_neighbors must be positive")

        self.cutoff = float(cutoff)
        self.n_max = int(n_max)
        self.l_max = int(l_max)
        self.correlation = int(correlation)
        self.body_order = self.correlation + 1
        self.species = sorted(species, key=atomic_numbers.__getitem__)
        self.num_elements = len(self.species)
        self.radial_basis_name = radial_basis.lower()
        self.cutoff_fn_name = cutoff_fn.lower()
        self.cutoff_power = float(cutoff_power)
        self._avg_num_neighbors_initialized = not infer_avg_neighbors
        if inference_backend not in {"reference", "auto", "native"}:
            raise ValueError(
                "inference_backend must be 'reference', 'auto', or 'native'"
            )
        self.inference_backend = inference_backend
        self.register_buffer(
            "avg_num_neighbors",
            torch.tensor(avg_neighbors),
        )
        self.model_outputs = [properties.energy]

        if self.radial_basis_name == "bessel":
            basis = StableBesselBasis(
                cutoff=self.cutoff,
                num_basis=self.n_max,
                sqrt_prefactor=True,
            )
        elif self.radial_basis_name == "sine":
            basis = SineBasis(cutoff=self.cutoff, num_basis=self.n_max)
        elif self.radial_basis_name == "gaussian":
            if self.n_max < 2:
                raise ValueError("GaussianBasis requires ACE n_max >= 2")
            basis = GaussianBasis(cutoff=self.cutoff, n_rbf=self.n_max)
        else:
            raise ValueError("ACE radial_basis must be bessel, sine, or gaussian")

        if self.cutoff_fn_name == "polynomial":
            cutoff_module = StablePolynomialCutoff(
                cutoff=self.cutoff,
                power=self.cutoff_power,
            )
        elif self.cutoff_fn_name == "cosine":
            cutoff_module = CosineCutoff(cutoff=self.cutoff)
        else:
            raise ValueError("ACE cutoff_fn must be polynomial or cosine")

        self.angular_irreps = o3.Irreps.spherical_harmonics(self.l_max)
        self.embeddings = nn.ModuleDict(
            {
                "onehot": OneHotAtomEncoding(
                    num_elements=self.num_elements,
                    species=self.species,
                    set_features=False,
                ),
                "radial": RadialBasisEdgeEncoding(
                    basis=basis,
                    cutoff_fn=cutoff_module,
                ),
                "angular": SphericalHarmonicEdgeAttrs(
                    edge_sh_irreps=self.angular_irreps,
                ),
            }
        )

        num_channels = self.num_elements * self.n_max
        contractions = _angular_contractions(
            self.l_max,
            self.correlation,
            torch.get_default_dtype(),
        )
        descriptor_dim = 0
        for order in range(1, 5):
            if order <= self.correlation:
                contraction = contractions[order - 1].reshape(
                    *([self.angular_irreps.dim] * order), -1
                )
                channels = torch.tensor(
                    list(combinations_with_replacement(range(num_channels), order)),
                    dtype=torch.long,
                )
                descriptor_dim += channels.shape[0] * contraction.shape[-1]
            else:
                contraction = torch.empty(
                    *([self.angular_irreps.dim] * order), 0
                )
                channels = torch.empty((0, order), dtype=torch.long)
            self.register_buffer(f"U_matrix_{order}", contraction.clone())
            self.register_buffer(f"channel_combinations_{order}", channels)

        self.num_density_channels = num_channels
        self.descriptor_dim = descriptor_dim
        self.linear_coefficients = nn.Parameter(
            torch.empty(self.num_elements, descriptor_dim)
        )
        self.atomic_bias = nn.Parameter(torch.zeros(self.num_elements))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.normal_(self.linear_coefficients, std=self.descriptor_dim**-0.5)

    @torch.jit.ignore
    def set_inference_backend(self, name: str) -> "ACE":
        if name not in {"reference", "auto", "native"}:
            raise ValueError("ACE backend must be reference, auto, or native")
        self.inference_backend = name
        return self

    def setup_from_datamodule(self, datamodule: Any) -> None:
        if self._avg_num_neighbors_initialized:
            return
        value = datamodule._get_avg_num_neighbors()
        if value is None or float(value) <= 0.0:
            raise ValueError("Could not infer a positive average number of neighbors")
        self.avg_num_neighbors.fill_(float(value))
        self._avg_num_neighbors_initialized = True

    def _invariants(self, density: torch.Tensor) -> torch.Tensor:
        blocks: List[torch.Tensor] = []
        selected_1 = density[:, self.channel_combinations_1]
        blocks.append(
            torch.einsum("bci,ip->bcp", selected_1[:, :, 0], self.U_matrix_1).flatten(1)
        )
        if self.correlation >= 2:
            selected_2 = density[:, self.channel_combinations_2]
            blocks.append(
                torch.einsum(
                    "bci,bcj,ijp->bcp",
                    selected_2[:, :, 0],
                    selected_2[:, :, 1],
                    self.U_matrix_2,
                ).flatten(1)
            )
        if self.correlation >= 3:
            selected_3 = density[:, self.channel_combinations_3]
            blocks.append(
                torch.einsum(
                    "bci,bcj,bcl,ijlp->bcp",
                    selected_3[:, :, 0],
                    selected_3[:, :, 1],
                    selected_3[:, :, 2],
                    self.U_matrix_3,
                ).flatten(1)
            )
        if self.correlation >= 4:
            selected_4 = density[:, self.channel_combinations_4]
            blocks.append(
                torch.einsum(
                    "bci,bcj,bcl,bcm,ijlmp->bcp",
                    selected_4[:, :, 0],
                    selected_4[:, :, 1],
                    selected_4[:, :, 2],
                    selected_4[:, :, 3],
                    self.U_matrix_4,
                ).flatten(1)
            )
        return torch.cat(blocks, dim=-1)

    def _reference_from_geometry(
        self,
        edge_idx: torch.Tensor,
        edge_diff: torch.Tensor,
        atom_types: torch.Tensor,
        num_atoms: int,
        linear_coefficients: torch.Tensor,
        atomic_bias: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Pure tensor ACE path shared by normal forward and replay backward."""
        edge_diff, distance = active_geometry(edge_diff, self.cutoff)
        edge_radial = self.embeddings["radial"].basis(distance)
        edge_radial = edge_radial * self.embeddings["radial"].cutoff_fn(distance)[:, None]
        edge_angular = self.embeddings["angular"].sh(edge_diff)
        neighbor_species = torch.nn.functional.one_hot(
            atom_types[edge_idx[:, 1]], num_classes=self.num_elements
        ).to(dtype=edge_diff.dtype)
        radial_by_species = (
            neighbor_species.unsqueeze(-1) * edge_radial.unsqueeze(1)
        ).flatten(1)
        density = neighbor_density(
            radial_by_species,
            edge_angular,
            edge_idx[:, 0],
            num_atoms,
        ) / self.avg_num_neighbors
        invariants = self._invariants(density)
        center_types = atom_types[:num_atoms]
        atomic_energy = (
            invariants * linear_coefficients[center_types]
        ).sum(dim=-1) + atomic_bias[center_types]
        return atomic_energy, invariants

    def forward(
        self,
        data: properties.Type,
        lammps_data: Optional[Any] = None,
        n_local: Optional[int] = None,
        n_ghost: Optional[int] = None,
    ) -> properties.Type:
        if torch.jit.is_scripting() or self.inference_backend == "reference":
            return self._forward_reference(data, lammps_data, n_local, n_ghost)
        return self._forward_native(data, lammps_data, n_local, n_ghost)

    @torch.jit.unused
    def _forward_native(
        self,
        data: properties.Type,
        lammps_data: Optional[Any] = None,
        n_local: Optional[int] = None,
        n_ghost: Optional[int] = None,
    ) -> properties.Type:
        del lammps_data, n_ghost
        from curator.model.ace_backend import evaluate_with_backend

        output = evaluate_with_backend(
            self.inference_backend, self, data, n_local=n_local
        )
        if output is not None:
            return output
        return self._forward_reference(data, n_local=n_local)

    def _forward_reference(
        self,
        data: properties.Type,
        lammps_data: Optional[Any] = None,
        n_local: Optional[int] = None,
        n_ghost: Optional[int] = None,
    ) -> properties.Type:
        del lammps_data, n_ghost
        if properties.precomputed_edge_energy_gradient in data:
            del data[properties.precomputed_edge_energy_gradient]
        if properties.precomputed_forces in data:
            del data[properties.precomputed_forces]
        self.embeddings["onehot"](data)

        atom_types = data[properties.atomic_types]
        atomic_energy, invariants = self._reference_from_geometry(
            data[properties.edge_idx],
            descriptor_edges(data),
            atom_types,
            atom_types.shape[0] if n_local is None else n_local,
            self.linear_coefficients,
            self.atomic_bias,
        )
        return descriptor_outputs(data, atomic_energy, invariants)

    def module_groups(self) -> "OrderedDict[str, List[nn.Module]]":
        return OrderedDict((("embeddings", [self.embeddings]),))

    def parameter_groups(self) -> List[ParameterGroup]:
        return [
            ParameterGroup(
                name="readout",
                params=[self.linear_coefficients, self.atomic_bias],
            )
        ]

    def export_init_kwargs(self) -> Dict[str, Any]:
        return {
            "cutoff": self.cutoff,
            "n_max": self.n_max,
            "l_max": self.l_max,
            "correlation": self.correlation,
            "species": list(self.species),
            "radial_basis": self.radial_basis_name,
            "cutoff_fn": self.cutoff_fn_name,
            "cutoff_power": self.cutoff_power,
            "avg_num_neighbors": float(self.avg_num_neighbors.item()),
            "inference_backend": self.inference_backend,
            "heads": list(self.heads),
        }
