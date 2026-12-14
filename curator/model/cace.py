from __future__ import annotations

from collections import OrderedDict
from itertools import product
from math import factorial
from typing import Any

import torch
from ase.data import atomic_numbers
from torch import nn

from curator.data import properties
from curator.layer import (
    CosineCutoff,
    Dense,
    GaussianBasis,
    OneHotAtomEncoding,
    RadialBasisEdgeEncoding,
    SineBasis,
)
from curator.model.base import ParameterGroup, Representation
from curator.model.descriptor import neighbor_density
from curator.model.descriptor.outputs import descriptor_edges, descriptor_outputs
from curator.model.descriptor.radial import StableBesselBasis, StablePolynomialCutoff, active_geometry


def _cartesian_exponents(l_max: int) -> list[tuple[int, int, int]]:
    """Enumerate x/y/z powers in blocks of fixed total degree."""
    return [
        (lx, ly, degree - lx - ly)
        for degree in range(l_max + 1)
        for lx in range(degree, -1, -1)
        for ly in range(degree - lx, -1, -1)
    ]


def _cartesian_monomials(
    vectors: torch.Tensor, exponents: torch.Tensor
) -> torch.Tensor:
    """Evaluate Cartesian monomials on unit edge vectors."""
    # Avoid differentiating 0**0 when an edge lies on a coordinate axis.
    # The branch for exponent zero is identically one through all derivatives.
    base = torch.where(exponents == 0, 1.0, vectors.unsqueeze(1))
    return base.pow(exponents.clamp_min(1)).prod(dim=-1)


def _multinomial(exponent: tuple[int, int, int]) -> float:
    degree = sum(exponent)
    return float(
        factorial(degree)
        // (factorial(exponent[0]) * factorial(exponent[1]) * factorial(exponent[2]))
    )


def _contraction_terms(
    exponents: list[tuple[int, int, int]],
    order: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
    """Build the sparse Cartesian contractions from CACE Eqs. (7)--(10)."""
    l_max = max(map(sum, exponents))
    by_degree = [
        [value for value in exponents if sum(value) == degree]
        for degree in range(l_max + 1)
    ]
    index = {value: i for i, value in enumerate(exponents)}
    angular_orders: list[tuple[int, ...]] = []
    if order == 2:
        angular_orders = [(degree,) for degree in range(1, l_max + 1)]
    elif order == 3:
        angular_orders = [
            (left, right)
            for left in range(1, l_max + 1)
            for right in range(left, l_max + 1)
            if left + right <= l_max
        ]
    elif order == 4:
        angular_orders = [
            values
            for values in product(range(1, l_max + 1), repeat=3)
            if sum(values) <= l_max
        ]

    term_indices: list[list[int]] = []
    term_weights: list[float] = []
    term_outputs: list[int] = []
    for output, degrees in enumerate(angular_orders):
        for values in product(*(by_degree[degree] for degree in degrees)):
            if order == 2:
                monomials = (values[0], values[0])
            elif order == 3:
                middle = tuple(values[0][axis] + values[1][axis] for axis in range(3))
                monomials = (values[0], middle, values[1])
            else:
                left = tuple(values[0][axis] + values[1][axis] for axis in range(3))
                right = tuple(values[1][axis] + values[2][axis] for axis in range(3))
                monomials = (values[0], left, right, values[2])
            term_indices.append([index[value] for value in monomials])
            weight = 1.0
            for value in values:
                weight *= _multinomial(value)
            term_weights.append(weight)
            term_outputs.append(output)

    return (
        torch.tensor(term_indices, dtype=torch.long).reshape(-1, order),
        torch.tensor(term_weights),
        torch.tensor(term_outputs, dtype=torch.long),
        len(angular_orders),
    )


class CACE(Representation):
    """Strictly local Cartesian atomic cluster expansion with no message passing.

    This is an independent implementation of the published CACE T=0 equations
    (Cheng, npj Computational Materials 10, 157, 2024).  It uses the Cartesian
    density trick, compact invariant combinations through correlation four,
    learned element embeddings, learned radial-channel mixing, and Curator's
    existing atomwise readout.  It does not contain the T>=1 CACE message-passing
    operations.
    """

    requires_neighbor_species = True

    def __init__(
        self,
        cutoff: float = 5.0,
        num_raw_radial: int = 8,
        num_radial: int = 4,
        l_max: int = 3,
        correlation: int = 3,
        embedding_dim: int = 4,
        species: list[str] | None = None,
        radial_basis: str = "bessel",
        trainable_radial: bool = False,
        cutoff_fn: str = "polynomial",
        cutoff_power: float = 6.0,
        avg_num_neighbors: float | str | None = 1.0,
        readout_hidden_features: list[int] | None = None,
        readout_activation: str = "silu",
        inference_backend: str = "reference",
        heads: list | None = None,
    ) -> None:
        super().__init__(heads=heads)
        if cutoff <= 0.0:
            raise ValueError("CACE cutoff must be positive")
        if min(num_raw_radial, num_radial, embedding_dim) < 1:
            raise ValueError("CACE radial and embedding dimensions must be positive")
        if l_max < 0:
            raise ValueError("CACE l_max must be non-negative")
        if not 1 <= correlation <= 4:
            raise ValueError("CACE correlation must be between 1 and 4")
        if correlation > 1 and l_max < 1:
            raise ValueError("CACE correlation>1 requires l_max>=1")
        if not species or len(set(species)) != len(species):
            raise ValueError("CACE species must contain unique element symbols")
        infer_avg_neighbors = avg_num_neighbors is None or avg_num_neighbors == "auto"
        avg_neighbors = 1.0 if infer_avg_neighbors else float(avg_num_neighbors)
        if avg_neighbors <= 0.0:
            raise ValueError("CACE avg_num_neighbors must be positive")

        self.cutoff = float(cutoff)
        self.num_raw_radial = int(num_raw_radial)
        self.num_radial = int(num_radial)
        self.l_max = int(l_max)
        self.correlation = int(correlation)
        self.body_order = self.correlation + 1
        self.embedding_dim = int(embedding_dim)
        self.species = sorted(species, key=atomic_numbers.__getitem__)
        self.num_elements = len(self.species)
        self.radial_basis_name = radial_basis.lower()
        self.trainable_radial = bool(trainable_radial)
        self.cutoff_fn_name = cutoff_fn.lower()
        self.cutoff_power = float(cutoff_power)
        self.readout_hidden_features = list(
            [64, 64] if readout_hidden_features is None else readout_hidden_features
        )
        self.readout_activation = readout_activation
        if inference_backend not in {"reference", "auto", "native"}:
            raise ValueError(
                "inference_backend must be 'reference', 'auto', or 'native'"
            )
        self.inference_backend = inference_backend
        self._avg_num_neighbors_initialized = not infer_avg_neighbors
        self.register_buffer("avg_num_neighbors", torch.tensor(avg_neighbors))

        if self.radial_basis_name == "bessel":
            basis = StableBesselBasis(
                cutoff=self.cutoff,
                num_basis=self.num_raw_radial,
                trainable=self.trainable_radial,
                sqrt_prefactor=True,
            )
        elif self.radial_basis_name == "sine":
            if self.trainable_radial:
                raise ValueError(
                    "CACE trainable_radial is only supported for BesselBasis"
                )
            basis = SineBasis(cutoff=self.cutoff, num_basis=self.num_raw_radial)
        elif self.radial_basis_name == "gaussian":
            if self.num_raw_radial < 2:
                raise ValueError("GaussianBasis requires num_raw_radial>=2")
            basis = GaussianBasis(
                cutoff=self.cutoff,
                n_rbf=self.num_raw_radial,
                trainable=self.trainable_radial,
            )
        else:
            raise ValueError("CACE radial_basis must be bessel, sine, or gaussian")

        if self.cutoff_fn_name == "polynomial":
            cutoff_module = StablePolynomialCutoff(self.cutoff, power=self.cutoff_power)
        elif self.cutoff_fn_name == "cosine":
            cutoff_module = CosineCutoff(self.cutoff)
        else:
            raise ValueError("CACE cutoff_fn must be polynomial or cosine")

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
            }
        )
        self.element_embedding = nn.Embedding(self.num_elements, self.embedding_dim)
        self.num_edge_channels = self.embedding_dim**2
        self.radial_mixing = nn.Parameter(
            torch.empty(
                self.num_edge_channels,
                self.l_max + 1,
                self.num_raw_radial,
                self.num_radial,
            )
        )

        exponents = _cartesian_exponents(self.l_max)
        self.register_buffer(
            "cartesian_exponents", torch.tensor(exponents, dtype=torch.long)
        )
        self.register_buffer(
            "angular_degrees",
            torch.tensor([sum(value) for value in exponents], dtype=torch.long),
        )
        for order in range(2, 5):
            if order <= self.correlation:
                indices, weights, outputs, count = _contraction_terms(exponents, order)
            else:
                indices = torch.empty((0, order), dtype=torch.long)
                weights = torch.empty(0)
                outputs = torch.empty(0, dtype=torch.long)
                count = 0
            self.register_buffer(f"term_indices_{order}", indices)
            self.register_buffer(f"term_weights_{order}", weights)
            self.register_buffer(f"term_outputs_{order}", outputs)
            setattr(self, f"num_invariants_{order}", count)

        self.num_angular_features = 1 + sum(
            int(getattr(self, f"num_invariants_{order}")) for order in range(2, 5)
        )
        self.descriptor_dim = (
            self.num_edge_channels * self.num_radial * self.num_angular_features
        )
        if self.readout_activation == "silu":
            activation = nn.SiLU
        elif self.readout_activation == "tanh":
            activation = nn.Tanh
        elif self.readout_activation == "identity":
            activation = nn.Identity
        else:
            raise ValueError("CACE readout_activation must be silu, tanh, or identity")
        dimensions = [self.descriptor_dim] + self.readout_hidden_features + [1]
        self.readout = nn.Sequential(
            *[
                Dense(
                    dimensions[layer],
                    dimensions[layer + 1],
                    activation=activation() if layer < len(dimensions) - 2 else None,
                )
                for layer in range(len(dimensions) - 1)
            ]
        )
        self.atomic_bias = nn.Parameter(torch.zeros(self.num_elements))
        self.model_outputs = [properties.energy]
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.normal_(self.element_embedding.weight, std=self.embedding_dim**-0.5)
        nn.init.normal_(self.radial_mixing, std=self.num_raw_radial**-0.5)
        nn.init.zeros_(self.atomic_bias)

    def setup_from_datamodule(self, datamodule: Any) -> None:
        if self._avg_num_neighbors_initialized:
            return
        value = datamodule._get_avg_num_neighbors()
        if value is None or float(value) <= 0.0:
            raise ValueError("Could not infer a positive average number of neighbors")
        self.avg_num_neighbors.fill_(float(value))
        self._avg_num_neighbors_initialized = True

    @torch.jit.ignore
    def set_inference_backend(self, name: str) -> CACE:
        if name not in {"reference", "auto", "native"}:
            raise ValueError("CACE backend must be reference, auto, or native")
        self.inference_backend = name
        return self

    @staticmethod
    def _contract(
        density: torch.Tensor,
        indices: torch.Tensor,
        weights: torch.Tensor,
        outputs: torch.Tensor,
        num_outputs: int,
    ) -> torch.Tensor:
        terms = density[:, :, :, indices].prod(dim=-1) * weights
        return torch.zeros(
            (
                density.shape[0],
                density.shape[1],
                density.shape[2],
                num_outputs,
            ),
            dtype=density.dtype,
            device=density.device,
        ).index_add_(3, outputs, terms)

    def _invariants(self, density: torch.Tensor) -> torch.Tensor:
        blocks: list[torch.Tensor] = [density[..., :1]]
        if self.correlation >= 2:
            blocks.append(
                self._contract(
                    density,
                    self.term_indices_2,
                    self.term_weights_2,
                    self.term_outputs_2,
                    self.num_invariants_2,
                )
            )
        if self.correlation >= 3:
            blocks.append(
                self._contract(
                    density,
                    self.term_indices_3,
                    self.term_weights_3,
                    self.term_outputs_3,
                    self.num_invariants_3,
                )
            )
        if self.correlation >= 4:
            blocks.append(
                self._contract(
                    density,
                    self.term_indices_4,
                    self.term_weights_4,
                    self.term_outputs_4,
                    self.num_invariants_4,
                )
            )
        return torch.cat(blocks, dim=-1)

    def _descriptor_from_parameters(
        self,
        edge_idx: torch.Tensor,
        edge_diff: torch.Tensor,
        atom_types: torch.Tensor,
        element_embedding: torch.Tensor,
        radial_mixing: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        edge_diff, distance = active_geometry(edge_diff, self.cutoff)
        unit = edge_diff / distance.unsqueeze(-1)
        angular = _cartesian_monomials(unit, self.cartesian_exponents)
        radial = self.embeddings["radial"].basis(distance)
        radial = radial * self.embeddings["radial"].cutoff_fn(distance).unsqueeze(-1)

        elements = torch.nn.functional.embedding(atom_types, element_embedding)
        edge_type = (
            elements[edge_idx[:, 0]].unsqueeze(2)
            * elements[edge_idx[:, 1]].unsqueeze(1)
        ).flatten(1)
        edge_radial = (edge_type.unsqueeze(-1) * radial.unsqueeze(1)).flatten(1)
        raw_density = neighbor_density(
            edge_radial,
            angular,
            edge_idx[:, 0],
            atom_types.shape[0],
        ).reshape(
            atom_types.shape[0],
            self.num_edge_channels,
            self.num_raw_radial,
            self.cartesian_exponents.shape[0],
        )
        mixing = radial_mixing[:, self.angular_degrees]
        density = torch.einsum("acrm,cmrn->acnm", raw_density, mixing)
        density = density / self.avg_num_neighbors
        return self._invariants(density).flatten(1), density

    def _descriptor_from_geometry(
        self,
        edge_idx: torch.Tensor,
        edge_diff: torch.Tensor,
        atom_types: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return self._descriptor_from_parameters(
            edge_idx,
            edge_diff,
            atom_types,
            self.element_embedding.weight,
            self.radial_mixing,
        )

    def _reference_from_geometry(
        self,
        edge_idx: torch.Tensor,
        edge_diff: torch.Tensor,
        atom_types: torch.Tensor,
        num_local: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        descriptor, _ = self._descriptor_from_geometry(edge_idx, edge_diff, atom_types)
        descriptor = descriptor[:num_local]
        atomic = self.readout(descriptor).squeeze(-1) + self.atomic_bias[atom_types[:num_local]]
        return atomic, descriptor

    def forward(
        self,
        data: properties.Type,
        lammps_data: Any | None = None,
        n_local: int | None = None,
        n_ghost: int | None = None,
    ) -> properties.Type:
        if torch.jit.is_scripting() or self.inference_backend == "reference":
            return self._forward_reference(data, lammps_data, n_local, n_ghost)
        return self._forward_native(data, lammps_data, n_local, n_ghost)

    @torch.jit.unused
    def _forward_native(
        self,
        data: properties.Type,
        lammps_data: Any | None = None,
        n_local: int | None = None,
        n_ghost: int | None = None,
    ) -> properties.Type:
        del lammps_data, n_ghost
        from curator.model.cace_backend import evaluate_with_backend

        output = evaluate_with_backend(
            self.inference_backend, self, data, n_local=n_local
        )
        if output is not None:
            return output
        return self._forward_reference(data, n_local=n_local)

    def _forward_reference(
        self,
        data: properties.Type,
        lammps_data: Any | None = None,
        n_local: int | None = None,
        n_ghost: int | None = None,
    ) -> properties.Type:
        del lammps_data, n_ghost
        if properties.precomputed_edge_energy_gradient in data:
            del data[properties.precomputed_edge_energy_gradient]
        if properties.precomputed_forces in data:
            del data[properties.precomputed_forces]
        self.embeddings["onehot"](data)
        atom_types = data[properties.atomic_types]
        count = atom_types.shape[0] if n_local is None else n_local
        atomic, descriptor = self._reference_from_geometry(
            data[properties.edge_idx], descriptor_edges(data), atom_types, count
        )
        return descriptor_outputs(data, atomic, descriptor, self.element_embedding(atom_types[:count]))

    def module_groups(self) -> OrderedDict[str, list[nn.Module]]:
        return OrderedDict(
            (
                ("embeddings", [self.embeddings, self.element_embedding]),
                ("readout", [self.readout]),
            )
        )

    def parameter_groups(self) -> list[ParameterGroup]:
        return [
            ParameterGroup("embedding", list(self.element_embedding.parameters())),
            ParameterGroup(
                "radial",
                [self.radial_mixing] + list(self.embeddings["radial"].parameters()),
            ),
            ParameterGroup(
                "readout", list(self.readout.parameters()) + [self.atomic_bias]
            ),
        ]

    def export_init_kwargs(self) -> dict[str, Any]:
        return {
            "cutoff": self.cutoff,
            "num_raw_radial": self.num_raw_radial,
            "num_radial": self.num_radial,
            "l_max": self.l_max,
            "correlation": self.correlation,
            "embedding_dim": self.embedding_dim,
            "species": list(self.species),
            "radial_basis": self.radial_basis_name,
            "trainable_radial": self.trainable_radial,
            "cutoff_fn": self.cutoff_fn_name,
            "cutoff_power": self.cutoff_power,
            "avg_num_neighbors": float(self.avg_num_neighbors.item()),
            "readout_hidden_features": list(self.readout_hidden_features),
            "readout_activation": self.readout_activation,
            "inference_backend": self.inference_backend,
            "heads": list(self.heads),
        }
