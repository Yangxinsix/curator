from __future__ import annotations

from collections import OrderedDict
from itertools import combinations_with_replacement, product
from typing import Any, Dict, Iterable, List, Optional, Tuple, Union

import torch
from ase.data import atomic_numbers
from torch import nn

from curator.data import properties
from curator.layer import (
    BesselBasis,
    CosineCutoff,
    GaussianBasis,
    OneHotAtomEncoding,
    PolynomialCutoff,
    RadialBasisEdgeEncoding,
    SineBasis,
)
from curator.model.base import ParameterGroup, Representation
from curator.model.descriptor import neighbor_density


_FAMILIES = (
    "moment_0",
    "trace_2",
    "moment_0_0",
    "moment_0_trace_2",
    "trace_2_2",
    "dot_1_1",
    "frob_2_2",
    "moment_0_0_0",
    "moment_0_0_trace_2",
    "moment_0_trace_2_2",
    "trace_2_2_2",
    "moment_0_dot_1_1",
    "trace_2_dot_1_1",
    "moment_0_frob_2_2",
    "trace_2_frob_2_2",
    "vector_tensor_vector",
    "trace_2_2_2_connected",
)


def _enumerate_basis(
    num_channels: int,
    n_max: int,
    max_rank: int,
    max_correlation: int,
    max_level: int,
) -> Tuple[Dict[str, torch.Tensor], torch.Tensor]:
    """Enumerate all rank<=2 contraction graphs with at most three vertices."""
    channels = range(num_channels)
    pairs = list(combinations_with_replacement(channels, 2))
    triples = list(combinations_with_replacement(channels, 3))
    candidates: Dict[str, Tuple[Tuple[int, ...], Iterable[Tuple[int, ...]]]] = {
        "moment_0": ((0,), ((a,) for a in channels)),
        "trace_2": ((2,), ((a,) for a in channels)),
        "moment_0_0": ((0, 0), iter(pairs)),
        "moment_0_trace_2": ((0, 2), product(channels, channels)),
        "trace_2_2": ((2, 2), iter(pairs)),
        "dot_1_1": ((1, 1), iter(pairs)),
        "frob_2_2": ((2, 2), iter(pairs)),
        "moment_0_0_0": ((0, 0, 0), iter(triples)),
        "moment_0_0_trace_2": (
            (0, 0, 2),
            ((a, b, c) for a, b in pairs for c in channels),
        ),
        "moment_0_trace_2_2": (
            (0, 2, 2),
            ((a, b, c) for a in channels for b, c in pairs),
        ),
        "trace_2_2_2": ((2, 2, 2), iter(triples)),
        "moment_0_dot_1_1": (
            (0, 1, 1),
            ((a, b, c) for a in channels for b, c in pairs),
        ),
        "trace_2_dot_1_1": (
            (2, 1, 1),
            ((a, b, c) for a in channels for b, c in pairs),
        ),
        "moment_0_frob_2_2": (
            (0, 2, 2),
            ((a, b, c) for a in channels for b, c in pairs),
        ),
        "trace_2_frob_2_2": (
            (2, 2, 2),
            ((a, b, c) for a in channels for b, c in pairs),
        ),
        "vector_tensor_vector": (
            (1, 2, 1),
            ((a, c, b) for a, b in pairs for c in channels),
        ),
        "trace_2_2_2_connected": ((2, 2, 2), iter(triples)),
    }
    indices: Dict[str, torch.Tensor] = {}
    levels: List[int] = []
    for name in _FAMILIES:
        ranks, tuples = candidates[name]
        selected: List[Tuple[int, ...]] = []
        if len(ranks) <= max_correlation and max(ranks) <= max_rank:
            for item in tuples:
                level = sum(
                    2 + 4 * (channel % n_max) + rank
                    for channel, rank in zip(item, ranks)
                )
                if level <= max_level:
                    selected.append(item)
                    levels.append(level)
        indices[name] = torch.tensor(selected, dtype=torch.long).reshape(-1, len(ranks))
    return indices, torch.tensor(levels, dtype=torch.long)


class _Bessel(BesselBasis):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Direct differentiation of sin(w*r)/r loses curvature near zero.
        angle = x.unsqueeze(-1) * self.bessel_weights
        small = angle < 0.05
        x2 = angle.square()
        series = 1.0 + x2 * (-1.0 / 6.0 + x2 * (1.0 / 120.0 - x2 / 5040.0))
        safe = torch.where(small, 1.0, angle)
        return (self.prefactor * self.bessel_weights) * torch.where(
            small, series, torch.sin(safe) / safe
        )


class _Polynomial(PolynomialCutoff):
    def forward(self, distance: torch.Tensor) -> torch.Tensor:
        x = torch.clamp(distance / self.cutoff, max=1.0)
        y = 1.0 - x
        # Factor out the triple root at the cutoff for the default power.
        if self.p == 6.0:
            return y**3 * (1.0 + x * (3.0 + x * (6.0 + x * (10.0 + x * (15.0 + x * 21.0)))))
        c = self.p * (self.p + 1.0) * 0.5
        return 1.0 - x**self.p * (1.0 + y * (self.p + c * y))


class MTP(Representation):
    """Strictly local linear Moment Tensor Potential.

    The Cartesian moments are

    ``M[mu, nu] = sum_j R_mu(r_ij, z_j) r_ij ** tensor_power(nu)``.

    This finite implementation includes every scalar contraction graph made
    from one to three moments of rank zero, one, or two. A basis function is
    retained when the sum of the conventional moment levels
    ``2 + 4 * mu + nu`` does not exceed ``max_level``. The atomic readout is
    linear and depends on the center species.
    """

    # ML-IAP descriptors read ghost species without exchanging hidden features.
    requires_neighbor_species = True

    def __init__(
        self,
        cutoff: float = 5.0,
        n_max: int = 3,
        max_rank: int = 2,
        max_correlation: int = 3,
        max_level: int = 12,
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
            raise ValueError("MTP cutoff must be positive")
        if n_max < 1:
            raise ValueError("MTP n_max must be positive")
        if not 0 <= max_rank <= 2:
            raise ValueError("MTP max_rank must be between 0 and 2")
        if not 1 <= max_correlation <= 3:
            raise ValueError("MTP max_correlation must be between 1 and 3")
        if max_level < 2:
            raise ValueError("MTP max_level must be at least 2")
        if not species or len(set(species)) != len(species):
            raise ValueError("MTP species must contain unique element symbols")
        infer_avg_neighbors = avg_num_neighbors is None or avg_num_neighbors == "auto"
        avg_neighbors = 1.0 if infer_avg_neighbors else float(avg_num_neighbors)
        if avg_neighbors <= 0.0:
            raise ValueError("MTP avg_num_neighbors must be positive")
        if inference_backend not in {"reference", "auto", "native"}:
            raise ValueError(
                "inference_backend must be 'reference', 'auto', or 'native'"
            )

        self.cutoff = float(cutoff)
        self.n_max = int(n_max)
        self.max_rank = int(max_rank)
        self.max_correlation = int(max_correlation)
        self.max_level = int(max_level)
        self.species = sorted(species, key=atomic_numbers.__getitem__)
        self.num_elements = len(self.species)
        self.num_moment_channels = self.num_elements * self.n_max
        self.radial_basis_name = radial_basis.lower()
        self.cutoff_fn_name = cutoff_fn.lower()
        self.cutoff_power = float(cutoff_power)
        self.inference_backend = inference_backend
        # NeuralNetworkPotential binds this to the requested derivative
        # outputs. Standalone representations preserve the full evaluator.
        self.compute_edge_derivatives = True
        self._avg_num_neighbors_initialized = not infer_avg_neighbors
        self.register_buffer("avg_num_neighbors", torch.tensor(avg_neighbors))
        self.model_outputs = [properties.energy]

        if self.radial_basis_name == "bessel":
            basis = _Bessel(
                cutoff=self.cutoff,
                num_basis=self.n_max,
                sqrt_prefactor=True,
            )
        elif self.radial_basis_name == "sine":
            basis = SineBasis(cutoff=self.cutoff, num_basis=self.n_max)
        elif self.radial_basis_name == "gaussian":
            if self.n_max < 2:
                raise ValueError("GaussianBasis requires MTP n_max >= 2")
            basis = GaussianBasis(cutoff=self.cutoff, n_rbf=self.n_max)
        else:
            raise ValueError("MTP radial_basis must be bessel, sine, or gaussian")

        if self.cutoff_fn_name == "polynomial":
            cutoff_module = _Polynomial(
                cutoff=self.cutoff,
                power=self.cutoff_power,
            )
        elif self.cutoff_fn_name == "cosine":
            cutoff_module = CosineCutoff(cutoff=self.cutoff)
        else:
            raise ValueError("MTP cutoff_fn must be polynomial or cosine")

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
        indices, levels = _enumerate_basis(
            self.num_moment_channels,
            self.n_max,
            self.max_rank,
            self.max_correlation,
            self.max_level,
        )
        for name in _FAMILIES:
            self.register_buffer(f"basis_{name}", indices[name])
        self.register_buffer("basis_levels", levels)
        self.descriptor_dim = int(levels.shape[0])
        self.linear_coefficients = nn.Parameter(
            torch.empty(self.num_elements, self.descriptor_dim)
        )
        self.atomic_bias = nn.Parameter(torch.zeros(self.num_elements))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.normal_(self.linear_coefficients, std=self.descriptor_dim**-0.5)

    @torch.jit.ignore
    def set_inference_backend(self, name: str) -> "MTP":
        if name not in {"reference", "auto", "native"}:
            raise ValueError("MTP backend must be reference, auto, or native")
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

    def _invariants(
        self,
        moment_0: torch.Tensor,
        moment_1: torch.Tensor,
        moment_2: torch.Tensor,
    ) -> torch.Tensor:
        trace_2 = torch.diagonal(moment_2, dim1=-2, dim2=-1).sum(dim=-1)
        blocks: List[torch.Tensor] = []

        index = self.basis_moment_0
        if index.numel() > 0:
            blocks.append(moment_0[:, index[:, 0]])
        index = self.basis_trace_2
        if index.numel() > 0:
            blocks.append(trace_2[:, index[:, 0]])
        index = self.basis_moment_0_0
        if index.numel() > 0:
            blocks.append(moment_0[:, index[:, 0]] * moment_0[:, index[:, 1]])
        index = self.basis_moment_0_trace_2
        if index.numel() > 0:
            blocks.append(moment_0[:, index[:, 0]] * trace_2[:, index[:, 1]])
        index = self.basis_trace_2_2
        if index.numel() > 0:
            blocks.append(trace_2[:, index[:, 0]] * trace_2[:, index[:, 1]])
        index = self.basis_dot_1_1
        if index.numel() > 0:
            blocks.append(
                (moment_1[:, index[:, 0]] * moment_1[:, index[:, 1]]).sum(dim=-1)
            )
        index = self.basis_frob_2_2
        if index.numel() > 0:
            blocks.append(
                (moment_2[:, index[:, 0]] * moment_2[:, index[:, 1]]).sum(
                    dim=(-1, -2)
                )
            )
        index = self.basis_moment_0_0_0
        if index.numel() > 0:
            blocks.append(
                moment_0[:, index[:, 0]]
                * moment_0[:, index[:, 1]]
                * moment_0[:, index[:, 2]]
            )
        index = self.basis_moment_0_0_trace_2
        if index.numel() > 0:
            blocks.append(
                moment_0[:, index[:, 0]]
                * moment_0[:, index[:, 1]]
                * trace_2[:, index[:, 2]]
            )
        index = self.basis_moment_0_trace_2_2
        if index.numel() > 0:
            blocks.append(
                moment_0[:, index[:, 0]]
                * trace_2[:, index[:, 1]]
                * trace_2[:, index[:, 2]]
            )
        index = self.basis_trace_2_2_2
        if index.numel() > 0:
            blocks.append(
                trace_2[:, index[:, 0]]
                * trace_2[:, index[:, 1]]
                * trace_2[:, index[:, 2]]
            )
        index = self.basis_moment_0_dot_1_1
        if index.numel() > 0:
            blocks.append(
                moment_0[:, index[:, 0]]
                * (moment_1[:, index[:, 1]] * moment_1[:, index[:, 2]]).sum(dim=-1)
            )
        index = self.basis_trace_2_dot_1_1
        if index.numel() > 0:
            blocks.append(
                trace_2[:, index[:, 0]]
                * (moment_1[:, index[:, 1]] * moment_1[:, index[:, 2]]).sum(dim=-1)
            )
        index = self.basis_moment_0_frob_2_2
        if index.numel() > 0:
            blocks.append(
                moment_0[:, index[:, 0]]
                * (moment_2[:, index[:, 1]] * moment_2[:, index[:, 2]]).sum(
                    dim=(-1, -2)
                )
            )
        index = self.basis_trace_2_frob_2_2
        if index.numel() > 0:
            blocks.append(
                trace_2[:, index[:, 0]]
                * (moment_2[:, index[:, 1]] * moment_2[:, index[:, 2]]).sum(
                    dim=(-1, -2)
                )
            )
        index = self.basis_vector_tensor_vector
        if index.numel() > 0:
            blocks.append(
                torch.einsum(
                    "bki,bkij,bkj->bk",
                    moment_1[:, index[:, 0]],
                    moment_2[:, index[:, 1]],
                    moment_1[:, index[:, 2]],
                )
            )
        index = self.basis_trace_2_2_2_connected
        if index.numel() > 0:
            blocks.append(
                torch.einsum(
                    "bkij,bkjl,bkli->bk",
                    moment_2[:, index[:, 0]],
                    moment_2[:, index[:, 1]],
                    moment_2[:, index[:, 2]],
                )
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
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        # A degenerate edge contributes nothing. Mask before sqrt and the
        # Bessel division so even second derivatives remain finite.
        squared = edge_diff.square().sum(dim=-1)
        distance = torch.sqrt(torch.where(squared > 0, squared, self.cutoff ** 2))
        edge_radial = self.embeddings["radial"].basis(distance)
        edge_radial = edge_radial * self.embeddings["radial"].cutoff_fn(distance)[:, None]
        neighbor_species = torch.nn.functional.one_hot(
            atom_types[edge_idx[:, 1]], num_classes=self.num_elements
        ).to(dtype=edge_diff.dtype)
        edge_channels = (neighbor_species.unsqueeze(-1) * edge_radial.unsqueeze(1)).flatten(1)
        center = edge_idx[:, 0]
        moment_0 = neighbor_density(
            edge_channels,
            edge_diff.new_ones((edge_diff.shape[0], 1)),
            center,
            num_atoms,
        ).squeeze(-1) / self.avg_num_neighbors
        moment_1 = neighbor_density(
            edge_channels, edge_diff, center, num_atoms
        ) / self.avg_num_neighbors
        moment_2 = neighbor_density(
            edge_channels,
            (edge_diff.unsqueeze(-1) * edge_diff.unsqueeze(-2)).flatten(1),
            center,
            num_atoms,
        ).reshape(num_atoms, self.num_moment_channels, 3, 3) / self.avg_num_neighbors
        invariants = self._invariants(moment_0, moment_1, moment_2)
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
        from curator.model.mtp_backend import evaluate_with_backend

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
            data[properties.edge_diff],
            atom_types,
            atom_types.shape[0] if n_local is None else n_local,
            self.linear_coefficients,
            self.atomic_bias,
        )
        image_idx = data.get(properties.image_idx)
        if image_idx is None:
            if data[properties.n_atoms].numel() != 1:
                raise ValueError("image_idx is required for batched MTP")
            image_idx = torch.zeros_like(atom_types)
        if n_local is not None:
            image_idx = image_idx[:n_local]
        data[properties.image_idx] = image_idx

        energy = torch.zeros(
            data[properties.n_atoms].reshape(-1).shape[0],
            dtype=atomic_energy.dtype,
            device=atomic_energy.device,
        )
        data[properties.atomic_energy] = atomic_energy
        data[properties.energy] = energy.index_add_(0, image_idx, atomic_energy)
        data[properties.node_feat] = invariants
        data[properties.node_embedding] = invariants
        return data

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
            "max_rank": self.max_rank,
            "max_correlation": self.max_correlation,
            "max_level": self.max_level,
            "species": list(self.species),
            "radial_basis": self.radial_basis_name,
            "cutoff_fn": self.cutoff_fn_name,
            "cutoff_power": self.cutoff_power,
            "avg_num_neighbors": float(self.avg_num_neighbors.item()),
            "inference_backend": self.inference_backend,
            "heads": list(self.heads),
        }
