from collections import OrderedDict
import warnings
from typing import Any, Dict, List, Optional, Tuple, Union

import torch
from ase.data import atomic_numbers
from e3nn import o3
from torch import nn
from torch.nn import functional as F

from curator.data import properties
from curator.model.base import ParameterGroup, Representation
from curator.model.descriptor import neighbor_density


class NEP(Representation):
    """Neuroevolution potential with an efficient density-based descriptor.

    The descriptor follows NEP4: learned type-pair Chebyshev radial functions,
    power spectra of neighbor-density spherical harmonics, and the optional
    four-body ``q_222`` invariant. Atomic energies are predicted by a single
    hidden-layer tanh network.

    ``typewise_network=False`` shares the expensive input projection between
    elements while retaining type-dependent hidden biases and output weights.
    This factorized form is the recommended PyTorch path. Set it to ``True``
    for the fully type-specific network used by GPUMD NEP.

    This build includes the differentiable Torch reference. "auto" uses
    that implementation with a warning. Explicit "native" requests fail
    before evaluating a graph.
    """

    # ML-IAP descriptors read ghost species without exchanging hidden features.
    requires_neighbor_species = True

    def __init__(
        self,
        cutoff: float = 5.0,
        angular_cutoff: Optional[float] = None,
        n_max_radial: int = 6,
        n_max_angular: int = 6,
        basis_size_radial: int = 6,
        basis_size_angular: int = 6,
        l_max: int = 4,
        num_neurons: int = 30,
        species: Optional[List[str]] = None,
        num_elements: Optional[int] = None,
        include_q_222: bool = True,
        include_q_1111: bool = False,
        avg_num_neighbors: Optional[Union[float, str]] = None,
        typewise_network: bool = False,
        inference_backend: str = "reference",
        heads: Optional[list] = None,
    ) -> None:
        super().__init__(heads=heads)
        if min(n_max_radial, n_max_angular, basis_size_radial, basis_size_angular) < 0:
            raise ValueError("NEP basis and descriptor orders must be non-negative")
        if cutoff <= 0.0 or (angular_cutoff is not None and angular_cutoff <= 0.0):
            raise ValueError("NEP cutoffs must be positive")
        if l_max < 1:
            raise ValueError("l_max must be at least 1")
        if include_q_222 and l_max < 2:
            raise ValueError("q_222 requires l_max >= 2")
        if num_neurons < 1:
            raise ValueError("num_neurons must be positive")

        self.cutoff = float(cutoff)
        self.angular_cutoff = float(angular_cutoff or cutoff)
        self.n_max_radial = int(n_max_radial)
        self.n_max_angular = int(n_max_angular)
        self.basis_size_radial = int(basis_size_radial)
        self.basis_size_angular = int(basis_size_angular)
        self.l_max = int(l_max)
        self.num_neurons = int(num_neurons)
        self.include_q_222 = bool(include_q_222)
        self.include_q_1111 = bool(include_q_1111)
        infer_avg_neighbors = avg_num_neighbors is None or avg_num_neighbors == "auto"
        avg_neighbors = 20.0 if infer_avg_neighbors else float(avg_num_neighbors)
        if avg_neighbors <= 0.0:
            raise ValueError("avg_num_neighbors must be positive")
        self.register_buffer("avg_num_neighbors", torch.tensor(avg_neighbors))
        self._avg_num_neighbors_initialized = not infer_avg_neighbors
        self.typewise_network = bool(typewise_network)
        if inference_backend not in {"reference", "auto", "native"}:
            raise ValueError(
                "inference_backend must be 'reference', 'auto', or 'native'"
            )
        self.inference_backend = inference_backend
        self.model_outputs = [properties.energy]

        if species is not None:
            if not species or len(set(species)) != len(species):
                raise ValueError("species must contain unique element symbols")
            self.species = sorted(species, key=atomic_numbers.__getitem__)
            self.num_elements = len(self.species)
            z_to_type = torch.full((119,), self.num_elements, dtype=torch.long)
            for index, symbol in enumerate(self.species):
                z_to_type[atomic_numbers[symbol]] = index
        else:
            self.species = None
            self.num_elements = 119 if num_elements is None else int(num_elements)
            if self.num_elements != 119:
                raise ValueError("species is required when num_elements is not 119")
            z_to_type = torch.arange(119, dtype=torch.long) - 1
            z_to_type[0] = self.num_elements
        self.register_buffer("z_to_type", z_to_type)

        radial_dim = self.n_max_radial + 1
        angular_channels = self.n_max_angular + 1
        descriptor_dim = radial_dim + angular_channels * (
            self.l_max + int(self.include_q_222) + int(self.include_q_1111)
        )
        self.descriptor_dim = descriptor_dim
        num_pairs = self.num_elements * self.num_elements
        self.radial_coefficients = nn.Parameter(
            torch.empty(num_pairs, radial_dim, self.basis_size_radial + 1)
        )
        self.angular_coefficients = nn.Parameter(
            torch.empty(num_pairs, angular_channels, self.basis_size_angular + 1)
        )
        self.spherical_harmonics = o3.SphericalHarmonics(
            list(range(1, self.l_max + 1)),
            normalize=False,
            normalization="norm",
        )
        if self.include_q_222:
            wigner_222 = o3.wigner_3j(2, 2, 2).float()
            self.register_buffer(
                "q_222_coefficients",
                torch.stack(
                    [
                        wigner_222[0, 0, 2],
                        wigner_222[0, 1, 3],
                        wigner_222[1, 1, 2],
                        wigner_222[2, 2, 2],
                    ]
                ),
            )
        else:
            self.register_buffer("q_222_coefficients", torch.empty(0))

        if self.typewise_network:
            self.hidden_weight = nn.Parameter(
                torch.empty(self.num_elements, self.num_neurons, descriptor_dim)
            )
            self.hidden_bias = nn.Parameter(torch.zeros(self.num_elements, self.num_neurons))
            self.register_buffer("type_hidden_bias", torch.empty(0))
        else:
            self.hidden_weight = nn.Parameter(torch.empty(self.num_neurons, descriptor_dim))
            self.hidden_bias = nn.Parameter(torch.zeros(self.num_neurons))
            self.type_hidden_bias = nn.Parameter(torch.zeros(self.num_elements, self.num_neurons))
        self.output_weight = nn.Parameter(torch.empty(self.num_elements, self.num_neurons))
        self.atomic_bias = nn.Parameter(torch.zeros(()))
        self.reset_parameters()

    def __setstate__(self, state) -> None:
        super().__setstate__(state)
        if not hasattr(self, "inference_backend"):
            self.inference_backend = "reference"

    @torch.jit.ignore
    def set_inference_backend(self, name: str) -> "NEP":
        """Select an inference backend without changing model parameters."""
        if name not in {"reference", "auto", "native"}:
            raise ValueError("NEP inference backend must be reference, auto, or native")
        self.inference_backend = name
        return self

    def reset_parameters(self) -> None:
        nn.init.normal_(self.radial_coefficients, std=0.05)
        nn.init.normal_(self.angular_coefficients, std=0.05)
        with torch.no_grad():
            for n in range(self.n_max_radial + 1):
                self.radial_coefficients[:, n, n % (self.basis_size_radial + 1)].add_(1.0)
            for n in range(self.n_max_angular + 1):
                self.angular_coefficients[:, n, n % (self.basis_size_angular + 1)].add_(1.0)
        if self.typewise_network:
            for weight in self.hidden_weight:
                nn.init.xavier_uniform_(weight)
        else:
            nn.init.xavier_uniform_(self.hidden_weight)
        nn.init.uniform_(self.output_weight, -self.num_neurons**-0.5, self.num_neurons**-0.5)

    def setup_from_datamodule(self, datamodule: Any) -> None:
        """Resolve ``avg_num_neighbors=auto`` after the dataset is available."""
        if self._avg_num_neighbors_initialized:
            return
        value = datamodule._get_avg_num_neighbors()
        if value is None or float(value) <= 0.0:
            raise ValueError("Could not infer a positive average number of neighbors")
        self.avg_num_neighbors.fill_(float(value))
        self._avg_num_neighbors_initialized = True

    @staticmethod
    def _chebyshev_basis(distance: torch.Tensor, cutoff: float, size: int) -> torch.Tensor:
        x = 2.0 * (distance.clamp_max(cutoff) / cutoff - 1.0).square() - 1.0
        envelope = torch.where(
            distance < cutoff,
            0.5 * torch.cos(torch.pi * distance / cutoff) + 0.5,
            torch.zeros_like(distance),
        )
        polynomials = [torch.ones_like(x)]
        if size > 0:
            polynomials.append(x)
        for _ in range(2, size + 1):
            polynomials.append(2.0 * x * polynomials[-1] - polynomials[-2])
        return 0.5 * (torch.stack(polynomials, dim=-1) + 1.0) * envelope.unsqueeze(-1)

    def _q_222(self, density: torch.Tensor) -> torch.Tensor:
        return self._q_222_with_coefficients(density, self.q_222_coefficients)

    @staticmethod
    def _q_222_with_coefficients(
        density: torch.Tensor, coefficients: torch.Tensor
    ) -> torch.Tensor:
        x0 = density[..., 0]
        x1 = density[..., 1]
        x2 = density[..., 2]
        x3 = density[..., 3]
        x4 = density[..., 4]
        a = coefficients[0]
        b = coefficients[1]
        c = coefficients[2]
        d = coefficients[3]
        return (
            3.0 * a * x2 * (x0.square() + x4.square())
            + 6.0 * b * x0 * x1 * x3
            - 3.0 * b * x1.square() * x4
            + 3.0 * b * x3.square() * x4
            + 3.0 * c * x2 * (x1.square() + x3.square())
            + d * x2.square() * x2
        )

    def forward(
        self,
        data: properties.Type,
        lammps_data: Optional[Any] = None,
        n_local: Optional[int] = None,
        n_ghost: Optional[int] = None,
    ) -> properties.Type:
        if not torch.jit.is_scripting() and self.inference_backend == "auto":
            warnings.warn("Native NEP is unavailable in this build, using Torch reference",
                          RuntimeWarning, stacklevel=2)
        if self.inference_backend == "native":
            raise RuntimeError("Native NEP is unavailable in this build. Set inference_backend=reference.")
        del lammps_data, n_ghost
        if properties.precomputed_edge_energy_gradient in data:
            del data[properties.precomputed_edge_energy_gradient]
        if properties.precomputed_forces in data:
            del data[properties.precomputed_forces]
        types = data.get(properties.atomic_types)
        if types is None:
            types = self.z_to_type.index_select(0, data[properties.Z])
            data[properties.atomic_types] = types

        if torch.any((types < 0) | (types >= self.num_elements)):
            raise ValueError("atomic numbers contain an element outside NEP species")
        num_local = types.shape[0] if n_local is None else n_local
        if not 0 <= num_local <= types.shape[0]:
            raise ValueError("n_local is outside the atom array")
        atomic_energy, hidden = self._reference_atomic_outputs(
            data[properties.edge_idx],
            data[properties.edge_diff],
            types,
            num_local,
            self.radial_coefficients,
            self.angular_coefficients,
            self.hidden_weight,
            self.hidden_bias,
            self.type_hidden_bias,
            self.output_weight,
            self.atomic_bias,
            self.q_222_coefficients,
            self.avg_num_neighbors,
        )
        image_idx = data.get(properties.image_idx)
        if image_idx is None:
            if data[properties.n_atoms].numel() != 1:
                raise ValueError("image_idx is required for batched NEP")
            image_idx = torch.zeros_like(types)
        image_idx = image_idx[:num_local]
        data[properties.image_idx] = image_idx
        energy = torch.zeros_like(data[properties.n_atoms], dtype=atomic_energy.dtype).reshape(-1)
        data[properties.atomic_energy] = atomic_energy
        data[properties.energy] = energy.index_add_(0, image_idx, atomic_energy)
        data[properties.node_feat] = hidden
        data[properties.node_embedding] = hidden
        return data

    def _reference_atomic_outputs(
        self,
        edge_idx: torch.Tensor,
        edge_diff: torch.Tensor,
        types: torch.Tensor,
        num_atoms: int,
        radial_coefficients: torch.Tensor,
        angular_coefficients: torch.Tensor,
        hidden_weight: torch.Tensor,
        hidden_bias: torch.Tensor,
        type_hidden_bias: torch.Tensor,
        output_weight: torch.Tensor,
        atomic_bias: torch.Tensor,
        q_222_coefficients: torch.Tensor,
        avg_num_neighbors: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Evaluate NEP atomic energies for local centers and all their neighbors."""
        center = edge_idx[:, 0]
        pair_type = types[center] * self.num_elements + types[edge_idx[:, 1]]
        # Zero edges are inactive, including in higher derivatives. Keep
        # the direction normalization finite even for padded rows.
        squared = edge_diff.square().sum(dim=-1)
        outer = max(self.cutoff, self.angular_cutoff)
        distance = torch.sqrt(torch.where(squared > 0, squared, outer ** 2))
        radial_basis = self._chebyshev_basis(
            distance, self.cutoff, self.basis_size_radial
        )
        radial_edge = torch.sum(
            radial_basis.unsqueeze(1) * radial_coefficients[pair_type], dim=-1
        )
        descriptor = torch.zeros(
            num_atoms,
            self.n_max_radial + 1,
            dtype=radial_edge.dtype,
            device=radial_edge.device,
        ).index_add_(0, center, radial_edge)
        descriptor = descriptor / avg_num_neighbors

        if (
            self.angular_cutoff == self.cutoff
            and self.basis_size_angular == self.basis_size_radial
        ):
            angular_basis = radial_basis
        else:
            angular_basis = self._chebyshev_basis(
                distance, self.angular_cutoff, self.basis_size_angular
            )
        angular_edge = torch.sum(
            angular_basis.unsqueeze(1) * angular_coefficients[pair_type], dim=-1
        )
        sh = self.spherical_harmonics(
            edge_diff / distance.unsqueeze(-1)
        )
        density = neighbor_density(angular_edge, sh, center, num_atoms)
        density = density / avg_num_neighbors
        angular_descriptors: List[torch.Tensor] = []
        l1_power: Optional[torch.Tensor] = None
        l2_density: Optional[torch.Tensor] = None
        offset = 0
        for degree in range(1, self.l_max + 1):
            width = 2 * degree + 1
            degree_density = density[..., offset : offset + width]
            power = degree_density.square().sum(dim=-1)
            angular_descriptors.append(power)
            if degree == 1:
                l1_power = power
            elif degree == 2:
                l2_density = degree_density
            offset += width

        if self.include_q_222:
            assert l2_density is not None
            angular_descriptors.append(
                self._q_222_with_coefficients(l2_density, q_222_coefficients)
            )
        if self.include_q_1111:
            assert l1_power is not None
            angular_descriptors.append(l1_power.square())
        descriptor = torch.cat([descriptor] + angular_descriptors, dim=-1)

        types = types[:num_atoms]
        if self.typewise_network:
            hidden = torch.tanh(
                torch.bmm(hidden_weight[types], descriptor.unsqueeze(-1)).squeeze(-1)
                + hidden_bias[types]
            )
        else:
            hidden = torch.tanh(
                F.linear(descriptor, hidden_weight, hidden_bias)
                + type_hidden_bias[types]
            )
        atomic_energy = (hidden * output_weight[types]).sum(dim=-1) + atomic_bias
        return atomic_energy, hidden

    def module_groups(self) -> "OrderedDict[str, List[nn.Module]]":
        return OrderedDict((("representation", [self]),))

    def parameter_groups(self) -> List[ParameterGroup]:
        descriptor = [self.radial_coefficients, self.angular_coefficients]
        readout = [
            self.hidden_weight,
            self.hidden_bias,
            self.output_weight,
            self.atomic_bias,
        ]
        if not self.typewise_network:
            readout.append(self.type_hidden_bias)
        return [
            ParameterGroup(name="descriptor", params=descriptor),
            ParameterGroup(name="readout", params=readout),
        ]

    def export_init_kwargs(self) -> Dict[str, Any]:
        return {
            "cutoff": self.cutoff,
            "angular_cutoff": self.angular_cutoff,
            "n_max_radial": self.n_max_radial,
            "n_max_angular": self.n_max_angular,
            "basis_size_radial": self.basis_size_radial,
            "basis_size_angular": self.basis_size_angular,
            "l_max": self.l_max,
            "num_neurons": self.num_neurons,
            "species": list(self.species) if self.species is not None else None,
            "num_elements": self.num_elements,
            "include_q_222": self.include_q_222,
            "include_q_1111": self.include_q_1111,
            "avg_num_neighbors": float(self.avg_num_neighbors.item()),
            "typewise_network": self.typewise_network,
            "inference_backend": self.inference_backend,
            "heads": list(self.heads),
        }
