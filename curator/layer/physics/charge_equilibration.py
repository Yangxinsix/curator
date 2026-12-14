from .._atomwise_nn import AtomwiseNN
from .ewald import EwaldSummation, _active_nodes
from curator.data import properties
from typing import Union, Type, Optional, List
from functools import partial
import torch
from torch import nn
try:
    from torch_scatter import scatter_add
except ImportError:
    from curator.utils import scatter_add

class ChargeEquilibration(nn.Module):
    """This class implements charge equilibration scheme by calculating Ewald summation and residual energy.
    The residual forces that contributed by electronegativity and hardness energies should be zero under strict charge equilibration.
    This class should be used in combination with training that minimize the residual forces.
    Args:
        num_features: dimensionality of node features
    """
    def __init__(
        self,
        num_features: Optional[int] = None,
        cutoff: Optional[float] = None,
        k_cutoff: Optional[float] = None,
        alpha: Optional[float] = 0.4,     # this value is obtained from the mean value of over 600k entries in Materials Project data
        acc_factor: float = 12.0,
        electronegativity_mlp: Union[AtomwiseNN, Type[AtomwiseNN], partial] = AtomwiseNN,
        hardness_mlp: Union[AtomwiseNN, Type[AtomwiseNN], partial] = AtomwiseNN,
        ewald: Union[EwaldSummation, Type[EwaldSummation], partial] = EwaldSummation,
        compute_forces: bool = True,
        constant_potential: bool = False,
        model_outputs: Optional[List[str]] = None,
        *args,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        if isinstance(electronegativity_mlp, AtomwiseNN):
            self.electronegativity_mlp = electronegativity_mlp
        else:
            self.electronegativity_mlp = electronegativity_mlp(
                in_features=num_features,
                n_hidden=num_features // 2,
                n_hidden_layers=1,
                out_features=1,
                use_e3nn=False,
                activation='silu',
            )
        if isinstance(hardness_mlp, AtomwiseNN):
            self.hardness_mlp = hardness_mlp
        else:
            self.hardness_mlp = hardness_mlp(
                in_features=num_features,
                n_hidden=num_features // 2,
                n_hidden_layers=1,
                out_features=1,
                use_e3nn=False,
                activation='silu',
            )
        if isinstance(ewald, EwaldSummation):
            self.ewald = ewald
        else:
            self.ewald = ewald(cutoff=cutoff, k_cutoff=k_cutoff, alpha=alpha, acc_factor=acc_factor)
        
        self.compute_forces = compute_forces
        self.constant_potential = constant_potential
        self.model_outputs = model_outputs if model_outputs is not None else ["residual_forces", "atomic_charge"]

    @staticmethod
    def _position_gradient(
        energy: torch.Tensor, positions: torch.Tensor, training: bool,
    ) -> torch.Tensor:
        # Isolated atoms and entirely masked replicas can have no position
        # dependence. Both energy terms share the same charge response graph.
        if not energy.requires_grad:
            return torch.zeros_like(positions)
        grad_outputs: List[Optional[torch.Tensor]] = [torch.ones_like(energy)]
        gradient = torch.autograd.grad(
            [energy], [positions], grad_outputs=grad_outputs,
            retain_graph=True, create_graph=training, allow_unused=True,
        )[0]
        return torch.zeros_like(positions) if gradient is None else gradient

    def forward(self, data: properties.Type, training: bool = True) -> properties.Type:
        if self.compute_forces and not torch.is_grad_enabled():
            raise RuntimeError("QEq force computation requires gradient tracking")
        index = data[properties.image_idx]
        counts = data[properties.n_atoms]
        embedding = data[properties.node_embedding]
        charge = data[properties.atomic_charge]
        active = _active_nodes(data)
        if active is not None:
            embedding = torch.where(active[:, None], embedding, 0.0)
            charge = torch.where(active, charge, 0.0)
            counts = scatter_add(active.to(counts.dtype), index, dim=0, dim_size=counts.numel())

        chi = self.electronegativity_mlp._compute(embedding).squeeze(-1)
        hardness = self.hardness_mlp._compute(embedding).squeeze(-1)

        # Project onto the requested charge of each physical system. A bucket
        # may contain empty slots and a final graph containing only dummy atoms.
        # The forward and backward projections both subtract a per-system
        # mean. Reduce and subtract in higher precision to limit cancellation
        # in the nearly zero gradient of the shared charge bias.
        raw = charge.float() if charge.device.type == "mps" else charge.double()
        summed = scatter_add(raw, index, dim=0, dim_size=counts.numel())
        total = torch.zeros_like(summed)
        if properties.total_charge in data:
            total = torch.where(counts > 0, data[properties.total_charge].reshape(-1).to(raw), 0.0)
        correction = (total - summed) / counts.clamp_min(1)
        charge = (raw + correction[index]).to(charge)
        if active is not None:
            charge = torch.where(active, charge, 0.0)
        data[properties.atomic_charge] = charge

        residual = chi.square() * charge + hardness.square() * charge.square()
        residual_energy = scatter_add(residual, index, dim=0, dim_size=counts.numel())
        ewald_energy = self.ewald(data)
        energy = data[properties.energy] + (ewald_energy + residual_energy)
        data[properties.energy] = torch.where(counts > 0, energy, 0.0)
        data[properties.ewald_energy] = ewald_energy

        if self.compute_forces:
            positions = data[properties.positions]
            # Keep the historical Torch QEq convention for both corrections.
            ewald_forces = self._position_gradient(ewald_energy, positions, training)
            residual_forces = self._position_gradient(residual_energy, positions, training)
            forces = data[properties.forces] + ewald_forces
            if active is not None:
                ewald_forces = torch.where(active[:, None], ewald_forces, 0.0)
                residual_forces = torch.where(active[:, None], residual_forces, 0.0)
                forces = torch.where(active[:, None], forces, 0.0)
            data[properties.ewald_forces] = ewald_forces
            data[properties.forces] = forces
            data[properties.residual_forces] = residual_forces
        return data
