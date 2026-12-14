import math
from functools import partial
from typing import List, Optional, Type, Union

import torch
from torch import nn

from curator.data import properties

from .._atomwise_nn import AtomwiseNN
from .ewald import EwaldSummation, _active_nodes

try:
    from torch_scatter import scatter_add
except ImportError:
    from curator.utils import scatter_add


class ChargeEquilibration(nn.Module):
    """Project predicted charges onto each system's requested total charge.

    The default preserves Curator's original charge and force convention.
    With ``stationarity=True``, use the inverse-hardness projection, expose
    the chemical potential residual and emit physical terms for composition by
    GlobalRescaleShift. This mode does not modify the local energy or forces.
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
        stationarity: bool = False,
        min_hardness: float = 1.0e-6,
        *args,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        if not math.isfinite(min_hardness) or min_hardness < 0:
            raise ValueError("min_hardness must be nonnegative")
        self.min_hardness = min_hardness
        self.stationarity = stationarity

        def readout(module):
            if isinstance(module, AtomwiseNN):
                return module
            if num_features is None:
                raise ValueError("num_features is required for QEq readouts")
            return module(in_features=num_features, n_hidden=max(num_features // 2, 1),
                          n_hidden_layers=1, out_features=1, use_e3nn=False, activation="silu")

        self.electronegativity_mlp = readout(electronegativity_mlp)
        self.hardness_mlp = readout(hardness_mlp)
        if isinstance(ewald, EwaldSummation):
            self.ewald = ewald
        else:
            opts = {"neutralizing_background": True} if stationarity else {}
            self.ewald = ewald(cutoff=cutoff, k_cutoff=k_cutoff, alpha=alpha, acc_factor=acc_factor, **opts)
        self.compute_forces = compute_forces
        self.constant_potential = constant_potential
        residual = properties.chemical_potential_residual if stationarity else properties.residual_forces
        self.model_outputs = model_outputs if model_outputs is not None else [residual, properties.atomic_charge]

    def __setstate__(self, state):
        super().__setstate__(state)
        if not hasattr(self, "stationarity"):
            self.stationarity = "min_hardness" in state
            self.min_hardness = state.get("min_hardness", 1.e-6)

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

    def _stationary_terms(
        self, data: properties.Type, counts: torch.Tensor, active: Optional[torch.Tensor],
        training: bool,
    ) -> properties.Type:
        charge = data[properties.atomic_charge]
        index = data[properties.image_idx]
        potential = torch.autograd.grad([data[properties.qeq_energy].sum()], [charge],
                                        create_graph=training, retain_graph=True)[0]
        assert potential is not None
        if active is not None:
            potential = torch.where(active, potential, 0.0)
        totals = scatter_add(potential, index, dim=0, dim_size=counts.numel())
        residual = potential - (totals / counts.clamp_min(1))[index]
        if active is not None:
            residual = torch.where(active, residual, 0.0)
        data[properties.chemical_potential] = potential
        data[properties.chemical_potential_residual] = residual
        if not self.compute_forces:
            return data

        # Hold charges fixed while differentiating the electrostatic geometry.
        fixed = data.copy()
        fixed[properties.atomic_charge] = charge.detach()
        electrostatic = self.ewald(fixed)
        positions = data[properties.positions]
        force = -self._position_gradient(electrostatic, positions, training)
        if active is not None:
            force = torch.where(active[:, None], force, 0.0)
        data[properties.ewald_forces] = force
        if properties.residual_forces in self.model_outputs:
            grads: List[Optional[torch.Tensor]] = [residual]
            response = torch.autograd.grad([charge], [positions], grad_outputs=grads,
                                           create_graph=training, retain_graph=True, allow_unused=True)[0]
            data[properties.residual_forces] = torch.zeros_like(positions) if response is None else response

        if properties.strain in data:
            derivative = self._position_gradient(electrostatic, data[properties.strain], training)
            voigt = derivative.reshape(-1, 9)[:, [0, 4, 8, 5, 2, 1]]
            cell = data[properties.cell].reshape(-1, 3, 3)
            volume = (cell[:, 0] * cell[:, 1].cross(cell[:, 2], dim=-1)).sum(dim=1).abs()
            data[properties.ewald_virial] = -voigt
            data[properties.ewald_stress] = voigt / volume.masked_fill(counts == 0, 1.)[:, None]
        return data

    def forward(self, data: properties.Type, training: Optional[bool] = None) -> properties.Type:
        if (self.compute_forces or self.stationarity) and not torch.is_grad_enabled():
            raise RuntimeError("QEq force and potential calculations require gradient tracking")
        training = self.training if training is None else training
        if self.stationarity:
            data = data.copy()
        index = data[properties.image_idx]
        counts = data[properties.n_atoms]
        embedding = data[properties.node_embedding]
        charge = data[properties.atomic_charge]
        active = _active_nodes(data)
        if active is not None:
            embedding = torch.where(active[:, None], embedding, 0.0)
            charge = torch.where(active, charge, 0.0)
            counts = scatter_add(active.to(counts.dtype), index, dim=0, dim_size=counts.numel())

        if self.stationarity and properties.pbc in data:
            periodic = data[properties.pbc].reshape(-1, 3).to(torch.bool).all(dim=1)
            if bool(((counts > 0) & ~periodic).any()):
                raise ValueError("QEq stationarity requires three periodic axes")

        chi = self.electronegativity_mlp._compute(embedding).squeeze(-1)
        hardness = self.hardness_mlp._compute(embedding).squeeze(-1)

        # Project onto the requested charge of each physical system. A bucket
        # may contain empty slots and a final graph containing only dummy atoms.
        # Reduce and subtract in higher precision to limit cancellation
        # when projecting a common charge offset.
        raw = charge.float() if charge.device.type == "mps" else charge.double()
        summed = scatter_add(raw, index, dim=0, dim_size=counts.numel())
        total = torch.zeros_like(summed)
        if properties.total_charge in data:
            total = torch.where(counts > 0, data[properties.total_charge].reshape(-1).to(raw), 0.0)
        curvature = 2. * hardness.square()
        if self.stationarity:
            curvature = curvature + self.min_hardness
            denominator = curvature.to(raw)
            if active is not None:
                denominator = torch.where(active, denominator, 1.0)
            if self.min_hardness == 0. and bool((denominator == 0.).any()):
                raise ValueError("Charge projection requires positive hardness")
            inverse = denominator.reciprocal()
            if active is not None:
                inverse = torch.where(active, inverse, 0.0)
            norm = scatter_add(inverse, index, dim=0, dim_size=counts.numel())
            weights = inverse / norm.masked_fill(counts == 0, 1.)[index]
            charge = (raw + weights * (total - summed)[index]).to(charge)
        else:
            correction = (total - summed) / counts.clamp_min(1)
            charge = (raw + correction[index]).to(charge)
        if active is not None:
            charge = torch.where(active, charge, 0.0)
        if self.stationarity and not charge.requires_grad:
            charge = charge.detach().requires_grad_()
        data[properties.atomic_charge] = charge

        residual = chi.square() * charge + 0.5 * curvature * charge.square()
        residual_energy = scatter_add(residual, index, dim=0, dim_size=counts.numel())
        ewald_energy = self.ewald(data)
        data[properties.ewald_energy] = ewald_energy
        if self.stationarity:
            data[properties.onsite_energy] = residual_energy
            data[properties.qeq_energy] = residual_energy + ewald_energy
            return self._stationary_terms(data, counts, active, training)

        energy = data[properties.energy] + (ewald_energy + residual_energy)
        data[properties.energy] = torch.where(counts > 0, energy, 0.0)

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
