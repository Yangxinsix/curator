from typing import Callable, List, Optional, Union

import torch

from curator.data import properties
from ._force_output import ForceOutput


class GradientOutput(ForceOutput):
    """Conservative outputs from one energy derivative.

    In evaluation, keep energy available for diagnostics, but only construct
    differentiable forces when a downstream Hessian (or the caller) needs them.
    """

    def __init__(
        self,
        grad_on_edge_diff: bool = True,
        grad_on_positions: bool = False,
        compute_edge_forces: bool = False,
        compute_edge_forces_only: bool = False,
        model_outputs: Optional[List[str]] = None,
        update_callback: Optional[Callable] = None,
    ) -> None:
        super().__init__()
        self.grad_on_edge_diff = grad_on_edge_diff
        self.compute_edge_forces = compute_edge_forces or compute_edge_forces_only
        self.compute_edge_forces_only = compute_edge_forces_only
        self.grad_on_positions = grad_on_positions
        self.requires_higher_order = False
        self.update_callback = update_callback
        self.model_outputs = list(model_outputs) if model_outputs is not None else [properties.forces]
        if self.compute_edge_forces and properties.edge_forces not in self.model_outputs:
            self.model_outputs.append(properties.edge_forces)
        if self.compute_edge_forces_only and properties.forces in self.model_outputs:
            self.model_outputs.remove(properties.forces)

    def __getstate__(self):
        state = super().__getstate__()
        state.pop("_lammps_release_graph", None)
        return state

    @property
    def produces_forces(self) -> bool:
        return properties.forces in self.model_outputs and not self.compute_edge_forces_only

    @torch.jit.ignore
    def update_model_outputs(self, outputs: Union[List[str], str]):
        self.model_outputs.extend([outputs] if isinstance(outputs, str) else outputs)
        if self.update_callback:
            self.update_callback()

    def _write_strain_derivative(
        self, data: properties.Type, derivative: torch.Tensor
    ) -> None:
        # ASE Voigt order. Virial = -dE/d(strain), stress = -virial / |V|.
        voigt = derivative.reshape(-1, 9)[:, [0, 4, 8, 5, 2, 1]]
        data[properties.virial] = -voigt
        if properties.stress in self.model_outputs:
            # Mixed periodic / molecular batches use a zero cell for molecules.
            # Masking a 0/0 prediction in the loss would still give NaN on backward.
            if properties.cell in data:
                cell = data[properties.cell].reshape(-1, 3, 3)
                volume = (cell[:, 0] * cell[:, 1].cross(cell[:, 2], dim=-1)).sum(dim=1).abs()
            else:
                volume = voigt.new_zeros((voigt.shape[0],))
            valid = volume > 0
            safe_volume = volume.masked_fill(~valid, 1)
            data[properties.stress] = voigt.masked_fill(~valid[:, None], 0) / safe_volume[:, None]

    def forward(
        self,
        data: properties.Type,
        training: Optional[bool] = None,
    ) -> properties.Type:
        forces = properties.forces in self.model_outputs and not self.compute_edge_forces_only
        strain = properties.stress in self.model_outputs or properties.virial in self.model_outputs
        edge_forces = self.compute_edge_forces or properties.edge_forces in self.model_outputs
        if not (forces or strain or edge_forces):
            return data

        # Pickled models predating the Hessian flag always built a higher-order graph.
        if training is None:
            training = self.training or getattr(self, "requires_higher_order", True)
        energy = data[properties.energy]
        grad_outputs: List[Optional[torch.Tensor]] = [torch.ones_like(energy)]

        if self.grad_on_edge_diff:
            # Analytic backends may provide just forces, or also dE/d(R_j-R_i).
            cached_forces = data.get("_precomputed_forces")
            if forces and cached_forces is not None:
                data[properties.forces] = cached_forces if training else cached_forces.detach()
                if not strain and not edge_forces:
                    return data
            diff = data[properties.edge_diff]
            gradient = data.get("_precomputed_edge_energy_gradient")
            if gradient is None:
                # The compiled ML-IAP force path consumes backward buffers once.
                retain = training or not getattr(self, "_lammps_release_graph", False)
                gradient = torch.autograd.grad(
                    [energy], [diff], grad_outputs=grad_outputs,
                    retain_graph=retain, create_graph=training, allow_unused=True,
                )[0]
                if gradient is None:
                    gradient = torch.zeros_like(diff)
            elif not training:
                gradient = gradient.detach()
            if edge_forces:
                data[properties.edge_forces] = gradient
            if not (forces or strain):
                return data

            edges = data[properties.edge_idx]
            if forces and cached_forces is None:
                count = (data[properties.positions].shape[0] if properties.positions in data
                         else int(data[properties.n_atoms].sum()))
                # For R_j - R_i, the center gets +gradient and its neighbor -gradient.
                value = diff.new_zeros((count, 3))
                value.index_add_(0, edges[:, 0], gradient)
                value.index_add_(0, edges[:, 1], -gradient)
                data[properties.forces] = value
            if strain:
                vectors = diff if training else diff.detach()
                per_edge = vectors[:, :, None] * gradient[:, None, :]
                graph = data[properties.image_idx][edges[:, 0]]
                derivative = diff.new_zeros((energy.shape[0], 3, 3))
                derivative.index_add_(0, graph, per_edge)
                self._write_strain_derivative(data, derivative)

        elif self.grad_on_positions:
            if edge_forces:
                raise ValueError("Edge forces require gradients with respect to edge differences.")
            inputs: List[torch.Tensor] = []
            if forces:
                inputs.append(data[properties.positions])
            if strain:
                inputs.append(data[properties.strain])
            grads = torch.autograd.grad(
                [energy], inputs, grad_outputs=grad_outputs,
                retain_graph=True, create_graph=training, allow_unused=True,
            )
            if forces:
                position_grad = grads[0]
                data[properties.forces] = (
                    torch.zeros_like(inputs[0]) if position_grad is None else -position_grad
                )
            if strain:
                strain_grad = grads[-1]
                if strain_grad is None:
                    strain_grad = torch.zeros_like(inputs[-1])
                self._write_strain_derivative(data, strain_grad)
        else:
            raise ValueError("Gradients require positions or edge differences.")
        return data

    def __repr__(self):
        return (f"{self.__class__.__name__}(grad_on_edge_diff={self.grad_on_edge_diff}, "
                f"grad_on_positions={self.grad_on_positions}, model_outputs={self.model_outputs})")

class EnergyGradientOutput(torch.nn.Module):
    """Train the conservative energy derivative alongside a direct force head."""

    is_energy_gradient_auxiliary = True
    only_train = True

    def __init__(self, energy_key: str = properties.energy,
                 output_key: str = properties.energy_gradient_forces) -> None:
        super().__init__()
        if output_key == properties.forces:
            raise ValueError("EnergyGradientOutput must not replace the primary force output.")
        self.energy_key = energy_key
        self.output_key = output_key
        self.model_outputs = [output_key]

    def forward(self, data: properties.Type) -> properties.Type:
        if not self.training:
            return data
        positions = data[properties.positions]
        if not positions.requires_grad:
            raise RuntimeError(
                "EnergyGradientOutput needs differentiable positions. Enable "
                "PairwiseDistance.compute_distance_from_R and compute_forces."
            )
        gradient = torch.autograd.grad(
            [data[self.energy_key].sum()], [positions], create_graph=True, retain_graph=True,
        )[0]
        if gradient is None:
            raise RuntimeError("EnergyGradientOutput requires the energy to depend on positions.")
        data[self.output_key] = -gradient
        return data
