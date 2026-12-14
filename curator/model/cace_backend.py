"""Private CUDA evaluation and replay training for :mod:`curator.model.cace`."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from torch.nn import functional as F

from curator.data import properties
from curator.model.descriptor.backend import DescriptorBackend, replay_gradients
from curator.model.descriptor.native import restore_edge_order
from curator.model.descriptor.outputs import descriptor_outputs

if TYPE_CHECKING:
    from curator.model.cace import CACE


class _NativeCACEFunction(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        backend,
        model,
        row_ptr,
        centers,
        neighbors,
        edge_diff,
        atom_types,
        num_local,
        element_embedding,
        radial_mixing,
        atomic_bias,
        *readout_parameters,
    ):
        atomic, edge_gradient, forces, descriptor = backend._extension_forward(
            model,
            row_ptr,
            centers,
            neighbors,
            edge_diff,
            atom_types,
            num_local,
            element_embedding,
            radial_mixing,
            atomic_bias,
            readout_parameters,
        )
        ctx.model = model
        ctx.num_local = num_local
        ctx.readout_names = tuple(name for name, _ in model.readout.named_parameters())
        ctx.set_materialize_grads(False)
        ctx.save_for_backward(
            centers,
            neighbors,
            edge_diff,
            atom_types,
            element_embedding,
            radial_mixing,
            atomic_bias,
            *readout_parameters,
        )
        return atomic, edge_gradient, forces, descriptor

    @staticmethod
    def backward(ctx, grad_atomic, grad_edge, grad_forces, grad_descriptor):
        centers, neighbors, diff, types, embedding, mixing, bias, *readout = ctx.saved_tensors
        create_graph = torch.is_grad_enabled()
        with torch.enable_grad():
            x = diff if diff.requires_grad else diff.detach().requires_grad_()
            descriptor, _ = ctx.model._descriptor_from_parameters(
                torch.stack((centers, neighbors), dim=1), x, types, embedding, mixing
            )
            descriptor = descriptor[:ctx.num_local]
            state = dict(zip(ctx.readout_names, readout))
            atomic = torch.func.functional_call(
                ctx.model.readout, state, (descriptor,)
            ).squeeze(-1) + bias[types[:ctx.num_local]]
            d_diff, *params = replay_gradients(
                centers, neighbors, x, atomic, descriptor, (diff, embedding, mixing, bias, *readout),
                (grad_atomic, grad_edge, grad_forces, grad_descriptor), create_graph=create_graph,
            )
        return None, None, None, None, None, d_diff, None, None, *params


class _NativeCACEBackend(DescriptorBackend):
    family = "CACE"
    version = 3

    def support_reason(self, model: CACE, data: properties.Type, n_local: int | None) -> str:
        if not hasattr(torch, "func"):
            return "native CACE requires PyTorch 2.0 or newer"
        reason = super().support_reason(model, data, n_local)
        if reason:
            return reason
        if model.radial_basis_name != "bessel":
            return f"native {self.family} currently supports the Bessel radial basis"
        edge_diff = data[properties.edge_diff]
        if model.trainable_radial:
            return "native CACE currently requires fixed Bessel frequencies"
        if (
            model.l_max > 4
            or model.correlation > 4
            or model.embedding_dim > 4
            or model.num_raw_radial > 32
            or model.num_radial > 32
        ):
            return (
                "native CACE supports l_max<=4, correlation<=4, "
                "embedding_dim<=4, and radial dimensions<=32"
            )
        floating = [
            model.element_embedding.weight,
            model.radial_mixing,
            model.atomic_bias,
            model.avg_num_neighbors,
            model.embeddings["radial"].basis.bessel_weights,
            *model.readout.parameters(),
            *(
                getattr(model, f"term_weights_{order}")
                for order in range(2, model.correlation + 1)
            ),
        ]
        if any(
            value.device != edge_diff.device or value.dtype != edge_diff.dtype
            for value in floating
        ):
            return "CACE parameters and buffers must match the edge device and dtype"
        integer = [
            model.cartesian_exponents,
            model.angular_degrees,
            *(
                tensor
                for order in range(2, model.correlation + 1)
                for tensor in (
                    getattr(model, f"term_indices_{order}"),
                    getattr(model, f"term_outputs_{order}"),
                )
            ),
        ]
        mapper = model.embeddings["onehot"].type_mapper.Z_to_index
        if any(value.device != edge_diff.device for value in integer) or (
            mapper.device != edge_diff.device
        ):
            return "CACE index buffers must be on the edge device"
        shared_bytes = (
            model.num_edge_channels
            * model.num_raw_radial
            * model.cartesian_exponents.shape[0]
            * edge_diff.element_size()
        )
        limit = torch.cuda.get_device_properties(
            edge_diff.device
        ).shared_memory_per_block
        if shared_bytes > limit:
            return (
                f"CACE raw density needs {shared_bytes} bytes of shared memory; "
                f"device limit is {limit}"
            )
        return ""

    def _packed(self, model: CACE) -> tuple[torch.Tensor, ...]:
        sources = [model.cartesian_exponents, model.angular_degrees]
        for order in range(2, model.correlation + 1):
            sources.extend(
                (
                    getattr(model, f"term_indices_{order}"),
                    getattr(model, f"term_weights_{order}"),
                    getattr(model, f"term_outputs_{order}"),
                )
            )
        cacheable = not torch.is_inference_mode_enabled() and all(not v.is_inference() for v in sources)
        signature = (
            tuple((id(value), value._version, value.device) for value in sources)
            if cacheable
            else ()
        )
        cached = self._packed_basis.get(model) if cacheable else None
        if cached is not None and cached[0] == signature:
            return cached[1]

        # Check checkpoint-provided indices before native pointer arithmetic.
        device = model.cartesian_exponents.device
        powers = model.cartesian_exponents
        degrees = model.angular_degrees
        if (powers.ndim != 2 or powers.shape[1] != 3 or not 1 <= powers.shape[0] <= 35
                or degrees.shape != (powers.shape[0],)
                or not bool(((powers >= 0) & (powers <= model.l_max)).all())
                or not bool(((powers.sum(1) == degrees) & (degrees <= model.l_max)).all())):
            raise ValueError("invalid CACE angular exponents")
        term_indices = []
        term_weights = []
        term_outputs = []
        term_orders = []
        feature_offset = 1
        for order in range(2, model.correlation + 1):
            indices = getattr(model, f"term_indices_{order}")
            outputs = getattr(model, f"term_outputs_{order}")
            weights = getattr(model, f"term_weights_{order}")
            count = int(getattr(model, f"num_invariants_{order}"))
            if (indices.ndim != 2 or indices.shape[1] != order
                    or weights.shape != (indices.shape[0],) or outputs.shape != weights.shape
                    or not bool(((indices >= 0) & (indices < powers.shape[0])).all())
                    or not bool(((outputs >= 0) & (outputs < count)).all())):
                raise ValueError("invalid CACE contraction indices")
            term_indices.append(F.pad(indices, (0, 4 - order), value=-1))
            term_weights.append(weights)
            term_outputs.append(outputs + feature_offset)
            term_orders.append(
                torch.full((indices.shape[0],), order, dtype=torch.long, device=device)
            )
            feature_offset += count
        if feature_offset != model.num_angular_features:
            raise ValueError("CACE contraction and angular feature sizes disagree")
        if term_indices:
            packed_terms = (
                torch.cat(term_indices).contiguous(),
                torch.cat(term_weights).contiguous(),
                torch.cat(term_outputs).contiguous(),
                torch.cat(term_orders).contiguous(),
            )
        else:
            packed_terms = (
                torch.empty((0, 4), dtype=torch.long, device=device),
                torch.empty(0, dtype=model.radial_mixing.dtype, device=device),
                torch.empty(0, dtype=torch.long, device=device),
                torch.empty(0, dtype=torch.long, device=device),
            )
        packed = (
            model.cartesian_exponents.contiguous(),
            model.angular_degrees.contiguous(),
            *packed_terms,
        )
        if cacheable:
            self._packed_basis[model] = (signature, packed)
        return packed

    @staticmethod
    def _atomic_output(
        model: CACE,
        descriptor: torch.Tensor,
        atom_types: torch.Tensor,
        num_local: int,
        atomic_bias: torch.Tensor,
        readout_parameters: tuple[torch.Tensor, ...],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        names = tuple(name for name, _ in model.readout.named_parameters())
        # Keep descriptor derivatives available under inference_mode as well.
        with torch.inference_mode(False), torch.enable_grad():
            state = {
                name: value.clone() if value.is_inference() else value.detach()
                for name, value in zip(names, readout_parameters)
            }
            differentiable = descriptor.clone() if descriptor.is_inference() else descriptor.detach()
            differentiable.requires_grad_()
            atomic = torch.func.functional_call(
                model.readout, state, (differentiable,)
            ).squeeze(-1)
            atomic = atomic + atomic_bias.detach()[atom_types[:num_local]]
            descriptor_adjoint = torch.autograd.grad(atomic.sum(), differentiable)[0]
        return atomic.detach(), descriptor_adjoint.detach()

    def _extension_forward(
        self,
        model: CACE,
        row_ptr: torch.Tensor,
        centers: torch.Tensor,
        neighbors: torch.Tensor,
        edge_diff: torch.Tensor,
        atom_types: torch.Tensor,
        num_local: int,
        element_embedding: torch.Tensor,
        radial_mixing: torch.Tensor,
        atomic_bias: torch.Tensor,
        readout_parameters: tuple[torch.Tensor, ...],
        *, edge_only: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        extension = self._load_extension()
        metadata = self._packed(model)
        basis = model.embeddings["radial"].basis
        arguments = (
            row_ptr,
            centers,
            neighbors,
            edge_diff.contiguous(),
            atom_types,
            basis.bessel_weights.contiguous(),
            element_embedding.contiguous(),
            radial_mixing.contiguous(),
            *metadata,
            num_local,
            model.cutoff,
            basis.prefactor,
            model.cutoff_power,
            self._average_neighbors(model),
            model.num_raw_radial,
            model.num_radial,
            model.l_max,
            model.num_angular_features,
            model.cutoff_fn_name == "cosine",
        )
        descriptor, density = extension.descriptor(*arguments)
        atomic, descriptor_adjoint = self._atomic_output(
            model,
            descriptor,
            atom_types,
            num_local,
            atomic_bias,
            readout_parameters,
        )
        backward = extension.geometry_backward_edges if edge_only else extension.geometry_backward
        edge_gradient, forces = backward(
            *arguments, density, descriptor_adjoint.contiguous()
        )
        return atomic, edge_gradient, forces, descriptor

    def evaluate(self, model: CACE, data: properties.Type, n_local: int | None) -> properties.Type:
        row_ptr, centers, neighbors, diff, atom_types, num_atoms, order = self._geometry(
            model, data, n_local
        )
        atomic, sorted_gradient, forces, descriptor = _NativeCACEFunction.apply(
            self, model, row_ptr, centers, neighbors, diff, atom_types,
            num_atoms, model.element_embedding.weight, model.radial_mixing,
            model.atomic_bias, *model.readout.parameters(),
        )
        data[properties.precomputed_edge_energy_gradient] = restore_edge_order(sorted_gradient, order)
        data[properties.precomputed_forces] = forces
        return descriptor_outputs(data, atomic, descriptor, model.element_embedding(atom_types[:num_atoms]))


_NATIVE_BACKEND = _NativeCACEBackend()
evaluate_with_backend = _NATIVE_BACKEND.evaluate_with_backend
