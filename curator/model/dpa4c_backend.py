"""Eager CUDA dispatch for the DPA4C Nano and Small profiles."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from curator.data import properties as p
from curator.model.descriptor.backend import DescriptorBackend, replay_gradients
from curator.model.descriptor.native import restore_edge_order

if TYPE_CHECKING:
    from curator.model.dpa4c import DPA4C


class _NativeDPA4CFunction(torch.autograd.Function):
    """Evaluate a compressed Nano table and replay the learned radial network in backward."""

    @staticmethod
    def forward(ctx, backend, model, rows, centers, neighbors, diff, types, num_local, *parameters):
        ctx.model = model
        ctx.num_local = num_local
        ctx.set_materialize_grads(False)
        ctx.save_for_backward(centers, neighbors, diff, types, *parameters)
        return tuple(backend._extension_forward(model, rows, centers, neighbors, diff, types, num_local))

    @staticmethod
    def backward(ctx, grad_atomic, grad_edge, grad_forces, grad_descriptor, grad_moments):
        centers, neighbors, diff, types, *parameters = ctx.saved_tensors
        create_graph = torch.is_grad_enabled()
        # Keep the original edge tensor linked to positions for Hessian and
        # feature-dependent losses. Frozen weights can still participate.
        with torch.enable_grad():
            x = diff if diff.requires_grad else diff.detach().requires_grad_()
            atomic, descriptor, moments = ctx.model._reference_from_geometry(
                torch.stack((centers, neighbors), dim=1), x, types, len(types), ctx.num_local
            )
            grads = replay_gradients(
                centers,
                neighbors,
                x,
                atomic,
                descriptor,
                (diff, *parameters),
                (grad_atomic, grad_edge, grad_forces, grad_descriptor),
                create_graph=create_graph,
                extra_outputs=((moments[: ctx.num_local], grad_moments),),
            )
        return (None,) * 5 + (grads[0], None, None, *grads[1:])


class _DPA4CBackend(DescriptorBackend):
    def support_reason(self, model: DPA4C, data: p.Type, n_local: int | None) -> str:
        reason = super().support_reason(model, data, n_local)
        if reason:
            return reason
        diff = data[p.edge_diff]
        if any(
            t.device != diff.device or (t.is_floating_point() and t.dtype != diff.dtype)
            for t in (*model.parameters(), *model.buffers())
        ):
            return "DPA4C parameters and buffers must match the edge device and precision"
        return ""


class _NativeDPA4CBackend(_DPA4CBackend):
    """Compressed Nano artifacts are shared with the CDESC evaluator."""

    family = "DPA4C"
    version = 2

    def support_reason(self, model: DPA4C, data: p.Type, n_local: int | None) -> str:
        reason = super().support_reason(model, data, n_local)
        if reason:
            return reason
        if (model.channels, model.l_max, model.radial_modes) != (8, 2, 0):
            return "native DPA4C requires Nano (C=8, L=2, R=0) or Small (C=32, L=3, R=4)"
        if model.readout_hidden_features != [96, 96, 96]:
            return "native DPA4C Nano requires readout_hidden_features=[96,96,96]"
        if model.readout_activation != "silu" or model.descriptor_dim != 70:
            return "native DPA4C Nano requires the 70-wide SiLU readout"
        if abs(round(model.cutoff / 0.002) * 0.002 - model.cutoff) > 1e-10 * model.cutoff:
            return "native DPA4C Nano cutoff must be an integer multiple of 0.002"
        return ""

    def _artifact(self, model: DPA4C) -> tuple[dict[str, object], tuple[int, ...], int]:
        sources = [*model.parameters(), *model.buffers()]
        cacheable = all(not value.is_inference() for value in sources)
        signature = (
            (model.cutoff, *((id(t), t._version, t.device, t.dtype) for t in sources)) if cacheable else ()
        )
        cached = self._packed_basis.get(model) if cacheable else None
        if cached is not None and cached[0] == signature:
            return cached[1]
        # Pack under ordinary tensor semantics even on a first inference-mode
        # call. Otherwise the cache can retain inference tensors for training.
        with torch.inference_mode(False), torch.autocast(model.atomic_bias.device.type, enabled=False):
            artifact = model._materialize_native()
            packed = {
                name: value.contiguous() if isinstance(value, torch.Tensor) else value
                for name, value in artifact.items()
            }
        dims = tuple(int(value) for value in packed["readout_dims"].tolist())
        activation = int(packed["readout_activation"].item())
        result = packed, dims, activation
        if cacheable:
            self._packed_basis[model] = (signature, result)
        return result

    def _extension_forward(self, model, rows, centers, neighbors, diff, types, num_local, *, edge_only=False):
        artifact, dims, activation = self._artifact(model)
        names = (
            "radial_table",
            "pair_scale",
            "pair_shift",
            "type_embedding",
            "align1",
            "align2",
            "proj1",
            "proj2",
            "bispectrum_degrees",
            "bispectrum_indices",
            "bispectrum_scale",
            "calibration_mean",
            "calibration_inv_std",
            "readout_weights",
            "readout_biases",
            "atomic_bias",
        )
        extension = self._load_extension()
        invoke = extension.evaluate_edges if edge_only else extension.forward
        return invoke(
            rows,
            centers,
            neighbors,
            diff,
            types,
            *(artifact[name] for name in names),
            num_local,
            model.cutoff,
            artifact["table_step"],
            dims,
            activation,
        )

    def evaluate(self, model: DPA4C, data: p.Type, n_local: int | None) -> p.Type:
        rows, centers, neighbors, diff, types, num_local, order = self._geometry(model, data, n_local)
        if "node_mask" in data:
            diff = torch.where(data["node_mask"][centers, None], diff, 0.0)
        atomic, gradient, forces, descriptor, moments = _NativeDPA4CFunction.apply(
            self, model, rows, centers, neighbors, diff, types, num_local, *model.parameters()
        )
        data = model._store_local_output(data, atomic, descriptor, moments)
        data[p.precomputed_edge_energy_gradient] = restore_edge_order(gradient, order)
        data[p.precomputed_forces] = forces
        return data


class _NativeSmallBackend(_DPA4CBackend):
    family = "DPA4C Small"
    dtypes = (torch.float32, torch.float64)

    @staticmethod
    def _load_extension():
        from curator.model.dpa4c_small import _extension

        return _extension()

    def evaluate(self, model: DPA4C, data: p.Type, n_local: int | None) -> p.Type:
        from curator.model.dpa4c_small import descriptor

        types = self._atom_types(model, data)
        data[p.atomic_types] = types
        features, moments = descriptor(model, data[p.edge_idx], model._edge_vectors(data), types)
        atomic = model._atomic_readout(features[:n_local], types[:n_local])
        return model._store_local_output(data, atomic, features[:n_local], moments[:n_local])


_NATIVE_BACKEND = _NativeDPA4CBackend()
_SMALL_BACKEND = _NativeSmallBackend()


def evaluate_with_backend(
    name: str,
    model: DPA4C,
    data: p.Type,
    n_local: int | None = None,
) -> p.Type | None:
    small = (model.channels, model.l_max, model.radial_modes) == (32, 3, 4)
    backend = _SMALL_BACKEND if small else _NATIVE_BACKEND
    return backend.evaluate_with_backend(name, model, data, n_local)
