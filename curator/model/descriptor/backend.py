"""Native adapter support for local density descriptors.

Each model owns its extension entry point, parameter packing and size limits.
Graph validation, ownership, padding and build failures are handled here.
"""

from __future__ import annotations

from functools import lru_cache
import logging
from typing import Optional
from weakref import WeakKeyDictionary

import torch

from curator.data import properties
from .native import build_csr, restore_edge_order
from .outputs import descriptor_edges, descriptor_outputs


@lru_cache(maxsize=32)
def _warn_fallback(family: str, reason: str) -> None:
    logging.getLogger(__name__).warning("Falling back to Torch %s: %s", family, reason)


class DescriptorBackend:
    family: str
    version: int
    dtypes = (torch.float32,)

    def __init__(self) -> None:
        self._topologies = {}
        self._packed_basis = WeakKeyDictionary()
        self._atom_type_cache = WeakKeyDictionary()
        self._average_cache = WeakKeyDictionary()

    @classmethod
    def _load_extension(cls):
        from curator.native.extension import load_cuda_extension

        return load_cuda_extension(cls.family.lower(), version=cls.version)

    def evaluate_with_backend(self, name: str, model, data: properties.Type, n_local=None):
        if name not in {"native", "auto"}:
            raise ValueError(f"Unknown {self.family} backend {name!r}")
        reason = self.support_reason(model, data, n_local)
        if not reason:
            try:
                self._load_extension()
            except (OSError, ImportError, RuntimeError) as error:
                reason = f"extension could not be loaded: {error}"
            else:
                # Never retry a failed kernel or OOM on another backend.
                return self.evaluate(model, data, n_local)
        if name == "auto":
            _warn_fallback(self.family, reason)
            return None
        raise RuntimeError(f"{self.family} backend {name!r} is unavailable: {reason}")

    def support_reason(self, model, data: properties.Type, n_local: int | None) -> str:
        edge_idx = data.get(properties.edge_idx)
        edge_diff = data.get(properties.edge_diff)
        if edge_idx is None or edge_diff is None:
            return "edge_idx and edge_diff are required"
        if edge_idx.ndim != 2 or edge_idx.shape[1] != 2:
            return "edge_idx must have shape [edges, 2]"
        if edge_diff.ndim != 2 or edge_diff.shape[1] != 3:
            return "edge_diff must have shape [edges, 3]"
        if edge_idx.shape[0] != edge_diff.shape[0]:
            return "edge_idx and edge_diff sizes do not match"
        if not edge_diff.is_cuda or edge_diff.dtype not in self.dtypes:
            accepted = " or ".join(str(dtype).removeprefix("torch.") for dtype in self.dtypes)
            return f"native {self.family} requires CUDA {accepted} inputs"
        if edge_idx.device != edge_diff.device or edge_idx.dtype != torch.long:
            return "edge_idx must be int64 on the edge device"
        atom_source = data.get(properties.atomic_types, data.get(properties.Z))
        if atom_source is None:
            return "atomic numbers or atomic types are required"
        if atom_source.ndim != 1:
            return "atom types must have shape [atoms]"
        if atom_source.device != edge_diff.device or atom_source.dtype != torch.long:
            return "atom types must be int64 on the edge device"
        num_atoms = atom_source.shape[0] if n_local is None else n_local
        if not 0 <= num_atoms <= atom_source.shape[0]:
            return "n_local is outside the atom array"
        return ""

    def _atom_types(self, model, data: properties.Type) -> torch.Tensor:
        supplied = data.get(properties.atomic_types)
        source = supplied if supplied is not None else data[properties.Z]
        mapping = (
            None
            if supplied is not None
            else model.embeddings["onehot"].type_mapper.Z_to_index
        )
        cacheable = not torch.is_inference_mode_enabled() and not source.is_inference() and (
            mapping is None or not mapping.is_inference()
        )
        source_version = source._version if cacheable else -1
        mapping_version = mapping._version if mapping is not None and cacheable else -1
        cached = self._atom_type_cache.get(model)
        if (
            cacheable
            and cached is not None
            and cached[0] is source
            and cached[1] == source_version
            and cached[2] is mapping
            and cached[3] == mapping_version
        ):
            return cached[4]
        values = source if mapping is None else mapping.index_select(0, source)
        if values.numel() and not bool(
            torch.all((values >= 0) & (values < model.num_elements)).item()
        ):
            raise ValueError(f"atomic numbers contain an element outside {self.family} species")
        values = values.contiguous()
        if cacheable:
            self._atom_type_cache[model] = (
                source,
                source_version,
                mapping,
                mapping_version,
                values,
            )
        return values

    def _average_neighbors(self, model) -> float:
        source = model.avg_num_neighbors
        cacheable = not torch.is_inference_mode_enabled() and not source.is_inference()
        version = source._version if cacheable else -1
        cached = self._average_cache.get(model) if cacheable else None
        if (
            cached is not None
            and cached[0] is source
            and cached[1] == version
        ):
            return cached[2]
        value = float(source.item())
        if cacheable:
            self._average_cache[model] = (source, version, value)
        return value

    def _topology(
        self, edge_idx: torch.Tensor, num_local: int, num_total: int,
        edge_ptr: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        cacheable = (not torch.is_inference_mode_enabled() and not edge_idx.is_inference()
                     and (edge_ptr is None or not edge_ptr.is_inference()))
        version = edge_idx._version if cacheable else -1
        key = (
            edge_idx.device,
            edge_idx.data_ptr(),
            version,
            tuple(edge_idx.shape),
            tuple(edge_idx.stride()),
            (id(edge_ptr), edge_ptr._version) if edge_ptr is not None and cacheable else None,
            num_local,
            num_total,
        )
        cached = self._topologies.get(key) if cacheable else None
        if cached is not None and cached[0] is edge_idx:
            return cached[1:]
        result = build_csr(edge_idx, num_local, num_total, edge_ptr)
        if cacheable:
            self._topologies = {key: (edge_idx, *result)}
        return result

    def _geometry(self, model, data, n_local):
        atom_types = self._atom_types(model, data)
        data[properties.atomic_types] = atom_types
        num_atoms = atom_types.shape[0] if n_local is None else n_local
        row_ptr, centers, neighbors, order = self._topology(
            data[properties.edge_idx], num_atoms, atom_types.shape[0], data.get(properties.edge_ptr)
        )
        edge_diff = descriptor_edges(data)
        sorted_diff = (
            edge_diff.contiguous()
            if order is None
            else edge_diff.index_select(0, order).contiguous()
        )
        return row_ptr, centers, neighbors, sorted_diff, atom_types, num_atoms, order


def replay_gradients(
    centers, neighbors, x, atomic, features, inputs, upstream, *, create_graph, extra_outputs=(),
):
    """Differentiate a replayed Torch descriptor, including the force pullback."""
    grad_atomic, grad_edge, grad_forces, grad_features = upstream
    outputs = [(atomic, grad_atomic), (features, grad_features), *extra_outputs]
    if grad_edge is not None or grad_forces is not None:
        edge_gradient, = torch.autograd.grad(atomic.sum(), x, create_graph=True)
        if grad_forces is not None:
            direction = grad_forces[centers] - grad_forces[neighbors]
            grad_edge = direction if grad_edge is None else grad_edge + direction
        outputs.append((edge_gradient, grad_edge))
    active = [(y, g) for y, g in outputs if g is not None and y.requires_grad]
    requested = [i for i in inputs if i.requires_grad]
    if not active or not requested:
        return (None,) * len(inputs)
    result = iter(torch.autograd.grad(
        [y for y, _ in active], requested, [g for _, g in active],
        create_graph=create_graph, allow_unused=True,
    ))
    return tuple(next(result) if i.requires_grad else None for i in inputs)


class _LinearDescriptorFunction(torch.autograd.Function):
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
        linear_coefficients,
        atomic_bias,
        num_local,
        need_derivatives,
    ):
        atomic, edge_gradient, forces, features = backend._extension_forward(
            model,
            row_ptr,
            centers,
            neighbors,
            edge_diff,
            atom_types,
            linear_coefficients,
            atomic_bias,
            num_local, need_edge=need_derivatives,
        )
        ctx.backend = backend
        ctx.model = model
        ctx.num_local = num_local
        ctx.set_materialize_grads(False)
        ctx.save_for_backward(
            row_ptr,
            centers,
            neighbors,
            edge_diff,
            atom_types,
            linear_coefficients,
            atomic_bias,
            edge_gradient,
            features,
        )
        return atomic, edge_gradient, forces, features

    @staticmethod
    def backward(ctx, grad_atomic, grad_edge, grad_forces, grad_features):
        (row_ptr, centers, neighbors, diff, types, coeff, bias,
         edge_gradient, features) = ctx.saved_tensors
        need_edge, need_coeff, need_bias = (ctx.needs_input_grad[i] for i in (5, 7, 8))
        upstream = (grad_atomic, grad_edge, grad_forces, grad_features)
        create_graph = torch.is_grad_enabled()
        mixed = any(g is not None for g in upstream[1:])
        if create_graph or (mixed and not ctx.backend.native_mixed):
            # Retain the original dependencies for second and higher derivatives.
            with torch.enable_grad():
                x = diff if diff.requires_grad else diff.detach().requires_grad_()
                atomic, features = ctx.model._reference_from_geometry(
                    torch.stack((centers, neighbors), dim=1), x, types, ctx.num_local, coeff, bias
                )
                d_diff, d_coeff, d_bias = replay_gradients(
                    centers, neighbors, x, atomic, features, (diff, coeff, bias), upstream,
                    create_graph=create_graph,
                )
        elif not mixed:
            d_diff = edge_gradient * grad_atomic[centers, None] if need_edge else None
            d_coeff = d_bias = None
            if need_coeff or need_bias:
                d_coeff, d_bias = ctx.backend._load_extension().energy_backward(
                    types, features, grad_atomic.contiguous(), coeff.contiguous(), bias.contiguous()
                )
        else:
            empty = diff.new_empty(0)
            grads = [g.contiguous() if g is not None else empty for g in upstream]
            d_diff, d_coeff, d_bias = ctx.backend._extension_forward(
                ctx.model, row_ptr, centers, neighbors, diff, types, coeff,
                bias, ctx.num_local, grads, need_edge
            )
            # Forces and invariant features do not involve the constant
            # bias. Returning None also avoids spurious weight decay.
            if grad_atomic is None:
                d_bias = None
                if grad_edge is None and grad_forces is None:
                    d_coeff = None
        return (
            None, None, None, None, None,
            d_diff if need_edge else None, None,
            d_coeff if need_coeff else None,
            d_bias if need_bias else None, None, None,
        )


class LinearDescriptorBackend(DescriptorBackend):
    """Linear atomic energy with an optional native mixed derivative kernel."""

    native_mixed = False

    def evaluate(self, model, data: properties.Type, n_local: int | None) -> properties.Type:
        row_ptr, centers, neighbors, sorted_diff, atom_types, num_atoms, order = self._geometry(
            model, data, n_local
        )
        need_derivatives = (getattr(model, "compute_edge_derivatives", True)
                            or (torch.is_grad_enabled() and sorted_diff.requires_grad))
        atomic, sorted_gradient, forces, features = _LinearDescriptorFunction.apply(
            self, model, row_ptr, centers, neighbors, sorted_diff, atom_types,
            model.linear_coefficients, model.atomic_bias, num_atoms, need_derivatives,
        )
        data = descriptor_outputs(data, atomic, features)
        if need_derivatives:
            data[properties.precomputed_edge_energy_gradient] = restore_edge_order(
                sorted_gradient, order
            )
            data[properties.precomputed_forces] = forces
        else:
            data.pop(properties.precomputed_edge_energy_gradient, None)
            data.pop(properties.precomputed_forces, None)
        return data
