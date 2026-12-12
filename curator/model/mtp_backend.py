"""Private CUDA evaluation and training support for :mod:`curator.model.mtp`.

The joint force/energy update differentiates the analytic CUDA evaluator in
one upstream direction. Requests for a differentiable backward (e.g. a
projected Hessian) use the Torch reference with the original inputs.
"""

from __future__ import annotations

from functools import lru_cache
import logging
from pathlib import Path
from threading import Lock
from typing import TYPE_CHECKING, Dict, Optional, Tuple
from weakref import WeakKeyDictionary

import torch
from torch.nn import functional as F

from curator.data import properties
from curator.model.mtp import _FAMILIES
from curator.model.descriptor.native import build_csr, restore_edge_order

if TYPE_CHECKING:
    from curator.model.mtp import MTP


class _NativeMTPFunction(torch.autograd.Function):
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
        if torch.is_grad_enabled():
            # create_graph=True must keep all original dependencies.
            d_diff, d_coeff, d_bias = _reference_backward(
                ctx.model, centers, neighbors, diff, types, coeff, bias, ctx.num_local, upstream
            )
        elif all(g is None for g in upstream[1:]):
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


def _reference_backward(model, centers, neighbors, diff, types, coeff, bias, num_local, upstream):
    grad_atomic, grad_edge, grad_forces, grad_features = upstream
    x = diff if diff.requires_grad else diff.detach().requires_grad_()
    atomic, features = model._reference_from_geometry(
        torch.stack((centers, neighbors), dim=1), x, types, num_local, coeff, bias
    )
    outputs = [(atomic, grad_atomic), (features, grad_features)]
    if grad_edge is not None or grad_forces is not None:
        edge_gradient, = torch.autograd.grad(atomic.sum(), x, create_graph=True)
        if grad_forces is not None:
            direction = grad_forces[centers] - grad_forces[neighbors]
            grad_edge = direction if grad_edge is None else grad_edge + direction
        outputs.append((edge_gradient, grad_edge))
    active = [(y, g) for y, g in outputs if g is not None]
    inputs = (diff, coeff, bias)
    result = iter(torch.autograd.grad(
        [y for y, _ in active], [i for i in inputs if i.requires_grad],
        [g for _, g in active], create_graph=True, allow_unused=True,
    ))
    return tuple(next(result) if i.requires_grad else None for i in inputs)


class _NativeMTPBackend:
    _extension = None
    _extension_lock = Lock()
    _load_failure = ""

    def __init__(self) -> None:
        self._topologies: Dict[Tuple[object, ...], tuple] = {}
        self._packed_basis: "WeakKeyDictionary[MTP, tuple]" = WeakKeyDictionary()
        self._atom_type_cache: "WeakKeyDictionary[MTP, tuple]" = WeakKeyDictionary()
        self._average_cache: "WeakKeyDictionary[MTP, tuple]" = WeakKeyDictionary()

    @classmethod
    def _load_extension(cls):
        if cls._extension is not None:
            return cls._extension
        with cls._extension_lock:
            if cls._extension is None:
                if cls._load_failure:
                    raise RuntimeError(cls._load_failure)
                try:
                    cls._extension = cls._compile_extension()
                except (ImportError, OSError, RuntimeError) as exc:
                    cls._load_failure = str(exc)
                    raise
        return cls._extension

    @staticmethod
    def _compile_extension():
        from torch.utils.cpp_extension import load

        source_dir = Path(__file__).parents[1] / "native"
        return load(
            name="curator_mtp_cuda_v2",
            sources=[str(source_dir / "mtp.cpp"), str(source_dir / "mtp_cuda.cu")],
            extra_cflags=["-O3"], extra_cuda_cflags=["-O3"],
            with_cuda=True, verbose=False,
        )

    def support_reason(
        self, model: "MTP", data: properties.Type, n_local: Optional[int]
    ) -> str:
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
        if not edge_diff.is_cuda or edge_diff.dtype != torch.float32:
            return "native MTP requires CUDA float32 inputs"
        if edge_idx.device != edge_diff.device or edge_idx.dtype != torch.long:
            return "edge_idx must be int64 on the edge device"
        if model.radial_basis_name != "bessel":
            return "native MTP currently supports the Bessel radial basis"
        if model.n_max > 32:
            return "native MTP supports n_max<=32"
        atom_source = data.get(properties.atomic_types, data.get(properties.Z))
        if atom_source is None:
            return "atomic numbers or atomic types are required"
        if atom_source.ndim != 1:
            return "atom types must have shape [atoms]"
        if atom_source.device != edge_diff.device or atom_source.dtype != torch.long:
            return "atom types must be int64 on the edge device"
        floating = (
            model.linear_coefficients,
            model.atomic_bias,
            model.avg_num_neighbors,
            model.embeddings["radial"].basis.bessel_weights,
        )
        if any(
            value.device != edge_diff.device or value.dtype != edge_diff.dtype
            for value in floating
        ):
            return "MTP parameters and buffers must match the edge device and dtype"
        mapper = model.embeddings["onehot"].type_mapper.Z_to_index
        indices = [getattr(model, f"basis_{name}") for name in _FAMILIES]
        if mapper.device != edge_diff.device or any(
            value.device != edge_diff.device for value in indices
        ):
            return "MTP index buffers must be on the edge device"
        num_atoms = atom_source.shape[0] if n_local is None else n_local
        if not 0 <= num_atoms <= atom_source.shape[0]:
            return "n_local is outside the atom array"
        return ""

    def _atom_types(self, model: "MTP", data: properties.Type) -> torch.Tensor:
        supplied = data.get(properties.atomic_types)
        source = supplied if supplied is not None else data[properties.Z]
        mapping = (
            None
            if supplied is not None
            else model.embeddings["onehot"].type_mapper.Z_to_index
        )
        cacheable = not source.is_inference() and (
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
            raise ValueError("atomic numbers contain an element outside MTP species")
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

    def _average_neighbors(self, model: "MTP") -> float:
        source = model.avg_num_neighbors
        cacheable = not source.is_inference()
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
        cacheable = not edge_idx.is_inference() and (edge_ptr is None or not edge_ptr.is_inference())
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

    def _packed(self, model: "MTP") -> tuple[torch.Tensor, torch.Tensor]:
        sources = [getattr(model, f"basis_{name}") for name in _FAMILIES]
        cacheable = all(not value.is_inference() for value in sources)
        signature = (
            tuple((id(value), value._version, value.device) for value in sources)
            if cacheable
            else ()
        )
        cached = self._packed_basis.get(model) if cacheable else None
        if cached is not None and cached[0] == signature:
            return cached[1]
        device = model.linear_coefficients.device
        families = []
        indices = []
        for family, source in enumerate(sources):
            families.append(
                torch.full(
                    (source.shape[0],), family, dtype=torch.long, device=device
                )
            )
            indices.append(F.pad(source, (0, 3 - source.shape[1]), value=-1))
        # Basis indices can be overwritten by a checkpoint. Reject invalid
        # channels before using them in native pointer arithmetic.
        channels = torch.cat([src.reshape(-1) for src in sources])
        if not bool(((channels >= 0) & (channels < model.num_moment_channels)).all()):
            raise ValueError("invalid MTP basis channel")
        packed = (torch.cat(families), torch.cat(indices).contiguous())
        if cacheable:
            self._packed_basis[model] = (signature, packed)
        return packed

    def _extension_forward(
        self,
        model: "MTP",
        row_ptr: torch.Tensor,
        centers: torch.Tensor,
        neighbors: torch.Tensor,
        edge_diff: torch.Tensor,
        atom_types: torch.Tensor,
        linear_coefficients: torch.Tensor,
        atomic_bias: torch.Tensor,
        num_local: int,
        upstream=(),
        need_edge: bool = True,
    ):
        basis = model.embeddings["radial"].basis
        families, indices = self._packed(model)
        return self._load_extension().evaluate(
            row_ptr,
            centers,
            neighbors,
            edge_diff,
            atom_types,
            basis.bessel_weights.contiguous(),
            linear_coefficients.contiguous(),
            atomic_bias.contiguous(),
            families,
            indices,
            num_local,
            model.cutoff,
            basis.prefactor,
            model.cutoff_power,
            self._average_neighbors(model),
            model.n_max,
            model.cutoff_fn_name == "cosine",
            upstream,
            need_edge,
        )

    def evaluate(
        self, model: "MTP", data: properties.Type, n_local: Optional[int]
    ) -> properties.Type:
        atom_types = self._atom_types(model, data)
        data[properties.atomic_types] = atom_types
        num_atoms = atom_types.shape[0] if n_local is None else n_local
        row_ptr, centers, neighbors, order = self._topology(
            data[properties.edge_idx], num_atoms, atom_types.shape[0], data.get(properties.edge_ptr)
        )
        edge_diff = data[properties.edge_diff]
        sorted_diff = (
            edge_diff.contiguous()
            if order is None
            else edge_diff.index_select(0, order).contiguous()
        )
        need_derivatives = (getattr(model, "compute_edge_derivatives", True)
                            or (torch.is_grad_enabled() and sorted_diff.requires_grad))
        atomic, sorted_gradient, forces, features = _NativeMTPFunction.apply(
            self, model, row_ptr, centers, neighbors, sorted_diff, atom_types,
            model.linear_coefficients, model.atomic_bias, num_atoms, need_derivatives,
        )
        data[properties.atomic_energy] = atomic
        image_idx = data.get(properties.image_idx)
        if image_idx is None:
            if data[properties.n_atoms].numel() != 1:
                raise ValueError("image_idx is required for batched native MTP")
            image_idx = torch.zeros_like(atom_types)
        data[properties.image_idx] = image_idx[:num_atoms]
        energy = atomic.new_zeros(data[properties.n_atoms].numel())
        data[properties.energy] = energy.index_add_(0, image_idx[:num_atoms], atomic)
        data[properties.node_feat] = features
        data[properties.node_embedding] = features
        if need_derivatives:
            data[properties.precomputed_edge_energy_gradient] = restore_edge_order(
                sorted_gradient, order
            )
            data[properties.precomputed_forces] = forces
        else:
            data.pop(properties.precomputed_edge_energy_gradient, None)
            data.pop(properties.precomputed_forces, None)
        return data


_NATIVE_BACKEND = _NativeMTPBackend()


@lru_cache(maxsize=16)
def _warn_fallback(reason: str) -> None:
    logging.getLogger(__name__).warning("Falling back to Torch MTP: %s", reason)


def evaluate_with_backend(
    name: str,
    model: "MTP",
    data: properties.Type,
    n_local: Optional[int] = None,
) -> Optional[properties.Type]:
    reason = _NATIVE_BACKEND.support_reason(model, data, n_local)
    if not reason:
        try:
            _NATIVE_BACKEND._load_extension()
        except (OSError, ImportError, RuntimeError) as error:
            reason = f"extension could not be loaded: {error}"
        else:
            # Shape, data and execution errors must surface, especially OOM.
            return _NATIVE_BACKEND.evaluate(model, data, n_local)
    if name == "auto":
        _warn_fallback(reason)
        return None
    if name != "native":
        raise ValueError(f"Unknown MTP backend {name!r}")
    raise RuntimeError(f"MTP backend {name!r} is unavailable: {reason}")
