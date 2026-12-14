"""Private CUDA evaluation and training support for :mod:`curator.model.mtp`.

The joint force/energy update differentiates the analytic CUDA evaluator in
one upstream direction. Requests for a differentiable backward (e.g. a
projected Hessian) use the Torch reference with the original inputs.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from torch.nn import functional as F

from curator.data import properties
from curator.model.mtp import _FAMILIES
from curator.model.descriptor.backend import LinearDescriptorBackend

if TYPE_CHECKING:
    from curator.model.mtp import MTP


class _NativeMTPBackend(LinearDescriptorBackend):
    family = "MTP"
    version = 5
    native_mixed = True

    def support_reason(self, model: MTP, data: properties.Type, n_local: int | None) -> str:
        reason = super().support_reason(model, data, n_local)
        if reason:
            return reason
        if model.radial_basis_name != "bessel":
            return f"native {self.family} currently supports the Bessel radial basis"
        edge_diff = data[properties.edge_diff]
        if model.n_max > 32:
            return "native MTP supports n_max<=32"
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
        return ""

    def _packed(self, model: "MTP") -> tuple[torch.Tensor, torch.Tensor]:
        sources = [getattr(model, f"basis_{name}") for name in _FAMILIES]
        cacheable = not torch.is_inference_mode_enabled() and all(not v.is_inference() for v in sources)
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


_NATIVE_BACKEND = _NativeMTPBackend()
evaluate_with_backend = _NATIVE_BACKEND.evaluate_with_backend
