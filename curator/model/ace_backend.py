"""Private native evaluation and training for :mod:`curator.model.ace`.

Energy-only parameter gradients use the invariants retained by the CUDA
forward and a small analytic CUDA backward.  Force, virial, feature, and
other mixed-derivative losses retain the reference replay until their native
backwards are implemented.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from torch.nn import functional as F

from curator.data import properties
from curator.model.descriptor.backend import LinearDescriptorBackend

if TYPE_CHECKING:
    from curator.model.ace import ACE


class _NativeACEBackend(LinearDescriptorBackend):
    family = "ACE"
    version = 3

    def support_reason(self, model: ACE, data: properties.Type, n_local: int | None) -> str:
        reason = super().support_reason(model, data, n_local)
        if reason:
            return reason
        if model.radial_basis_name != "bessel":
            return f"native {self.family} currently supports the Bessel radial basis"
        edge_diff = data[properties.edge_diff]
        if model.l_max > 4 or model.n_max > 32 or model.correlation > 4:
            return "native ACE supports l_max<=4, n_max<=32, correlation<=4"
        floating = [
            model.linear_coefficients,
            model.atomic_bias,
            model.avg_num_neighbors,
            model.embeddings["radial"].basis.bessel_weights,
        ] + [getattr(model, f"U_matrix_{order}") for order in range(1, model.correlation + 1)]
        if any(
            value.device != edge_diff.device or value.dtype != edge_diff.dtype
            for value in floating
        ):
            return "ACE parameters and buffers must match the edge device and dtype"
        integer = [
            getattr(model, f"channel_combinations_{order}")
            for order in range(1, model.correlation + 1)
        ]
        mapper = model.embeddings["onehot"].type_mapper.Z_to_index
        if any(value.device != edge_diff.device for value in integer) or mapper.device != edge_diff.device:
            return "ACE index buffers must be on the edge device"
        shared_bytes = (
            model.num_density_channels
            * model.angular_irreps.dim
            * edge_diff.element_size()
        )
        limit = torch.cuda.get_device_properties(edge_diff.device).shared_memory_per_block
        if shared_bytes > limit:
            return f"ACE density needs {shared_bytes} bytes of shared memory; device limit is {limit}"
        return ""

    def _packed(self, model: "ACE") -> tuple[torch.Tensor, ...]:
        sources = []
        for order in range(1, model.correlation + 1):
            sources.extend(
                (
                    getattr(model, f"U_matrix_{order}"),
                    getattr(model, f"channel_combinations_{order}"),
                )
            )
        cacheable = not torch.is_inference_mode_enabled() and all(not v.is_inference() for v in sources)
        signature = tuple(
            (id(value), value._version, value.device) for value in sources
        ) if cacheable else ()
        cached = self._packed_basis.get(model) if cacheable else None
        if cached is not None and cached[0] == signature:
            return cached[1]

        device = model.linear_coefficients.device
        combinations = []
        combination_offsets = [0]
        coupling_indices = []
        coupling_values = []
        coupling_offsets = [0]
        path_counts = []
        feature_offsets = [0]
        for order in range(1, model.correlation + 1):
            channels = getattr(model, f"channel_combinations_{order}")
            if (channels.dtype != torch.long or channels.ndim != 2 or channels.shape[1] != order
                    or not bool(((channels >= 0) & (channels < model.num_elements * model.n_max)).all())):
                raise ValueError("invalid ACE density channel")
            combinations.append(F.pad(channels, (0, 4 - order), value=-1))
            combination_offsets.append(combination_offsets[-1] + channels.shape[0])
            coupling = getattr(model, f"U_matrix_{order}")
            if coupling.shape[:-1] != ((model.l_max + 1) ** 2,) * order:
                raise ValueError("invalid ACE angular coupling shape")
            indices = torch.nonzero(coupling)
            padded = torch.full(
                (indices.shape[0], 5), -1, dtype=torch.long, device=device
            )
            padded[:, :order] = indices[:, :order]
            padded[:, 4] = indices[:, order]
            coupling_indices.append(padded)
            coupling_values.append(coupling[tuple(indices.T)])
            coupling_offsets.append(coupling_offsets[-1] + indices.shape[0])
            paths = coupling.shape[-1]
            path_counts.append(paths)
            feature_offsets.append(feature_offsets[-1] + channels.shape[0] * paths)
        if feature_offsets[-1] != model.linear_coefficients.shape[1]:
            raise ValueError("ACE readout and descriptor widths do not match")
        while len(combination_offsets) < 5:
            combination_offsets.append(combination_offsets[-1])
            coupling_offsets.append(coupling_offsets[-1])
            feature_offsets.append(feature_offsets[-1])
        while len(path_counts) < 4:
            path_counts.append(0)
        packed = (
            torch.cat(combinations).contiguous(),
            torch.tensor(combination_offsets, dtype=torch.long, device=device),
            torch.cat(coupling_indices).contiguous(),
            torch.cat(coupling_values).contiguous(),
            torch.tensor(coupling_offsets, dtype=torch.long, device=device),
            torch.tensor(path_counts, dtype=torch.long, device=device),
            torch.tensor(feature_offsets, dtype=torch.long, device=device),
        )
        if cacheable:
            self._packed_basis[model] = (signature, packed)
        return packed

    def _extension_forward(
        self,
        model: "ACE",
        row_ptr: torch.Tensor,
        centers: torch.Tensor,
        neighbors: torch.Tensor,
        edge_diff: torch.Tensor,
        atom_types: torch.Tensor,
        linear_coefficients: torch.Tensor,
        atomic_bias: torch.Tensor,
        num_local: int,
        *, need_edge: bool = True, edge_only: bool = False,
    ):
        metadata = self._packed(model)
        basis = model.embeddings["radial"].basis
        extension = self._load_extension()
        invoke = extension.evaluate_edges if edge_only else extension.forward
        return invoke(
            row_ptr,
            centers,
            neighbors,
            edge_diff,
            atom_types,
            basis.bessel_weights.contiguous(),
            linear_coefficients.contiguous(),
            atomic_bias.contiguous(),
            *metadata,
            num_local,
            model.cutoff,
            basis.prefactor,
            model.cutoff_power,
            self._average_neighbors(model),
            model.n_max,
            model.l_max,
            model.correlation,
            model.cutoff_fn_name == "cosine",
        )


_NATIVE_BACKEND = _NativeACEBackend()
evaluate_with_backend = _NATIVE_BACKEND.evaluate_with_backend
