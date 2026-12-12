"""Small tensor helpers shared by native descriptor evaluators."""

from __future__ import annotations

from typing import Optional

import torch


def build_csr(
    edge_idx: torch.Tensor,
    num_local: int,
    num_total: int,
    edge_ptr: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    """Validate an edge list and group it by center atom."""
    if edge_idx.ndim != 2 or edge_idx.shape[1] != 2 or edge_idx.dtype != torch.long:
        raise ValueError("edge_idx must have shape [edges, 2] and dtype int64")
    if not 0 <= num_local <= num_total:
        raise ValueError("num_local must be between zero and num_total")
    centers = edge_idx[:, 0]
    neighbors = edge_idx[:, 1]
    if centers.numel():
        valid, already_sorted = (
            bool(value)
            for value in torch.stack(
                (
                    torch.all(
                        (centers >= 0)
                        & (centers < num_local)
                        & (neighbors >= 0)
                        & (neighbors < num_total)
                    ),
                    torch.all(centers[1:] >= centers[:-1]),
                )
            ).tolist()
        )
    else:
        valid = already_sorted = True
    if not valid:
        raise ValueError(
            "edge_idx centers must address local atoms and neighbors must "
            "address local or ghost atoms"
        )
    # A representation may apply an additional cutoff after neighbor
    # construction. Only reuse a supplied CSR if it still describes every row.
    if (already_sorted and edge_ptr is not None and edge_ptr.shape == (num_local + 1,)
            and edge_ptr.dtype == torch.long and edge_ptr.device == centers.device):
        row = torch.arange(len(centers), device=centers.device)
        matches = ((edge_ptr[0] == 0) & (edge_ptr[-1] == len(centers))
                   & (edge_ptr[:-1] <= edge_ptr[1:]).all()
                   & (edge_ptr[centers] <= row).all()
                   & (row < edge_ptr[centers + 1]).all())
        if bool(matches):
            return edge_ptr.contiguous(), centers.contiguous(), neighbors.contiguous(), None
    order = None if already_sorted else torch.argsort(centers, stable=True)
    if order is not None:
        centers = centers.index_select(0, order)
        neighbors = neighbors.index_select(0, order)
    centers = centers.contiguous()
    neighbors = neighbors.contiguous()
    counts = torch.bincount(centers, minlength=num_local)
    row_ptr = torch.empty(num_local + 1, dtype=torch.long, device=edge_idx.device)
    row_ptr[0] = 0
    torch.cumsum(counts, dim=0, out=row_ptr[1:])
    return row_ptr, centers, neighbors, order


def restore_edge_order(
    values: torch.Tensor,
    order: Optional[torch.Tensor],
) -> torch.Tensor:
    """Undo the permutation returned by :func:`build_csr`."""
    if order is None:
        return values
    restored = torch.empty_like(values)
    restored.index_copy_(0, order, values)
    return restored
