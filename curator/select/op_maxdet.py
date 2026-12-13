"""Greedy log-determinant selection on additive atomic second moments."""

import heapq
import math

import numpy as np
import torch


_RIDGE = 0.01
_ATOM_TILE = 8192
_GRAM_TILE = 2**20


def _marginals(psi, offsets, indices, chol, mean, device):
    """Score frames without forming per-candidate feature covariances.

    If H = L L.T is the current regularized sum and X is a candidate frame,
    the determinant lemma gives logdet(I + Y Y.T) for Y = X L^(-T).
    Frames of equal length share a batched factorization.
    """
    rank = psi.shape[1]
    sizes = offsets[indices + 1] - offsets[indices]
    order = np.argsort(sizes, kind="stable")
    boundaries = np.flatnonzero(np.diff(sizes[order])) + 1
    gains = torch.empty(len(indices), dtype=psi.dtype, device=device)
    for group in np.split(order, boundaries):
        size = int(sizes[group[0]])
        # Keep the original atom-space rounding for ordinary frames. If a
        # single Gram exceeds the tile, the dual determinant caps it at rank.
        width = min(rank, size) if size * size > _GRAM_TILE else size
        step = max(1, min(_ATOM_TILE // size, _GRAM_TILE // (width * width)))
        for start in range(0, len(group), step):
            rows = group[start:start + step]
            atoms = offsets[indices[rows], None] + np.arange(size)
            ids = torch.as_tensor(atoms.ravel(), device=psi.device)
            block = psi.index_select(0, ids).to(device)
            if chol is None:
                block.mul_(1.0 / math.sqrt(_RIDGE))
            elif hasattr(torch.linalg, "solve_triangular"):
                block = torch.linalg.solve_triangular(chol, block.T, upper=False).T
            else:  # Torch 1.9
                block = torch.triangular_solve(block.T, chol, upper=False).solution.T
            y = block.reshape(len(rows), size, rank)
            if size > width:
                y = y.transpose(1, 2)
            gram = y @ y.transpose(1, 2)
            if mean:
                gram.div_(size)
            gram.diagonal(dim1=1, dim2=2).add_(1.0)
            factors, status = torch.linalg.cholesky_ex(gram)
            gain = 2 * factors.diagonal(dim1=1, dim2=2).log().sum(dim=1)
            gains[torch.as_tensor(rows, device=device)] = gain.masked_fill(status != 0, float("nan"))
    values = gains.cpu().numpy()
    if not np.isfinite(values).all() or (values < 0).any():
        raise ArithmeticError("Invalid FP64 operator log-determinant gain.")
    return values


def _refresh_best(heap, score):
    """Recompute stale upper bounds until no unexamined frame can win."""
    refreshed = []
    limit = 4
    best = (math.inf, -1)
    cutoff = math.inf
    while heap and heap[0][0] <= cutoff:
        batch = []
        while len(batch) < limit and heap and heap[0][0] <= cutoff:
            batch.append(heapq.heappop(heap)[1])
        fresh = score(np.asarray(batch, dtype=np.int64))
        refreshed.extend(fresh)
        # Recheck close bounds before breaking ties by original frame index.
        best = min(best, min(fresh))
        cutoff = best[0] + 32 * np.finfo(float).eps * max(1.0, abs(best[0]))
        limit = min(2 * limit, 32)
    for entry in refreshed:
        if entry != best:
            heapq.heappush(heap, entry)
    return best


@torch.no_grad()
def op_maxdet(psi, offsets, *, anchors, batch_size, mean=False, device=None, lazy=True):
    """Select additional frames from a validated FP64 atomic embedding.

    Each frame contributes X.T @ X, optionally divided by its atom count.
    The absolute ridge is shared by the count and mean objectives.
    """
    device = psi.device if device is None else torch.device(device)
    selected, gains = [], []
    info = {
        "method": "op_mean_maxdet" if mean else "op_maxdet",
        "ridge": _RIDGE,
        "selected_marginal_gains": gains,
        "evaluated_marginals": 0,
        "lazy": lazy,
    }
    if batch_size == 0:
        return torch.empty(0, dtype=torch.long, device="cpu"), info

    available = np.ones(len(offsets) - 1, dtype=bool)
    available[anchors] = False
    covariance = torch.eye(psi.shape[1], dtype=psi.dtype, device=device).mul_(_RIDGE)

    def add(index):
        frame = psi[offsets[index]:offsets[index + 1]].to(device)
        covariance.addmm_(frame.T, frame, alpha=1.0 / len(frame) if mean else 1.0)

    def score(indices):
        values = _marginals(psi, offsets, indices, chol, mean, device)
        info["evaluated_marginals"] += len(indices)
        return [(-float(value), int(i)) for value, i in zip(values, indices)]

    for index in anchors:
        add(index)
    chol = torch.linalg.cholesky(covariance) if len(anchors) else None
    if lazy:
        heap = score(np.flatnonzero(available))
        heapq.heapify(heap)

    for step in range(batch_size):
        if lazy:
            negative, index = _refresh_best(heap, score) if step else heapq.heappop(heap)
        else:
            negative, index = min(score(np.flatnonzero(available)))
        available[index] = False
        selected.append(index)
        gains.append(-negative)
        if step + 1 < batch_size:
            add(index)
            chol = torch.linalg.cholesky(covariance)
    return torch.tensor(selected, dtype=torch.long, device="cpu"), info
