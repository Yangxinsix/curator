"""First-order frame means for the shared atomic Nyström embedding."""
from __future__ import annotations

import math

import numpy as np
import torch

from .kernel import KernelMatrix
from .op_kernel import select_frame_kernel


_RIDGE = 0.01


class _MeanKernel(KernelMatrix):
    """Keep the first-order diagonal and columns in the reference FP64 order."""

    def __init__(self, psi, offsets, device):
        super().__init__(len(offsets) - 1)
        # Reduce before transferring the much smaller frame table.
        lengths = np.diff(offsets)
        if hasattr(torch, "segment_reduce"):
            counts = torch.as_tensor(lengths, device=psi.device)
            means = torch.segment_reduce(psi, "mean", lengths=counts)
        else:  # Torch 1.9
            means = torch.stack([frame.mean(0) for frame in psi.split(lengths.tolist())])
        self.means = means.to(device)
        # A sum of squares via einsum can reorder near-tied unit vectors.
        self.diag = torch.linalg.vector_norm(self.means, dim=1).square()
        if not torch.isfinite(self.diag).all():
            raise ArithmeticError("Nonfinite first-order frame norm.")

    def get_diag(self):
        return self.diag

    def get_column(self, i):
        return self.means @ self.means[i]


def _rank_one_update(upper, pivot):
    """Apply Givens rotations so R.T @ R gains the outer product of pivot."""
    from scipy.linalg.blas import drot

    work = pivot.copy()
    for i, b in enumerate(work):
        if b == 0.0:
            continue
        a = upper[i, i]
        norm = math.hypot(a, b)
        upper[i, i] = norm
        if i + 1 < len(work):
            drot(upper[i, i + 1:], work[i + 1:], a / norm, b / norm,
                 overwrite_x=1, overwrite_y=1)


def _mean_maxdet(kernel, anchors, batch_size):
    """Maintain the feature-space Cholesky factor and one leverage per frame."""
    from scipy.linalg import cho_solve

    means = kernel.means
    upper = np.eye(means.shape[1]) * math.sqrt(_RIDGE)
    leverage = kernel.get_diag() / _RIDGE
    selected, gains = [], []
    for step in range(len(anchors) + batch_size):
        if step < len(anchors):
            index = anchors[step]
        else:
            index = int(torch.argmax(leverage))
            score = float(leverage[index])
            if not math.isfinite(score) or score < 0:
                raise ArithmeticError("Invalid first-order MaxDet leverage.")
            selected.append(index)
            gains.append(math.log1p(score))
        if len(selected) == batch_size:
            break

        # Use the pre-update inverse to downdate all leverages in one matvec.
        pivot = means[index].cpu().numpy()
        weight = cho_solve((upper, False), pivot, check_finite=False)
        direction = weight / math.sqrt(1.0 + float(pivot @ weight))
        projection = means @ torch.as_tensor(direction, device=means.device)
        leverage.addcmul_(projection, projection, value=-1.0)
        leverage[index] = -math.inf
        _rank_one_update(upper, pivot)

    return torch.tensor(selected, dtype=torch.long), {
        "ridge": _RIDGE,
        "selected_marginal_gains": gains,
        "selected_scores": gains,
    }


@torch.no_grad()
def select_mean(psi, offsets, *, method, anchors, batch_size, device=None):
    """Select new frames using first-order means of a validated embedding."""
    kernel = _MeanKernel(psi, offsets, device)
    if method == "k1_mean_maxdet":
        indices, info = _mean_maxdet(kernel, anchors, batch_size)
    elif method == "k1_mean_lcmd":
        indices, info = select_frame_kernel(
            kernel, method="lcmd", anchors=anchors, batch_size=batch_size,
        )
    else:
        raise ValueError(f"Unknown first-order selection method {method!r}.")
    info.update(method=method, atomic_reduction="mean")
    return indices, info
