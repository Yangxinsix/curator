"""Select additional frames from a shared atomic Nyström map."""
from __future__ import annotations

from numbers import Integral

import numpy as np
import torch

from .kme_direct import select_direct
from .kme_mean import select_mean
from .op_kernel import OpCountKernel, select_frame_kernel
from .op_maxdet import op_maxdet


KME_METHODS = (
    "op_maxdet", "kernel_maxdet", "fps", "lcmd", "direct",
    "k1_mean_maxdet", "k1_mean_lcmd", "op_mean_maxdet",
)


def _indices(values, name):
    if isinstance(values, torch.Tensor):
        values = values.detach().cpu().numpy()
    if isinstance(values, (tuple, list)) and any(isinstance(i, (bool, np.bool_)) for i in values):
        raise ValueError(f"{name} must contain integers, not booleans.")
    values = np.asarray(values)
    if values.ndim != 1 or (values.size and values.dtype.kind not in "iu"):
        raise ValueError(f"{name} must be a one-dimensional integer sequence.")
    return values.astype(np.int64, copy=False)


def _validate_request(method, anchors, batch_size, seed, pool_size):
    if method not in KME_METHODS:
        raise ValueError(f"Unknown KME method {method!r}. Choose from {KME_METHODS}.")
    anchors = _indices(anchors, "anchors").tolist()
    if len(set(anchors)) != len(anchors) or any(i < 0 or i >= pool_size for i in anchors):
        raise ValueError("anchors must be distinct frame indices inside the pool.")
    if (not isinstance(batch_size, Integral) or isinstance(batch_size, bool)
            or not 0 <= batch_size <= pool_size - len(anchors)):
        raise ValueError("batch_size must be an integer between zero and the number of unselected frames.")
    if not isinstance(seed, Integral) or isinstance(seed, bool) or seed < 0:
        raise ValueError("seed must be a nonnegative integer.")
    return anchors


@torch.no_grad()
def select_kme(
    psi, offsets, *, method: str, anchors=(), batch_size: int, seed: int = 3407, device=None,
) -> tuple[torch.Tensor, dict]:
    """Select frames from the full ordered pool, including any previous anchors.

    `psi` is the FP64 atom-by-feature array from Q5NystromMap.transform.
    `offsets` contains cumulative atom counts starting with zero. The selection
    seed controls DIRECT independently of mapping calibration. Returns only
    `batch_size` *new* original frame indices (CPU long) and JSON diagnostics.
    """
    psi = torch.as_tensor(psi)
    if psi.ndim != 2 or psi.shape[1] == 0 or psi.dtype != torch.float64:
        raise ValueError("psi must be a float64 atom-by-feature matrix with positive width.")
    offsets = _indices(offsets, "offsets")
    if (len(offsets) < 2 or offsets[0] != 0 or offsets[-1] != len(psi)
            or np.any(offsets[1:] <= offsets[:-1])):
        raise ValueError("offsets must span every atom in order with at least one atom per frame.")
    n = len(offsets) - 1
    anchors = _validate_request(method, anchors, batch_size, seed, n)
    for block in psi.split(4096):
        if not torch.isfinite(block).all():
            raise ValueError("psi must contain only finite values.")

    info = dict(method=method, pool_size=n, anchors=len(anchors), batch_size=int(batch_size),
                rank=psi.shape[1], precision="float64")
    if not batch_size:
        return torch.empty(0, dtype=torch.long), info
    request = dict(anchors=anchors, batch_size=int(batch_size))
    if method in ("op_maxdet", "op_mean_maxdet"):
        indices, details = op_maxdet(psi, offsets, device=device, mean=method == "op_mean_maxdet", **request)
    elif method in ("k1_mean_maxdet", "k1_mean_lcmd"):
        indices, details = select_mean(psi, offsets, method=method, device=device, **request)
    else:
        kernel = OpCountKernel(psi, offsets, device=device)
        if method == "direct":
            indices, details = select_direct(kernel, seed=int(seed), **request)
        else:
            indices, details = select_frame_kernel(kernel, method=method, **request)

    selected = set(indices.tolist())
    if (len(indices) != batch_size or len(selected) != batch_size or selected.intersection(anchors)
            or min(selected) < 0 or max(selected) >= n):
        raise ArithmeticError("KME selector returned invalid or repeated frame indices.")
    return indices, {**details, **info}
