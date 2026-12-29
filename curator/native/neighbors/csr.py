"""Linear CSR layout for data supplied without a native neighbor search."""
from __future__ import annotations

import ctypes as ct
from operator import index

import numpy as np


def _cpu_layout(centers, rows):
    from curator.native._neighbors import csr_layout as layout

    ptr, order = layout(np.require(centers, dtype=np.int64, requirements=("C", "A")), rows)
    return np.frombuffer(ptr, np.int64), np.frombuffer(order, np.int64)


def _device_layout(centers, rows):
    import torch
    from ._cuda_build import torch_library

    with torch.cuda.device(centers.device):
        stream = torch.cuda.current_stream(centers.device)
        centers.record_stream(stream)
        ptr = centers.new_zeros(rows + 1)
        order = torch.empty_like(centers)
        if centers.numel():
            ptr[1:].scatter_add_(0, centers, torch.ones_like(centers))
            ptr.cumsum_(0)
            cursor = ptr[:-1].clone()
            scatter = torch_library(centers.device).curator_scatter_rows
            scatter.argtypes = [ct.c_void_p, ct.c_int64, ct.c_void_p, ct.c_void_p, ct.c_void_p]
            scatter.restype = ct.c_int
            status = scatter(centers.data_ptr(), centers.numel(), cursor.data_ptr(),
                             order.data_ptr(), stream.cuda_stream)
            if status:
                raise RuntimeError(f"CUDA CSR scatter failed with status {status}")
        return ptr, order


def csr_layout(centers, num_rows, *, validated=False):
    """Return row offsets and gather indices. No within-row order is required.

    Set validated only after checking every center is in [0, num_rows) on
    this stream, to avoid a duplicate synchronization on CUDA.
    """
    num_rows = index(num_rows)
    if num_rows < 0 or centers.ndim != 1:
        raise ValueError("Expected a vector of centers and a non-negative row count")
    if isinstance(centers, np.ndarray):
        if centers.dtype.kind not in "iu":
            raise TypeError("Expected integer centers")
        return _cpu_layout(centers, num_rows)

    import torch

    if centers.dtype not in (torch.int32, torch.int64):
        raise TypeError("Expected int32 or int64 centers")
    if centers.is_cuda:
        if not validated and centers.numel() and not bool(((centers >= 0) & (centers < num_rows)).all()):
            raise ValueError("center outside CSR row range")
        return _device_layout(centers.long().contiguous(), num_rows)
    ptr, order = _cpu_layout(centers.detach().cpu().numpy(), num_rows)
    return (torch.as_tensor(ptr, device=centers.device), torch.as_tensor(order, device=centers.device))
