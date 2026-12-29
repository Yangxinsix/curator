"""Device-only exact grouping for repeated feature rows."""
import ctypes as ct
from functools import cache
from numbers import Integral

from .. import _cuda_build

__all__ = ["compact"]
_SOURCES = ("compact.cu",)
_HEADERS = ("compact.h",)


@cache
def _torch_function(device):
    lib = _cuda_build.torch_library("mace", _SOURCES, _HEADERS, device)
    fn = lib.curator_mace_compact
    fn.argtypes = [ct.c_void_p, *([ct.c_int] * 3), *([ct.c_void_p] * 5), ct.c_int64]
    fn.restype = ct.c_int
    return fn


def _torch(rows, capacity, scratch_size):
    import torch

    if not rows.is_cuda or rows.dtype not in (torch.float32, torch.float64):
        raise TypeError("Expected float32 or float64 CUDA rows")
    with torch.cuda.device(rows.device):
        fn = _torch_function(rows.device)
        stream = torch.cuda.current_stream(rows.device)
        rows = rows.contiguous()
        rows.record_stream(stream)
        reps = rows.new_empty((capacity,), dtype=torch.int32)
        indices = rows.new_empty((len(rows),), dtype=torch.int32)
        fits = rows.new_empty((), dtype=torch.bool)
        scratch = rows.new_empty((scratch_size,), dtype=torch.int32)
        status = fn(stream.cuda_stream, len(rows), rows.shape[1] * (rows.element_size() // 4),
                    capacity, *(a.data_ptr() for a in (rows, reps, indices, fits, scratch)), scratch_size)
        if status:
            raise RuntimeError(f"CUDA row compaction failed with status {status}")
        return reps, indices, fits


def _jax(rows, capacity, scratch_size):
    import jax
    import jax.numpy as jnp

    if rows.dtype not in (jnp.float32, jnp.float64) or not _cuda_build.jax_cuda_array(rows):
        raise TypeError("Expected float32 or float64 CUDA rows")
    _, target = _cuda_build.jax_library("mace", _SOURCES, _HEADERS)
    # XLA controls the lifetime of all buffers, including the unused fourth
    # output. Its default layout makes the feature dimension contiguous.
    spec = jax.ShapeDtypeStruct
    outputs = (spec((capacity,), jnp.int32), spec((len(rows),), jnp.int32),
               spec((), jnp.bool_), spec((scratch_size,), jnp.int32))
    run = jax.ffi.ffi_call(target, outputs, vmap_method="sequential")
    return tuple(run(rows)[:3])


def compact(rows, capacity):
    """Return representative row numbers, inverse indices and a device bool.

    Group by all bits, including signed zero and NaN payloads. When fits is
    true, rows[representatives][indices] reproduces rows in input order.
    Representative order is unspecified. Unused entries point to row zero.
    On overflow the indices are still in bounds, but the caller must use
    the original, ungrouped computation. Pass detached rows for this
    discrete operation and handle derivatives in the consuming operator.
    """
    if not isinstance(capacity, Integral) or isinstance(capacity, bool):
        raise TypeError("capacity must be a static integer")
    capacity = int(capacity)
    if rows.ndim != 2 or not rows.shape[1]:
        raise ValueError("Expected a matrix with at least one feature per row")
    n, width = rows.shape
    if capacity < 0 or (n == 0) != (capacity == 0):
        raise ValueError("capacity must be positive unless both input and output are empty")
    if max(n, capacity, width * (rows.dtype.itemsize // 4)) >= 2**31:
        raise OverflowError("Row count, capacity and 32-bit words per row must fit int32")
    # The table must fit even an entirely unique batch when capacity is
    # too small. Keep load at most one half and reserve a final counter.
    scratch_size = (1 << (2*n-1).bit_length()) + 1
    run = _torch if hasattr(rows, "is_cuda") else _jax
    return run(rows, capacity, scratch_size)
