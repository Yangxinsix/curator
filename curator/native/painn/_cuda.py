"""Current-stream bindings for eager Torch. XLA calls the same launcher via ffi.cpp."""

import ctypes as ct
from functools import lru_cache

from .. import _cuda_build

SOURCES = ("messages.cu",)
HEADERS = ("messages.h",)


@lru_cache(maxsize=None)
def _function(device):
    kernel = _cuda_build.torch_library("painn", SOURCES, HEADERS, device).curator_painn_cuda
    kernel.argtypes = [ct.c_void_p, *([ct.c_int] * 4), *([ct.c_void_p] * 11)]
    kernel.restype = ct.c_int
    return kernel


def _launch(scalar, vector, weight, unit, edges, output, gradient, derivatives):
    import torch

    args = (scalar, vector, weight, unit, edges, output, gradient, *derivatives)
    stream = torch.cuda.current_stream(scalar.device)
    status = _function(scalar.device)(
        stream.cuda_stream,
        len(scalar),
        len(edges),
        scalar.shape[1] // 3,
        edges.element_size(),
        *(x.data_ptr() if x is not None else None for x in args),
    )
    if status:
        raise RuntimeError(f"CUDA PaiNN message failed with status {status}")


def forward(scalar, vector, weight, unit, edges, output):
    _launch(scalar, vector, weight, unit, edges, output, None, (None,) * 4)


def backward(scalar, vector, weight, unit, edges, gradient, needed):
    sources = (scalar, vector, weight, unit)
    grads = tuple(x.new_empty(x.shape) if use else None for x, use in zip(sources, needed))
    _launch(*sources, edges, None, gradient.contiguous(), grads)
    return (*grads, None)
