"""Source sets for the shared native CUDA builder."""
from .. import _cuda_build

_HEADERS = ("neighbor_cuda.h",)
_SOURCES = ("neighbors_cuda.cu",)


def torch_library(device):
    return _cuda_build.torch_library("neighbors", (*_SOURCES, "csr_cuda.cu"), _HEADERS, device)


def jax_library():
    return _cuda_build.jax_library("neighbors", _SOURCES, _HEADERS)
