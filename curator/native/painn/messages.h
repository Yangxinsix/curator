#pragma once
#include <cuda_runtime_api.h>

// Node scalars and filters are packed as (state gate, edge gate, scalar).
// Outputs and their adjoints are (scalar, vector_x, vector_y, vector_z).
// A non-null bar selects the transpose. Null gradient pointers skip work.
extern "C" cudaError_t curator_painn_cuda(
    cudaStream_t stream, int nodes, int edges, int width, int index_bytes,
    const float* s, const float* v, const float* w, const float* u, const void* ij,
    float* out, const float* bar, float* ds, float* dv, float* dw, float* du);
