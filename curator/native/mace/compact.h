#pragma once
#include <cuda_runtime_api.h>
#include <cstdint>

// Words are the raw 32-bit chunks of one contiguous row. Scratch holds
// a power-of-two table of at least n slots and one device-side counter.
extern "C" cudaError_t curator_mace_compact(
    cudaStream_t stream, int n, int words, int capacity, const void* rows,
    int* representatives, int* indices, bool* fits, int* scratch, int64_t scratch_size);
