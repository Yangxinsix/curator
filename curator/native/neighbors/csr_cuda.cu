// Optional CSR for existing device edge arrays. Native search has its own
// fused CSR output and never needs to copy an edge list through this adapter.
#include <cuda_runtime.h>
#include <cstdint>

namespace {
__global__ void scatter_rows(const int64_t* centers, int64_t edges,
                             unsigned long long* cursors, int64_t* order) {
    const int64_t first = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    for (int64_t e = first; e < edges; e += int64_t(gridDim.x) * blockDim.x) {
        order[atomicAdd(cursors + centers[e], 1ULL)] = e;
    }
}
}  // namespace

extern "C" int curator_scatter_rows(const int64_t* centers, int64_t edges,
                                    unsigned long long* cursors, int64_t* order,
                                    cudaStream_t stream) {
    if (edges == 0) return cudaSuccess;
    constexpr int threads = 256;
    const int64_t blocks = (edges + threads - 1) / threads;
    scatter_rows<<<static_cast<unsigned>(blocks), threads, 0, stream>>>(centers, edges, cursors, order);
    return cudaGetLastError();
}
