// Fuse each message into the receiver. The transpose reduces onto the
// sender instead. Neither path needs an edge order or a padded adjacency.
#include "messages.h"
#include <climits>
#include <cstdint>
#include <initializer_list>

namespace {
template<typename I, bool transpose>
__global__ void messages(int n, int f, const float* s, const float* v, const float* w,
                         const float* u, const I* ij, float* out, const float* bar,
                         float* ds, float* dv, float* dw, float* du) {
    const int edge = blockIdx.x, t = threadIdx.x;
    const I row = ij[2*edge], col = ij[2*edge + 1];
    const bool valid = row >= 0 && row < n && col >= 0 && col < n;
    float unit[3] = {};
    if (t < f) {
        const int weight = edge * (3*f) + t;
        if (valid) {
            const int node = int(col) * (3*f) + t, dest = int(row) * (4*f) + t;
            const float state_gate = s[node] * w[weight];
            const float edge_gate = s[node + f] * w[weight + f];
            if constexpr (!transpose) {
                atomicAdd(out + dest, s[node + 2*f] * w[weight + 2*f]);
                #pragma unroll
                for (int k = 0; k < 3; ++k)
                    atomicAdd(out + dest + (k+1)*f,
                              state_gate * v[node + k*f] + edge_gate * u[3*edge + k]);
            } else {
                float state_grad = 0, edge_grad = 0;
                #pragma unroll
                for (int k = 0; k < 3; ++k) {
                    const float g = bar[dest + (k+1)*f];
                    state_grad += g * v[node + k*f];
                    edge_grad += g * u[3*edge + k];
                    if (dv) atomicAdd(dv + node + k*f, g * state_gate);
                    unit[k] = g * edge_gate;
                }
                if (ds) {
                    atomicAdd(ds + node, state_grad * w[weight]);
                    atomicAdd(ds + node + f, edge_grad * w[weight + f]);
                    atomicAdd(ds + node + 2*f, bar[dest] * w[weight + 2*f]);
                }
                if (dw) {
                    dw[weight] = state_grad * s[node];
                    dw[weight + f] = edge_grad * s[node + f];
                    dw[weight + 2*f] = bar[dest] * s[node + 2*f];
                }
            }
        } else if (transpose && dw) {
            dw[weight] = dw[weight + f] = dw[weight + 2*f] = 0;
        }
    }
    if (!transpose || !du) return;
    // Inactive lanes contribute zeros. One block owns all derivatives of
    // the same direction, including partial warps and repeated endpoints.
    __shared__ float partial[8][3];
    #pragma unroll
    for (int k = 0; k < 3; ++k) {
        #pragma unroll
        for (int stride = 16; stride; stride >>= 1)
            unit[k] += __shfl_down_sync(0xffffffff, unit[k], stride);
        if (!(t % 32)) partial[t / 32][k] = unit[k];
    }
    __syncthreads();
    if (t < 3) {
        float result = 0;
        for (int i = 0; i < blockDim.x / 32; ++i) result += partial[i][t];
        du[3*edge + t] = result;
    }
}

template<typename I>
cudaError_t launch(cudaStream_t stream, int n, int e, int f, const float* s, const float* v,
                   const float* w, const float* u, const I* ij, float* out, const float* bar,
                   float* ds, float* dv, float* dw, float* du) {
    const int threads = (f + 31) / 32 * 32;
    if (bar) {
        for (float* g : {ds, dv}) {
            if (!g) continue;
            auto error = cudaMemsetAsync(g, 0, 3*n*f*sizeof(float), stream);
            if (error != cudaSuccess) return error;
        }
        messages<I,true><<<e, threads, 0, stream>>>(n,f,s,v,w,u,ij,nullptr,bar,ds,dv,dw,du);
    } else {
        auto error = cudaMemsetAsync(out, 0, 4*n*f*sizeof(float), stream);
        if (error != cudaSuccess) return error;
        messages<I,false><<<e, threads, 0, stream>>>(n,f,s,v,w,u,ij,out,nullptr,nullptr,nullptr,nullptr,nullptr);
    }
    return cudaGetLastError();
}
}  // namespace

extern "C" cudaError_t curator_painn_cuda(
    cudaStream_t stream, int n, int e, int f, int bytes,
    const float* s, const float* v, const float* w, const float* u, const void* ij,
    float* out, const float* bar, float* ds, float* dv, float* dw, float* du) {
    if (f < 1 || f > 256 || n < 1 || e < 1 || n > INT_MAX / (4*f) || e > INT_MAX / (3*f) ||
        !s || !v || !w || !u || !ij || ((out == nullptr) == (bar == nullptr))) return cudaErrorInvalidValue;
    if (bytes == 4) return launch(stream,n,e,f,s,v,w,u,static_cast<const int32_t*>(ij),out,bar,ds,dv,dw,du);
    if (bytes == 8) return launch(stream,n,e,f,s,v,w,u,static_cast<const int64_t*>(ij),out,bar,ds,dv,dw,du);
    return cudaErrorInvalidValue;
}
