// Exact row grouping without sorting. The table holds immutable input row
// numbers, never a pointer to a partially published key or compact rank.
#include "compact.h"
#include <type_traits>

namespace {
constexpr int threads = 128;
constexpr int items = 4;

__device__ __forceinline__ unsigned mix(unsigned x) {
    x ^= x >> 16;
    x *= 0x85ebca6bu;
    x ^= x >> 13;
    x *= 0xc2b2ae35u;
    return x ^ (x >> 16);
}

template<int Width>
__global__ void insert(const unsigned* rows, int n, unsigned words, int capacity,
                       int* slots, unsigned mask, int* count, int* reps, int* ids) {
    // One contiguous group per row. Retain up to four words per lane
    // while probing. Arbitrarily wide rows stream their remaining words.
    const unsigned row = blockIdx.x*(threads/Width) + threadIdx.x/Width;
    const unsigned live = __ballot_sync(~0u, row < n);
    if (row >= n) return;
    const unsigned lane = threadIdx.x % Width;
    const unsigned group = (~0u >> (32-Width)) << (threadIdx.x & (32-Width));
    const unsigned* key = rows + size_t(row)*words;
    unsigned cache[items], h = 0;
    #pragma unroll
    for (int k = 0; k < items; ++k) {
        const unsigned j = lane + k*Width;
        cache[k] = j < words ? key[j] : 0;
        h += mix(cache[k] ^ (0x9e3779b9u*j));
    }
    if constexpr (Width == 32) {
        for (unsigned j = lane + items*Width; j < words; j += Width)
            h += mix(key[j] ^ (0x9e3779b9u*j));
    }
    #pragma unroll
    for (int offset = Width/2; offset; offset /= 2)
        h += __shfl_down_sync(live, h, offset, Width);

    // Only the first lane owns the hash. A slot changes once from empty
    // to row+1. Equal rows follow the same probe sequence, and a collision
    // advances only after an exact, whole-row comparison, including NaN
    // payloads and the sign bit of zero. The odd stride visits every slot.
    const unsigned stride = (h >> 16) | 1u;
    int owner = int(row);
    unsigned pending = live;
    // Keep votes warp-wide, including groups that are already done. A
    // group retries only when one of its own words differs from the key.
    while (pending) {
        const bool probe = pending & group;
        int previous = 0;
        if (probe && !lane) previous = atomicCAS(slots + (h & mask), 0, int(row)+1);
        previous = __shfl_sync(live, previous, 0, Width);
        unsigned different = 0;
        if (probe) owner = previous ? previous-1 : int(row);
        if (previous) {
            const auto* candidate = rows + size_t(previous-1)*words;
            #pragma unroll
            for (int k = 0; k < items; ++k) {
                const unsigned j = lane + k*Width;
                if (j < words) different |= cache[k] ^ candidate[j];
            }
            if constexpr (Width == 32) {
                for (unsigned j = lane + items*Width; j < words; j += Width)
                    different |= key[j] ^ candidate[j];
            }
        }
        pending = __ballot_sync(live, different);
        h += stride;
    }

    // Reserve compact ranks once per warp. Losers temporarily store the
    // bitwise complement of the winning row. They never wait for its block.
    const unsigned won = __ballot_sync(live, !lane && owner == row);
    if (!lane) {
        if (owner == row) {
            const int leader = __ffs(won)-1;
            const int tid = threadIdx.x % 32;
            int start = tid == leader ? atomicAdd(count, __popc(won)) : 0;
            start = __shfl_sync(won, start, leader);
            const int rank = start + __popc(won & ((1u << tid)-1));
            if (rank < capacity) reps[rank] = int(row);
            ids[row] = rank < capacity ? rank : 0;
        } else {
            ids[row] = ~owner;
        }
    }
}

__global__ void resolve(int n, int capacity, const int* count, int* reps, int* ids, bool* fits) {
    const unsigned i = blockIdx.x*threads + threadIdx.x;
    // Owners already hold permanent, bounded ranks, so no thread ever
    // reads another thread's in-flight write during this second pass.
    if (i < n) {
        const int id = ids[i];
        if (id < 0) ids[i] = ids[~id];
    }
    if (i < capacity && i >= *count) reps[i] = 0;
    if (!i) *fits = *count <= capacity;
}
}  // namespace

extern "C" cudaError_t curator_mace_compact(
        cudaStream_t stream, int n, int words, int capacity, const void* rows,
        int* representatives, int* indices, bool* fits, int* scratch, int64_t scratch_size) {
    if (!fits || n < 0 || words <= 0 || capacity < 0 || ((n == 0) != (capacity == 0)))
        return cudaErrorInvalidValue;
    if (!n) return cudaMemsetAsync(fits, 1, sizeof(bool), stream);
    if (!rows || !representatives || !indices || !scratch ||
        scratch_size <= n || scratch_size > (int64_t{1} << 32) + 1)
        return cudaErrorInvalidValue;
    const int64_t slots = scratch_size-1;
    if (slots & (slots-1)) return cudaErrorInvalidValue;
    auto err = cudaMemsetAsync(scratch, 0, scratch_size*sizeof(int), stream);
    if (err != cudaSuccess) return err;
    auto launch = [&](auto lanes) {
        constexpr int width = decltype(lanes)::value;
        const int blocks = 1 + (n-1)/(threads/width);
        insert<width><<<blocks, threads, 0, stream>>>(
            static_cast<const unsigned*>(rows), n, words, capacity, scratch, unsigned(slots-1),
            scratch + slots, representatives, indices);
    };
    if (words <= 4*items) launch(std::integral_constant<int,4>{});
    else if (words <= 8*items) launch(std::integral_constant<int,8>{});
    else if (words <= 16*items) launch(std::integral_constant<int,16>{});
    else launch(std::integral_constant<int,32>{});
    if (auto status = cudaGetLastError(); status != cudaSuccess) return status;
    const int extent = n > capacity ? n : capacity;
    resolve<<<1+(extent-1)/threads, threads, 0, stream>>>(
        n, capacity, scratch + slots, representatives, indices, fits);
    return cudaGetLastError();
}
