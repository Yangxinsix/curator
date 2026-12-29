// Single-pass, multi-radius cell list. All dynamic sizes, from bin occupancy
// through image folding, stay on the caller's stream. No device allocation.
#include "neighbor_cuda.h"

#include <cuda/atomic>
#include <cuda_runtime.h>
#include <math_constants.h>

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>

namespace {

constexpr int threads = 256;
constexpr int warp = 32;
constexpr int search_threads = 64;
constexpr unsigned full = 0xffffffff;
constexpr int max_grid = 65535;
constexpr double cutoff_slack = 1e-12;
constexpr double coincident2 = 1e-24;

int blocks(int64_t n, int width = threads) {
    return static_cast<int>(std::clamp<int64_t>((n + width - 1) / width, 1, max_grid));
}

struct Plan {
    double3 basis[3], dual[3];
    double inv_bin, min_height;
    int3 half_span, lo, hi;
    int images, status;
};

struct Grid {
    Plan *plan;
    double3 *wrapped;
    longlong3 *images;
    int3 *keys;
    int *start;
    int *cursor;
    double4 *members;
    int buckets;
};

struct Nearest {
    double distance;
    int next;
    bool reverse;
};

struct Row {
    int lock, size, first;
};

struct Output {
    int2 *edges;
    int3 *shifts;
    double *distances;
};

struct View {
    Output output;
    double radius2;
    int *counts;
    int capacity;
    bool directed, include_coincident;
    int cap;
    Row *rows;
    Nearest *nearest;
};

struct Work {
    View view;
    int *cursor;
    int *table;
    unsigned slots;
};

struct Workspace {
    char *base;
    size_t used = 0;

    template<class T> T *take(size_t count = 1) {
        const size_t aligned = (used + 15) & ~size_t(15);
        used = aligned + sizeof(T) * count;
        return base ? reinterpret_cast<T *>(base + aligned) : nullptr;
    }

    Grid grid(int n) {
        const int buckets = 2 * n + 1;
        return {take<Plan>(), take<double3>(n), take<longlong3>(n), take<int3>(n),
                take<int>(size_t(buckets) + 1), take<int>(buckets), take<double4>(n), buckets};
    }

    Work work(int n, const CuratorNeighborRequest &r) {
        const auto e = r.capacity;
        Work w{};
        auto &v = w.view;
        v.radius2 = r.strict_cutoff ? std::nextafter(r.cutoff * r.cutoff, -INFINITY)
                                    : r.cutoff * r.cutoff + cutoff_slack;
        v.counts = r.counts;
        v.capacity = e;
        v.directed = r.directed;
        v.include_coincident = r.include_coincident;
        v.cap = r.max_neighbors;
        v.output = {reinterpret_cast<int2 *>(r.edges), reinterpret_cast<int3 *>(r.shifts),
                    r.return_distances ? r.distances : nullptr};
        if (r.csr) {
            v.output = {take<int2>(e), take<int3>(e), r.return_distances ? take<double>(e) : nullptr};
            w.cursor = take<int>(n);
        }
        if (v.cap) {
            v.rows = take<Row>(n);
            v.nearest = take<Nearest>(e);
        }
        if (r.group_images) {
            // At most n(n+1)/2 endpoint groups no matter how many images.
            const auto upper = std::min<int64_t>(e, int64_t(n) * (n + 1) / 2);
            w.slots = static_cast<unsigned>(2 * upper + 1);
            w.table = take<int>(w.slots);
        }
        return w;
    }
};

__device__ double3 plus(double3 a, double3 b) {
    return make_double3(a.x + b.x, a.y + b.y, a.z + b.z);
}

__device__ double3 minus(double3 a, double3 b) {
    return make_double3(a.x - b.x, a.y - b.y, a.z - b.z);
}

__device__ double3 scaled(double3 a, double s) {
    return make_double3(a.x * s, a.y * s, a.z * s);
}

__device__ double dot(double3 a, double3 b) {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}

__device__ double3 cross(double3 a, double3 b) {
    return make_double3(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z,
                        a.x * b.y - a.y * b.x);
}

__device__ int3 opposite(int3 s) {
    return make_int3(-s.x, -s.y, -s.z);
}

__device__ bool finite_vec(double3 r) {
    return isfinite(r.x) && isfinite(r.y) && isfinite(r.z);
}

template<class V>
__device__ double3 translate(V s, const double3 *cell) {
    return plus(plus(scaled(cell[0], s.x), scaled(cell[1], s.y)), scaled(cell[2], s.z));
}

template<class T>
__device__ double3 load(const T *p, int index) {
    p += size_t(index) * 3;
    return make_double3(p[0], p[1], p[2]);
}

// Reciprocal rows of the periodic subspace. For a slab/wire no dummy axis,
// inversion of a singular 3x3 matrix, or host-side ASE preprocessing is needed.
template<class T>
__global__ void configure(Grid g, const T *cell, int pbc, double cutoff, int *first, int *second) {
    // Reset the histogram and the inline views alongside the scalar geometry
    // setup. No separate stream operations are needed for these counters.
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    for (int64_t k = tid; k < g.buckets; k += int64_t(gridDim.x) * blockDim.x) g.start[k] = 0;
    if (tid < 3) {
        if (first) first[tid] = 0;
        if (second) second[tid] = 0;
    }
    if (tid) return;
    auto *p = g.plan;
    p->status = CURATOR_NEIGHBOR_GEOMETRY;
    const double radius = sqrt(cutoff * cutoff + cutoff_slack);
    // Keep the cell width strictly above the tolerance-expanded radius.
    p->inv_bin = 1.0 / (radius * (1.0 + 1e-12));
    p->min_height = CUDART_INF;
    p->images = 0;
    p->lo = make_int3(INT_MAX, INT_MAX, INT_MAX);
    p->hi = make_int3(INT_MIN, INT_MIN, INT_MIN);
    int active[3], axes = 0;
    for (int k = 0; k < 3; ++k) {
        p->basis[k] = p->dual[k] = make_double3(0., 0., 0.);
        if (pbc & (1 << k)) {
            active[axes++] = k;
            p->basis[k] = load(cell, k);
            if (!finite_vec(p->basis[k])) return;
        }
    }
    if (axes == 3) {
        const double3 a = p->basis[0], b = p->basis[1], c = p->basis[2];
        const double det = dot(a, cross(b, c));
        if (!isfinite(det) || fabs(det) <= 1e-14) return;
        for (int k = 0; k < 3; ++k) {
            const auto face = cross(p->basis[(k + 1) % 3], p->basis[(k + 2) % 3]);
            p->dual[k] = make_double3(face.x / det, face.y / det, face.z / det);
        }
    } else if (axes == 2) {
        const int i = active[0], j = active[1];
        const double3 a = p->basis[i], b = p->basis[j], normal = cross(a, b);
        const double nsq = dot(normal, normal);
        if (!isfinite(nsq) || nsq <= 1e-28) return;
        p->dual[i] = scaled(cross(b, normal), 1.0 / nsq);
        p->dual[j] = scaled(cross(normal, a), 1.0 / nsq);
    } else if (axes == 1) {
        const int i = active[0];
        const double3 a = p->basis[i];
        const double nsq = dot(a, a);
        if (!isfinite(nsq) || nsq <= 1e-28) return;
        p->dual[i] = scaled(a, 1.0 / nsq);
    }
    int extent[3] = {};
    for (int a = 0; a < axes; ++a) {
        const int k = active[a];
        const double height = 1.0 / sqrt(dot(p->dual[k], p->dual[k]));
        if (!isfinite(height) || !(height > 1e-14)) return;
        p->min_height = fmin(height, p->min_height);
        const double limit = ceil(radius / height);
        if (limit > 127) {
            p->status = CURATOR_NEIGHBOR_RANGE;
            return;
        }
        extent[k] = max(1, static_cast<int>(limit));
    }
    p->half_span = make_int3(extent[0], extent[1], extent[2]);
    p->images = ((2 * extent[0] + 1) * (2 * extent[1] + 1) * (2 * extent[2] + 1) + 1) / 2;
    p->status = 0;
}

__device__ int3 bin_key(double3 r, double scale) {
    return make_int3(__double2int_rd(r.x * scale), __double2int_rd(r.y * scale),
                     __double2int_rd(r.z * scale));
}

template<class T>
__global__ void wrap_atoms(Grid g, const T *positions, int n) {
    const auto p = g.plan;
    if (p->images == 0) return;
    for (int64_t id = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; id < n;
         id += int64_t(blockDim.x) * gridDim.x) {
        const auto xyz = load(positions, id);
        const double3 f = make_double3(dot(xyz, p->dual[0]), dot(xyz, p->dual[1]), dot(xyz, p->dual[2]));
        if (!finite_vec(xyz)) {
            atomicOr(&p->status, CURATOR_NEIGHBOR_GEOMETRY);
            continue;
        }
        if (!(fabs(f.x) <= 0x1p52 && fabs(f.y) <= 0x1p52 && fabs(f.z) <= 0x1p52)) {
            atomicOr(&p->status, CURATOR_NEIGHBOR_RANGE);
            continue;
        }
        const auto image = make_longlong3(__double2ll_rd(f.x), __double2ll_rd(f.y),
                                          __double2ll_rd(f.z));
        const auto r = minus(xyz, translate(image, p->basis));
        const auto key = bin_key(r, p->inv_bin);
        if (key.x <= INT_MIN + 3 || key.y <= INT_MIN + 3 || key.z <= INT_MIN + 3 ||
            key.x >= INT_MAX - 3 || key.y >= INT_MAX - 3 || key.z >= INT_MAX - 3 || !finite_vec(r)) {
            atomicOr(&p->status, CURATOR_NEIGHBOR_RANGE);
            continue;
        }
        g.images[id] = image;
        g.wrapped[id] = r;
        g.keys[id] = key;
        atomicMin(&p->lo.x, key.x);
        atomicMin(&p->lo.y, key.y);
        atomicMin(&p->lo.z, key.z);
        atomicMax(&p->hi.x, key.x);
        atomicMax(&p->hi.y, key.y);
        atomicMax(&p->hi.z, key.z);
    }
}

// Ordinary condensed systems use directly addressed Cartesian cells. Sparse
// ones use the same histogram with bounded-size buckets and exact key checks.
struct Bins {
    int3 lo, hi;
    unsigned ny, nz, size;
    bool sparse;

    __device__ explicit Bins(Grid g) : lo(g.plan->lo), hi(g.plan->hi) {
        const unsigned nx = unsigned(hi.x) - unsigned(lo.x) + 1;
        ny = unsigned(hi.y) - unsigned(lo.y) + 1;
        nz = unsigned(hi.z) - unsigned(lo.z) + 1;
        const uint64_t xy = uint64_t(nx) * ny;
        sparse = xy > unsigned(g.buckets) || xy * nz > unsigned(g.buckets);
        size = sparse ? unsigned(g.buckets) : unsigned(xy * nz);
    }

    __device__ unsigned bucket(int3 key) const {
        if (!sparse) {
            return ((key.x - lo.x) * ny + (key.y - lo.y)) * nz + key.z - lo.z;
        }
        unsigned h = unsigned(key.x) * 73856093u ^ unsigned(key.y) * 19349663u ^
                     unsigned(key.z) * 83492791u;
        h ^= h >> 16;
        h *= 0x7feb352du;
        h ^= h >> 15;
        return __umulhi(h, size);
    }
};

__global__ void histogram(Grid g, int n) {
    if (g.plan->status) return;
    const Bins bins(g);
    for (int64_t id = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; id < n;
         id += int64_t(blockDim.x) * gridDim.x) {
        const unsigned h = bins.bucket(g.keys[id]);
        atomicAdd(g.start + h, 1);
    }
}

// An in-place exclusive scan over cells or atom rows, never over the entire
// edge array. In a dense system only a few hundred bins need scanning.
__global__ void prefix(const Plan *p, Grid grid, int *offsets, int *cursor, int rows) {
    if (p->status) return;
    if (rows < 0) rows = Bins(grid).size;
    __shared__ int sums[threads / warp];
    const int lane = threadIdx.x % warp, w = threadIdx.x / warp;
    int carry = 0;
    for (int64_t base = 0; base < rows; base += threads) {
        const int64_t row = base + threadIdx.x;
        const int count = row < rows ? offsets[row] : 0;
        int total = count;
        #pragma unroll
        for (int d = 1; d < warp; d *= 2) {
            const int left = __shfl_up_sync(full, total, d);
            if (lane >= d) total += left;
        }
        if (lane == warp - 1) sums[w] = total;
        __syncthreads();
        if (!w) {
            int partial = lane < threads / warp ? sums[lane] : 0;
            #pragma unroll
            for (int d = 1; d < threads / warp; d *= 2) {
                const int left = __shfl_up_sync(full, partial, d);
                if (lane >= d) partial += left;
            }
            if (lane < threads / warp) sums[lane] = partial;
        }
        __syncthreads();
        if (row < rows) {
            const int start = carry + (w ? sums[w - 1] : 0) + total - count;
            offsets[row] = cursor[row] = start;
        }
        carry += sums[threads / warp - 1];
        __syncthreads();
    }
    if (!threadIdx.x) offsets[rows] = carry;
}

__global__ void pack_bins(Grid g, int n) {
    if (g.plan->status) return;
    const Bins bins(g);
    for (int64_t id = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; id < n;
         id += int64_t(blockDim.x) * gridDim.x) {
        const unsigned h = bins.bucket(g.keys[id]);
        const auto r = g.wrapped[id];
        const int slot = atomicAdd(g.cursor + h, 1);
        g.members[slot] = make_double4(r.x, r.y, r.z, double(id));
    }
}

__device__ void write(Output out, int slot, int2 pair, int3 shift, double distance) {
    out.edges[slot] = pair;
    out.shifts[slot] = shift;
    if (out.distances) out.distances[slot] = distance;
}

// Reserve one contiguous run per warp. The count continues past capacity,
// allowing an exact-size retry without ever storing a truncated valid graph.
__device__ unsigned reserve(View v, unsigned increment) {
    const auto old = atomicAdd(reinterpret_cast<unsigned *>(v.counts), increment);
    if (old > unsigned(INT_MAX) - increment) {
        atomicOr(v.counts + 2, CURATOR_NEIGHBOR_RANGE);
    } else if (old + increment > unsigned(v.capacity)) {
        atomicOr(v.counts + 2, CURATOR_NEIGHBOR_OVERFLOW);
    }
    return old;
}

// Stable cap ties are defined by the original, pre-canonical half record,
// with forward entries preceding reverse entries. No ordering of other edges
// is required. The cap path keeps at most K winners per center.
struct Choice {
    int2 pair;
    int3 shift;
    double rank;
    bool reverse;
};

__device__ bool better(Choice a, Choice b) {
    if (a.rank != b.rank) return a.rank < b.rank;
    if (a.reverse != b.reverse) return a.reverse < b.reverse;
    // These candidates share a center, so only the neighbor can differ.
    if (a.pair.y != b.pair.y) return a.pair.y < b.pair.y;
    const auto x = a.reverse ? opposite(a.shift) : a.shift;
    const auto y = b.reverse ? opposite(b.shift) : b.shift;
    if (x.x != y.x) return x.x < y.x;
    if (x.y != y.y) return x.y < y.y;
    return x.z < y.z;
}

__device__ Choice existing(const View &v, int slot) {
    const auto choice = v.nearest[slot];
    return {v.output.edges[slot], v.output.shifts[slot], choice.distance, choice.reverse};
}

__device__ void insert_choice(View v, Row &row, Choice candidate, double distance) {
    int slot;
    if (row.size < v.cap) {
        const unsigned index = reserve(v, 1);
        ++row.size;
        if (index >= unsigned(v.capacity)) return;
        slot = static_cast<int>(index);
        v.nearest[slot].next = row.first;
        row.first = slot + 1;
    } else {
        // A too-small output is invalid already. Track row sizes anyway so
        // counts[0] remains exact, including when input degrees exceed K.
        if (!row.first) return;
        slot = row.first - 1;
        for (int j = v.nearest[slot].next; j; j = v.nearest[j - 1].next) {
            if (better(existing(v, slot), existing(v, j - 1))) slot = j - 1;
        }
        if (!better(candidate, existing(v, slot))) return;
    }
    v.nearest[slot].distance = candidate.rank;
    v.nearest[slot].reverse = candidate.reverse;
    write(v.output, slot, candidate.pair, candidate.shift, distance);
}

__device__ void offer(View v, bool active, Choice candidate, double distance) {
    // Never spin while another lane holds the same lock. Threads that won a
    // row release it before the warp retries. This path is only used with an
    // explicit physical neighbor cap, never for unconstrained radius graphs.
    while (__any_sync(full, active)) {
        if (active) {
            auto &row = v.rows[candidate.pair.x];
            cuda::atomic_ref<int, cuda::thread_scope_device> lock(row.lock);
            int expected = 0;
            if (lock.compare_exchange_strong(expected, 1, cuda::memory_order_acquire,
                                              cuda::memory_order_relaxed)) {
                insert_choice(v, row, candidate, distance);
                active = false;
                lock.store(0, cuda::memory_order_release);
            }
        }
    }
}

__device__ void emit(View v, unsigned ballot, int i, int j, int3 shift, double distance) {
    const int lane = threadIdx.x % warp;
    const unsigned width = 1u + unsigned(v.directed);
    unsigned base = 0;
    if (!lane) base = reserve(v, __popc(ballot) * width);
    base = __shfl_sync(full, base, 0);
    // An invalid, extremely dense graph can exceed even the uint32 counter.
    // Check before adding the lane offset so it cannot wrap into the output.
    if (base >= unsigned(v.capacity)) return;
    if ((ballot >> lane) & 1u) {
        const auto slot = base + width * __popc(ballot & ((1u << lane) - 1));
        if (slot + width > unsigned(v.capacity)) return;
        if (v.directed) {
            write(v.output, slot, make_int2(i, j), shift, distance);
            write(v.output, slot + 1, make_int2(j, i), opposite(shift), distance);
        } else {
            write(v.output, slot, make_int2(min(i, j), max(i, j)),
                  i <= j ? shift : opposite(shift), distance);
        }
    }
}

template<class T>
__device__ double cap_distance(const T *pos, int i, int j, int3 shift, const double3 *cell) {
    // The cap contract uses the original-coordinate vector rounded to the
    // input precision. It can differ by one ulp from the wrapped search vector.
    const auto r = plus(minus(load(pos, j), load(pos, i)), translate(shift, cell));
    const T x = r.x, y = r.y, z = r.z;
    if constexpr (sizeof(T) == sizeof(float)) return sqrtf(x*x + y*y + z*z);
    return sqrt(x*x + y*y + z*z);
}

struct Requests {
    View first, second; // Bypass descriptor uploads for the common 1-2 views.
    View *extra;
    int count;
};

__global__ void set_view(View *dst, View v) {
    *dst = v;
    v.counts[0] = v.counts[1] = v.counts[2] = 0;
}

__device__ int3 image_offset(int id, int3 half_span) {
    // Linear enumeration starts at (0,0,0) and includes exactly one member
    // of every nontrivial translation and its negative.
    const int ny = 2 * half_span.y + 1, nz = 2 * half_span.z + 1;
    const int z = (id + half_span.z) % nz - half_span.z;
    const int a = (id + half_span.z) / nz + half_span.y;
    return make_int3(a / ny, a % ny - half_span.y, z);
}

__device__ bool same_key(int3 a, int3 b) {
    return a.x == b.x && a.y == b.y && a.z == b.z;
}

// Two warp-sized pages fit a full incoming ballot and the unflushed
// tail of the previous one. Buffering hits makes reservations and image
// gathers proportional to accepted edges, even for sparsely occupied bins.
struct Hits {
    int atom[2 * warp];
    double squared[2 * warp];
};

template<int Views, bool Capped, class T>
__device__ void publish(Grid g, const T *positions, Requests req, int j, int3 offset,
                        longlong3 image, const Hits &hits, int page, int size) {
    const int lane = threadIdx.x % warp;
    const bool active = lane < size;
    const int i = active ? hits.atom[page + lane] : 0;
    const double rr = active ? hits.squared[page + lane] : CUDART_INF;
    const auto p = g.plan;
    int3 shift{};
    bool overflow = false;
    if (active) {
        const auto origin = g.images[i];
        const long long sx = offset.x + origin.x - image.x;
        const long long sy = offset.y + origin.y - image.y;
        const long long sz = offset.z + origin.z - image.z;
        if (sx < -INT_MAX || sx > INT_MAX || sy < -INT_MAX || sy > INT_MAX ||
            sz < -INT_MAX || sz > INT_MAX) {
            overflow = true;
        } else {
            shift = make_int3(int(sx), int(sy), int(sz));
        }
    }
    const int views = Views == 0 ? req.count : Views;
    double rank = -1;
    for (int a = 0; a < views; ++a) {
        const View v = Views == 0 ? req.extra[a] : (a == 0 ? req.first : req.second);
        const bool match = rr <= v.radius2 && (v.include_coincident || rr > coincident2);
        const unsigned selected = __ballot_sync(full, match);
        if (!selected) continue;
        if (match && overflow) atomicOr(v.counts + 2, CURATOR_NEIGHBOR_RANGE);
        const double distance = v.output.distances ? sqrt(rr) : 0.;
        if constexpr (Capped) {
            if (v.cap) {
                if (match && rank < 0.) rank = cap_distance(positions, i, j, shift, p->basis);
                offer(v, match, {make_int2(i, j), shift, rank, false}, distance);
                offer(v, match, {make_int2(j, i), opposite(shift), rank, true}, distance);
                continue;
            }
        }
        emit(v, selected, i, j, shift, distance);
    }
}

// Each warp owns a shifted site. Contiguous strips of occupied bins are read
// in one traversal by the warp, without expanding the Cartesian candidate
// product. All cutoffs share one membership test per candidate image.
template<int Views, bool Capped, class T>
__global__ void search(Grid g, const T *positions, int n, Requests req, double max2) {
    const auto p = g.plan;
    if (p->status) return;
    const Bins bins(g);
    const int lane = threadIdx.x % warp;
    __shared__ Hits batches[search_threads / warp];
    auto &hits = batches[threadIdx.x / warp];
    const int64_t total = int64_t(n) * p->images;
    for (int64_t job = (int64_t(blockIdx.x) * blockDim.x + threadIdx.x) / warp; job < total;
         job += int64_t(gridDim.x) * (blockDim.x / warp)) {
        const int q = job <= INT_MAX ? int(job) / n : int(job / n);
        const int site = int(job - int64_t(q) * n);
        const auto atom = g.members[site];
        const int j = int(atom.w);
        const auto offset = image_offset(q, p->half_span);
        const auto center = plus(make_double3(atom.x, atom.y, atom.z), translate(offset, p->basis));
        const auto bin = bin_key(center, p->inv_bin);
        if (bin.x < bins.lo.x - 1 || bin.x > bins.hi.x + 1 ||
            bin.y < bins.lo.y - 1 || bin.y > bins.hi.y + 1 ||
            bin.z < bins.lo.z - 1 || bin.z > bins.hi.z + 1) continue;
        const auto image = g.images[j];
        // In the central image, stop at the query's own bin slot. For
        // capped lists keep the historical atom-index orientation for ties.
        const bool half = !Capped && !q;
        const int x0 = max(bin.x - 1, bins.lo.x), x1 = min(bin.x + 1, bins.hi.x);
        const int y0 = max(bin.y - 1, bins.lo.y), y1 = min(bin.y + 1, bins.hi.y);
        const int z0 = max(bin.z - 1, bins.lo.z), z1 = min(bin.z + 1, bins.hi.z);
        // Sparse grids perform one lookup per bin, dense grids one per strip.
        const int dz = bins.sparse ? 1 : z1 - z0 + 1;
        int page = 0, pending = 0;
        for (int x = x0; x <= x1; ++x) for (int y = y0; y <= y1; ++y) {
            if (half && !bins.sparse && (x > bin.x || (x == bin.x && y > bin.y))) continue;
            for (int z = z0; z <= z1; z += dz) {
                const int3 key = make_int3(x, y, z);
                const unsigned b = bins.bucket(key);
                const int end = half ? min(g.start[b + dz], site) : g.start[b + dz];
                for (int base = g.start[b]; base < end; base += warp) {
                    const int k = base + lane;
                    const auto item = k < end ? g.members[k] : make_double4(0., 0., 0., 0.);
                    const int i = int(item.w);
                    bool active = k < end && (!Capped || q || i < j);
                    if (bins.sparse && active) active = same_key(g.keys[i], key);
                    const double3 d = minus(center, make_double3(item.x, item.y, item.z));
                    const double rr = active ? dot(d, d) : CUDART_INF;
                    active = rr <= max2;
                    const unsigned accepted = __ballot_sync(full, active);
                    if (!accepted) continue;
                    const int rank = __popc(accepted & ((1u << lane) - 1));
                    if (active) {
                        const int slot = (page + pending + rank) % (2 * warp);
                        hits.atom[slot] = i;
                        hits.squared[slot] = rr;
                    }
                    pending += __popc(accepted);
                    if (pending >= warp) {
                        __syncwarp();
                        publish<Views, Capped>(g, positions, req, j, offset, image, hits, page, warp);
                        __syncwarp();
                        pending -= warp;
                        page ^= warp;
                    }
                }
            }
        }
        if (pending) {
            __syncwarp();
            publish<Views, Capped>(g, positions, req, j, offset, image, hits, page, pending);
            __syncwarp();
        }
    }
}

__global__ void count_rows(View v, int *rows) {
    if (v.counts[2]) return;
    for (int64_t k = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; k < v.counts[0];
         k += int64_t(blockDim.x) * gridDim.x) {
        atomicAdd(rows + v.output.edges[k].x, 1);
    }
}

__global__ void scatter_rows(View v, int *cursor, Output out) {
    if (v.counts[2]) return;
    for (int64_t k = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; k < v.counts[0];
         k += int64_t(blockDim.x) * gridDim.x) {
        const int2 pair = v.output.edges[k];
        const int slot = atomicAdd(cursor + pair.x, 1);
        write(out, slot, pair, v.output.shifts[k], out.distances ? v.output.distances[k] : 0.);
    }
}

__device__ bool single_image(const Plan *p, const View &v) {
    return p->min_height > 2 * sqrt(v.radius2) * (1. + 1e-12);
}

// If no pair can meet a second image, avoid even touching the hash table.
__global__ void prepare_groups(const Plan *p, View v, int *table, unsigned slots) {
    if (p->status || v.counts[2]) return;
    if (single_image(p, v)) {
        if (!blockIdx.x && !threadIdx.x) v.counts[1] = v.counts[0];
        return;
    }
    for (int64_t k = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; k < slots;
         k += int64_t(blockDim.x) * gridDim.x) table[k] = -1;
}

__device__ void insert_pair(int k, int2 pair, int *table, unsigned slots, const int2 *pairs,
                            int *ids, int2 *unique, int *count, int stride = 0) {
    unsigned key = unsigned(pair.x) * 0x9e3779b9u ^ unsigned(pair.y) * 0x85ebca6bu;
    key ^= key >> 16;
    unsigned h = stride ? unsigned(pair.x) * stride + pair.y : __umulhi(key, slots);
    int old;
    for (;;) {
        // Publish the index of an immutable edge. Other threads can read
        // its key immediately and do not wait for the compact group ID.
        old = atomicCAS(table + h, -1, k);
        if (old == -1 || stride) break;
        const int2 other = pairs[old];
        if (pair.x == other.x && pair.y == other.y) break;
        h = (h + 1 == slots) ? 0 : h + 1;
    }
    if (old == -1) {
        const int group = atomicAdd(count, 1);
        unique[group] = pair;
        ids[k] = group;
    } else {
        ids[k] = -1 - old;
    }
}

__device__ void resolve_pair(int k, int *ids) {
    const int id = ids[k];
    if (id < 0) ids[k] = ids[-1 - id];
}

template<bool Resolve>
__global__ void group_external(int size, int *table, unsigned slots, const int2 *pairs, int *ids,
                               int2 *unique, int *count) {
    for (int64_t k = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; k < size;
         k += int64_t(blockDim.x) * gridDim.x) {
        if constexpr (Resolve) {
            resolve_pair(k, ids);
        } else {
            insert_pair(k, pairs[k], table, slots, pairs, ids, unique, count);
        }
    }
}

__global__ void group_images(const Plan *p, View v, int *table, unsigned slots, int stride,
                             const int2 *pairs, int *ids, int2 *unique) {
    if (p->status || v.counts[2]) return;
    const bool direct = single_image(p, v);
    for (int64_t k = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; k < v.counts[0];
         k += int64_t(blockDim.x) * gridDim.x) {
        const int2 pair = pairs[k];
        if (direct) {
            ids[k] = int(k);
            unique[k] = pair;
            continue;
        }
        insert_pair(k, pair, table, slots, pairs, ids, unique, v.counts + 1, stride);
    }
}

// Resolve references to the winning thread, propagate geometry errors and
// initialize every padded row. The dummy atom n is outside the real graph.
__global__ void finish(const Plan *p, View v, Output out, int *ids, int2 *unique, int n) {
    if (p->status) {
        if (!blockIdx.x && !threadIdx.x) atomicOr(v.counts + 2, p->status);
        return;
    }
    if (v.counts[2]) return;
    const int edges = v.counts[0];
    const int groups = v.counts[1];
    const bool resolve = ids && groups != edges;
    const int start = resolve ? 0 : edges;
    for (int64_t k = int64_t(start) + int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
         k < v.capacity; k += int64_t(blockDim.x) * gridDim.x) {
        if (k >= edges) {
            write(out, k, make_int2(n, n), make_int3(0, 0, 0), 0.);
            if (ids) ids[k] = 0;
        } else if (resolve) {
            resolve_pair(k, ids);
        }
        if (unique && k >= groups) unique[k] = make_int2(n, n);
    }
}

bool valid_request(const CuratorNeighborRequest &r) {
    return std::isfinite(r.cutoff) && r.cutoff > 0 && std::isfinite(r.cutoff * r.cutoff) &&
           r.capacity >= 0 && !(r.directed && r.group_images) &&
           r.max_neighbors >= 0 && (r.directed || !r.max_neighbors);
}

bool valid_outputs(const CuratorNeighborRequest &r) {
    if (!r.counts || (r.csr && !r.row_ptr)) return false;
    if (!r.capacity) return true;
    return r.edges && r.shifts && (!r.return_distances || r.distances) &&
           (!r.group_images || (r.pair_id && r.unique));
}

#define TRY_CUDA(expr) do { const auto err = (expr); if (err != cudaSuccess) return err; } while (0)

template<int Views, class T>
void launch_search(cudaStream_t stream, Grid grid, const T *xyz, int n, int pbc,
                   Requests req, double max2, bool capped) {
    if (!n) return;
    const int initial_images = (pbc == 7 ? 14 : (pbc ? 5 : 1));
    const int work = blocks(int64_t(initial_images) * n * warp, search_threads);
    if (capped) {
        search<Views, true><<<work, search_threads, 0, stream>>>(grid, xyz, n, req, max2);
    } else {
        search<Views, false><<<work, search_threads, 0, stream>>>(grid, xyz, n, req, max2);
    }
}

template<class T>
cudaError_t build(cudaStream_t stream, int n, const T *xyz, const void *cell, int cell_dtype, int pbc,
                  int count, const CuratorNeighborRequest *r, Workspace storage) {
    Grid g = storage.grid(n);
    Requests pack{};
    if (count > 2) pack.extra = storage.take<View>(count);
    pack.count = count;
    const auto views_begin = storage;
    bool capped = false;
    double cutoff = 0.;
    for (int i = 0; i < count; ++i) {
        auto v = storage.work(n, r[i]).view;
        if (count > 2) {
            set_view<<<1, 1, 0, stream>>>(pack.extra + i, v);
        } else if (i) {
            pack.second = v;
        } else {
            pack.first = v;
        }
        cutoff = std::max(cutoff, r[i].cutoff);
        if (v.cap) {
            capped = true;
            TRY_CUDA(cudaMemsetAsync(v.rows, 0, n * sizeof(Row), stream));
        }
    }

    if (cell_dtype == 64)
        configure<<<blocks(g.buckets), threads, 0, stream>>>(
            g, static_cast<const double *>(cell), pbc, cutoff, pack.first.counts, pack.second.counts);
    else
        configure<<<blocks(g.buckets), threads, 0, stream>>>(
            g, static_cast<const float *>(cell), pbc, cutoff, pack.first.counts, pack.second.counts);
    wrap_atoms<<<blocks(n), threads, 0, stream>>>(g, xyz, n);
    if (n) {
        histogram<<<blocks(n), threads, 0, stream>>>(g, n);
        prefix<<<1, threads, 0, stream>>>(g.plan, g, g.start, g.cursor, -1);
        pack_bins<<<blocks(n), threads, 0, stream>>>(g, n);
        const double max2 = cutoff * cutoff + cutoff_slack;
        if (count == 1) launch_search<1>(stream, g, xyz, n, pbc, pack, max2, capped);
        else if (count == 2) launch_search<2>(stream, g, xyz, n, pbc, pack, max2, capped);
        else launch_search<0>(stream, g, xyz, n, pbc, pack, max2, capped);
    }
    TRY_CUDA(cudaGetLastError());

    storage = views_begin;
    for (int i = 0; i < count; ++i) {
        const auto &request = r[i];
        const Work w = storage.work(n, request);
        const auto &v = w.view;
        const int tasks = blocks(v.capacity);
        const Output out{reinterpret_cast<int2 *>(request.edges),
                         reinterpret_cast<int3 *>(request.shifts),
                         request.return_distances ? request.distances : nullptr};
        if (request.csr) {
            auto ptr = request.row_ptr;
            TRY_CUDA(cudaMemsetAsync(ptr, 0, (size_t(n) + 1) * sizeof(int), stream));
            count_rows<<<tasks, threads, 0, stream>>>(v, ptr);
            prefix<<<1, threads, 0, stream>>>(g.plan, g, ptr, w.cursor, n);
            scatter_rows<<<tasks, threads, 0, stream>>>(v, w.cursor, out);
        }
        auto *ids = request.group_images ? request.pair_id : nullptr;
        auto *unique = request.group_images ? reinterpret_cast<int2 *>(request.unique) : nullptr;
        if (request.group_images) {
            prepare_groups<<<blocks(w.slots), threads, 0, stream>>>(g.plan, v, w.table, w.slots);
            // Dense image lists can use a collision-free address within the
            // existing O(capacity) workspace. No extra n-by-n allocation.
            const int stride = uint64_t(n) * n <= w.slots ? n : 0;
            group_images<<<tasks, threads, 0, stream>>>(g.plan, v, w.table, w.slots, stride,
                                                       out.edges, ids, unique);
        }
        finish<<<tasks, threads, 0, stream>>>(g.plan, v, out, ids, unique, n);
    }
    return cudaGetLastError();
}

} // namespace

extern "C" size_t curator_neighbors_workspace(int n, int nrequests,
                                               const CuratorNeighborRequest *requests) {
    if (n < 0 || n > (INT_MAX - 1) / 2 || nrequests <= 0 || !requests) return SIZE_MAX;
    Workspace bytes{nullptr};
    bytes.grid(n);
    if (nrequests > 2) bytes.take<View>(nrequests);
    for (int i = 0; i < nrequests; ++i) {
        if (!valid_request(requests[i])) return SIZE_MAX;
        bytes.work(n, requests[i]);
    }
    return bytes.used;
}

extern "C" cudaError_t curator_neighbors_cuda(cudaStream_t stream, int n, int dtype, int cell_dtype,
                                              const void *positions, const void *cell, int pbc,
                                              int nrequests, const CuratorNeighborRequest *requests,
                                              void *scratch, size_t scratch_bytes) {
    const auto bytes = curator_neighbors_workspace(n, nrequests, requests);
    if ((cell_dtype != 32 && cell_dtype != 64) ||
        bytes == SIZE_MAX || bytes > scratch_bytes || !scratch || (n && !positions) ||
        pbc < 0 || pbc > 7 || (pbc && !cell)) return cudaErrorInvalidValue;
    for (int i = 0; i < nrequests; ++i) {
        if (!valid_outputs(requests[i])) return cudaErrorInvalidValue;
    }
    Workspace storage{static_cast<char *>(scratch)};
    if (dtype == 64) return build(stream, n, static_cast<const double *>(positions),
                                  cell, cell_dtype, pbc, nrequests, requests, storage);
    if (dtype == 32) return build(stream, n, static_cast<const float *>(positions),
                                  cell, cell_dtype, pbc, nrequests, requests, storage);
    return cudaErrorInvalidValue;
}

extern "C" cudaError_t curator_image_groups_cuda(cudaStream_t stream, int size, const int *edges,
                                                 int *ids, int *unique, int *count, int *table) {
    if (size < 0 || !count || (size && (!edges || !ids || !unique || !table))) {
        return cudaErrorInvalidValue;
    }
    TRY_CUDA(cudaMemsetAsync(count, 0, sizeof(int), stream));
    if (!size) return cudaSuccess;
    const auto slots = 2u * unsigned(size) + 1u;
    const auto *pairs = reinterpret_cast<const int2 *>(edges);
    auto *keys = reinterpret_cast<int2 *>(unique);
    TRY_CUDA(cudaMemsetAsync(table, 0xff, size_t(slots) * sizeof(int), stream));
    group_external<false><<<blocks(size), threads, 0, stream>>>(size, table, slots, pairs, ids, keys, count);
    group_external<true><<<blocks(size), threads, 0, stream>>>(size, table, slots, pairs, ids, keys, count);
    return cudaGetLastError();
}
