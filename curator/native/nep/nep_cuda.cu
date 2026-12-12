#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <climits>
#include <type_traits>
#include <vector>

#include "nep_math.h"
#include "nep_cuda.h"

namespace {
using namespace nep;
using at::Tensor;
using Tensors = std::vector<Tensor>;

template <class Index>
struct Graph {
  const Index *offsets, *rows, *centers, *neighbors;
  const int64_t* types;
  const float* diff;
  int atoms, edges;
  // Optional device-side CSR sentinel for a compacted CDESC buffer.
  const Index* active_end = nullptr;
};

template <class T>
struct State {
  T *descriptor, *density, *dd, *drho;
  float *energy, *hidden, *edge_grad, *forces;
};

// One CTA per CSR row. Explicit row IDs are used by the CDESC Kokkos path.
template <class T, class Index>
__global__ void descriptor_kernel(Shape s, Graph<Index> g, Weights w,
                                  Upstream up, State<T> state) {
  const int row = blockIdx.x;
  const int atom = g.rows ? g.rows[row] : row;
  const int size = s.radial + s.angular * s.harmonics;
  extern __shared__ float buffer[];
  T* sums = reinterpret_cast<T*>(buffer);
  for (int i = threadIdx.x; i < size; i += blockDim.x) sums[i] = 0.0f;
  __syncthreads();

  const int end = (row + 1 < g.atoms || g.active_end) ? g.offsets[row + 1] : g.edges;
  for (int start = g.offsets[row]; start < end; start += blockDim.x) {
    const int edge = start + threadIdx.x;
    Geometry<T> e{};
    if (edge < end) {
      const int j = g.neighbors[edge];
      const int pair = g.types[atom] * s.elements + g.types[j];
      e = geometry<T>(g.diff, edge, atom, j, pair, up);
    }
    add_neighbor(s, w, e, sums);
  }
  __syncthreads();

  T* descriptor = state.descriptor + atom * s.features;
  T* density = state.density + atom * s.angular * s.harmonics;
  for (int i = threadIdx.x; i < size; i += blockDim.x) {
    const T x = sums[i] * s.inverse_average;
    if (i < s.radial) descriptor[i] = x;
    else density[i - s.radial] = x;
  }
  __syncthreads();
  for (int c = threadIdx.x; c < s.angular; c += blockDim.x) {
    invariants(s, w.q, c, density + c * s.harmonics, descriptor);
  }
}

template <class T, class Index>
__global__ void readout_kernel(Shape s, Graph<Index> g, Weights w, Upstream up,
                               Gradients grads, State<T> state) {
  const int atom = blockIdx.x * blockDim.x + threadIdx.x;
  if (atom >= g.atoms) return;
  const T* descriptor = state.descriptor + atom * s.features;
  T* dd = state.dd ? state.dd + atom * s.features : nullptr;
  readout(s, w, atom, g.types[atom], descriptor, up, grads, state.energy, state.hidden, dd);
  if (!dd) return;
  for (int c = 0; c < s.angular; ++c) {
    const int offset = (atom * s.angular + c) * s.harmonics;
    pullback(s, w.q, c, state.density + offset, descriptor, dd, state.drho + offset);
  }
}

// CDESC returns only energy and edge derivatives to its consumers. Assign a
// whole warp per local atom and keep hidden activations inside that warp.
// Descriptors are already in atom order, even for permuted input CSR rows.
constexpr int kReadoutWarps = 4;
__global__ void cdesc_readout_kernel(Shape s, Graph<int32_t> g, Weights w, State<float> state) {
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  const int atom = blockIdx.x * kReadoutWarps + warp;
  if (atom >= g.atoms) return;
  __shared__ float hidden[kReadoutWarps][kMaxHidden], delta[kReadoutWarps][kMaxHidden];
  const int output = g.types[atom] * s.hidden;
  const int base = s.typewise ? output : 0;
  const float* descriptor = state.descriptor + atom * s.features;
  for (int i = lane; i < s.hidden; i += 32) {
    const float h = hidden_value(s, w, base + i, output + i, descriptor);
    hidden[warp][i] = h;
    delta[warp][i] = w.output[output + i] * (1.0f - h * h);
  }
  __syncwarp();
  if (lane == 0) {
    // Preserve the scalar readout's accumulation order.
    float energy = w.offset[0];
    for (int i = 0; i < s.hidden; ++i) energy += hidden[warp][i] * w.output[output + i];
    state.energy[atom] = energy;
  }
  float* dd = state.dd + atom * s.features;
  for (int d = lane; d < s.features; d += 32) {
    dd[d] = feature_gradient(s, w, base, d, delta[warp]);
  }
  __syncwarp();
  for (int c = lane; c < s.angular; c += 32) {
    const int offset = (atom * s.angular + c) * s.harmonics;
    pullback(s, w.q, c, state.density + offset, descriptor, dd, state.drho + offset);
  }
}

// Default NEP dimensions. Keep harmonic degree dynamic to avoid unrolling
// the entire Cartesian recurrence into registers.
constexpr int kCdescWidth = 7;
template <int Width = 1, class T, class Index>
__global__ void edge_kernel(Shape s, Graph<Index> g, Weights w, Upstream up,
                            Gradients grads, State<T> state) {
  const int edge = blockIdx.x * blockDim.x + threadIdx.x;
  if (edge >= g.edges) return;
  if constexpr (std::is_same_v<Index, int32_t>) {
    if (g.active_end && edge >= *g.active_end) {
      // An extension caller may inspect the whole gradient, including padding.
      if (state.edge_grad)
        for (int axis = 0; axis < 3; ++axis) state.edge_grad[3 * edge + axis] = 0.f;
      return;
    }
  }
  const int i = g.centers[edge], j = g.neighbors[edge];
  const int pair = g.types[i] * s.elements + g.types[j];
  const auto e = geometry<T>(g.diff, edge, i, j, pair, up);
  if constexpr (Width > 1) {
    s.angular = s.radial_basis = s.angular_basis = Width;
    grads = {};
  }
  float* grad = (Width > 1 || state.edge_grad) ? state.edge_grad + 3 * edge : nullptr;
  edge_backward<Width>(s, w, e, state.dd + i * s.features,
                       state.drho + i * s.angular * s.harmonics, grads, grad);
  if (Width == 1 && state.forces) {
    for (int axis = 0; axis < 3; ++axis) {
      atomicAdd(state.forces + 3 * i + axis, grad[axis]);
      atomicAdd(state.forces + 3 * j + axis, -grad[axis]);
    }
  }
}

float* ptr(const Tensor& tensor) {
  return tensor.numel() ? tensor.data_ptr<float>() : nullptr;
}

template <class T, class Index>
Tensors launch(const Shape& s, Graph<Index> graph, const Tensors& p, const Tensor& diff,
               int total, const Tensors& upstream, bool need_edge) {
  const bool backward = !upstream.empty();
  const bool pull = backward || need_edge;
  const bool forces = need_edge && !backward && !graph.rows;
  const auto opts = diff.options();
  const int n = graph.atoms;
  constexpr int lanes = sizeof(T) / sizeof(float);
  auto descriptor = at::empty({n, s.features * lanes}, opts);
  auto density = at::empty({n, s.angular, s.harmonics * lanes}, opts);
  auto dd = pull ? at::empty_like(descriptor) : at::empty({0}, opts);
  auto drho = pull ? at::empty_like(density) : at::empty({0}, opts);
  auto energy = at::empty({backward ? 0 : n}, opts);
  // The int32 explicit-row specialization is the forward-only CDESC ABI.
  constexpr bool cdesc = std::is_same_v<Index, int32_t>;
  auto hidden = at::empty({backward || cdesc ? 0 : n, s.hidden}, opts);
  auto edge_grad = at::empty({need_edge ? graph.edges : 0, 3}, opts);
  auto force = at::zeros({forces ? total : 0, 3}, opts);
  State<T> state{reinterpret_cast<T*>(ptr(descriptor)), reinterpret_cast<T*>(ptr(density)),
                 reinterpret_cast<T*>(ptr(dd)), reinterpret_cast<T*>(ptr(drho)),
                 ptr(energy), ptr(hidden), ptr(edge_grad), ptr(force)};
  Weights w{ptr(p[0]), ptr(p[1]), ptr(p[2]), ptr(p[3]), ptr(p[4]), ptr(p[5]), ptr(p[6]), ptr(p[7])};
  Upstream up{};
  Gradients grads{};
  Tensors result;
  if (backward) {
    up = {ptr(upstream[0]), ptr(upstream[1]), ptr(upstream[2]), ptr(upstream[3])};
    // Order matches NEP's trainable tensors. The q coefficients are fixed.
    result.push_back(edge_grad);
    for (int i = 0; i < 7; ++i) result.push_back(at::zeros_like(p[i]));
    grads = {ptr(result[1]), ptr(result[2]), ptr(result[3]), ptr(result[4]),
             ptr(result[5]), ptr(result[6]), ptr(result[7])};
  } else {
    result = {energy, edge_grad, force, hidden, descriptor, density};
  }
  const auto stream = at::cuda::getCurrentCUDAStream();
  constexpr int threads = 128;
  if (n) {
    const auto bytes = (s.radial + s.angular * s.harmonics) * sizeof(T);
    descriptor_kernel<<<n, 64, bytes, stream>>>(s, graph, w, up, state);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    if constexpr (cdesc) {
      cdesc_readout_kernel<<<(n + kReadoutWarps - 1) / kReadoutWarps, 32 * kReadoutWarps, 0, stream>>>(
          s, graph, w, state);
    } else {
      readout_kernel<<<(n + threads - 1) / threads, threads, 0, stream>>>(
          s, graph, w, up, grads, state);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
  if (graph.edges && pull) {
    const int blocks = (graph.edges + threads - 1) / threads;
    constexpr int width = cdesc ? kCdescWidth : 1;
    if (width > 1 && s.angular == width && s.radial_basis == width && s.angular_basis == width) {
      edge_kernel<width><<<blocks, threads, 0, stream>>>(s, graph, w, up, grads, state);
    } else {
      edge_kernel<<<blocks, threads, 0, stream>>>(s, graph, w, up, grads, state);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
  return result;
}

// Raw index values are validated by build_csr in Torch and owned by Kokkos
// in CDESC. Check tensor shapes and indexing limits before taking pointers.
Tensors evaluate(const Tensor& offsets, const Tensor& rows, const Tensor& centers,
                 const Tensor& neighbors, const Tensor& diff, const Tensor& types,
                 const Tensors& p, int64_t n, double cutoff, double angular_cutoff,
                 double average, int64_t degree, bool q222, bool q1111, bool typewise,
                 bool explicit_rows, const Tensors& up, bool need_edge) {
  TORCH_CHECK(diff.is_cuda(), "native NEP requires CUDA inputs");
  const c10::cuda::CUDAGuard guard(diff.device());
  auto check = [&](const Tensor& tensor, at::ScalarType dtype) {
    TORCH_CHECK(tensor.is_contiguous() && tensor.device() == diff.device()
                && tensor.scalar_type() == dtype && tensor.numel() <= INT_MAX,
                "unexpected NEP tensor dtype, device, stride, or indexing range");
  };
  check(diff, at::kFloat);
  check(types, at::kLong);
  const auto index = explicit_rows ? at::kInt : at::kLong;
  check(offsets, index);
  check(centers, index);
  check(neighbors, index);
  if (explicit_rows) {
    check(rows, index);
    TORCH_CHECK(rows.numel() == n, "expected one NEP row ID per local atom");
  }
  TORCH_CHECK(diff.dim() == 2 && diff.size(1) == 3 && types.dim() == 1
              && types.numel() <= INT_MAX / 3 && n >= 0 && n <= types.numel()
              && (offsets.numel() == n + 1 || (explicit_rows && offsets.numel() == n))
              && centers.numel() == diff.size(0) && neighbors.numel() == diff.size(0)
              && (n || !diff.size(0)), "invalid NEP CSR, types or edge shape");
  TORCH_CHECK(cutoff > 0 && angular_cutoff > 0 && average > 0
              && std::isfinite(cutoff) && std::isfinite(angular_cutoff) && std::isfinite(average),
              "NEP cutoffs and average_neighbors must be finite and positive");
  TORCH_CHECK(degree >= (q222 ? 2 : 1) && degree <= 4, "invalid native NEP angular order");
  TORCH_CHECK(p.size() == 8, "expected eight NEP parameter tensors");
  for (const auto& t : p) check(t, at::kFloat);
  TORCH_CHECK(p[0].dim() == 3 && p[1].dim() == 3 && p[5].dim() == 2,
              "invalid NEP coefficient or output weight shapes");
  const auto elements = p[5].size(0), hidden = p[5].size(1);
  const auto radial = p[0].size(1), angular = p[1].size(1);
  const auto sh = degree * (degree + 2);
  const auto features = radial + angular * (degree + q222 + q1111);
  TORCH_CHECK(elements > 0 && hidden > 0 && hidden <= kMaxHidden
              && p[0].size(0) == elements * elements && p[1].size(0) == elements * elements
              && radial > 0 && angular > 0
              && p[0].size(2) > 0 && p[0].size(2) <= kMaxBasis
              && p[1].size(2) > 0 && p[1].size(2) <= kMaxBasis,
              "invalid native NEP species, basis size or hidden dimension");
  const auto rows_hidden = (typewise ? elements : 1) * hidden;
  TORCH_CHECK(p[2].numel() == rows_hidden * features && p[3].numel() == rows_hidden
              && p[4].numel() == (typewise ? 0 : elements * hidden)
              && p[6].numel() == 1 && p[7].numel() == (q222 ? 4 : 0),
              "NEP readout, biases or q coefficients have incorrect shapes");
  TORCH_CHECK(n * hidden <= INT_MAX && n * features <= INT_MAX && n * angular * sh <= INT_MAX,
              "native NEP intermediates exceed the indexing range");
  const bool mixed = up.size() == 4 && (up[1].numel() || up[2].numel());
  const int64_t bytes = (radial + angular * sh) * (mixed ? sizeof(Dual) : sizeof(float));
  TORCH_CHECK(bytes <= at::cuda::getDeviceProperties(diff.device().index())->sharedMemPerBlock,
              "NEP descriptor exceeds shared memory per block");
  if (!up.empty()) {
    TORCH_CHECK(up.size() == 4 && !explicit_rows, "expected four NEP output gradients");
    const int64_t sizes[] = {n, diff.numel(), 3 * types.numel(), n * hidden};
    for (int i = 0; i < 4; ++i) {
      check(up[i], at::kFloat);
      TORCH_CHECK(!up[i].numel() || up[i].numel() == sizes[i], "invalid NEP gradient ", i);
    }
  }
  const int atoms = n, edges = diff.size(0);
  Shape s{int(elements), int(radial), int(angular), int(p[0].size(2)), int(p[1].size(2)),
          int(degree), int(sh), int(features), int(hidden), float(cutoff), float(angular_cutoff),
          float(1.0 / average), q222, q1111, typewise};
  if (explicit_rows) {
    Graph<int32_t> g{offsets.data_ptr<int32_t>(), rows.data_ptr<int32_t>(),
                     centers.data_ptr<int32_t>(), neighbors.data_ptr<int32_t>(),
                     types.data_ptr<int64_t>(), ptr(diff), atoms, edges};
    if (offsets.numel() == n + 1) g.active_end = offsets.data_ptr<int32_t>() + n;
    return launch<float>(s, g, p, diff, types.numel(), up, need_edge);
  }
  Graph<int64_t> g{offsets.data_ptr<int64_t>(), nullptr,
                   centers.data_ptr<int64_t>(), neighbors.data_ptr<int64_t>(),
                   types.data_ptr<int64_t>(), ptr(diff), atoms, edges};
  if (mixed) return launch<Dual>(s, g, p, diff, types.numel(), up, need_edge);
  return launch<float>(s, g, p, diff, types.numel(), up, need_edge);
}
}  // namespace

Tensors nep_evaluate_cuda(
    const Tensor& row_ptr, const Tensor& centers, const Tensor& neighbors,
    const Tensor& diff, const Tensor& types, const Tensors& weights,
    int64_t num_local, double cutoff, double angular_cutoff, double average_neighbors,
    int64_t degree, bool q222, bool q1111, bool typewise,
    const Tensors& upstream, bool need_edge) {
  return evaluate(row_ptr, {}, centers, neighbors, diff, types, weights,
                  num_local, cutoff, angular_cutoff, average_neighbors, degree,
                  q222, q1111, typewise, false, upstream, need_edge);
}

// Preserve the public C++ ABI and result order used by pair_curator_desc_kokkos.
Tensors nep_forward_cuda(
    const Tensor& offsets, const Tensor& rows, const Tensor& centers, const Tensor& neighbors,
    const Tensor& diff, const Tensor& types, const Tensor& radial, const Tensor& angular,
    const Tensor& hidden, const Tensor& bias, const Tensor& type_bias, const Tensor& output,
    const Tensor& atomic_bias, const Tensor& q, int64_t num_local, double cutoff,
    double angular_cutoff, double average_neighbors, int64_t degree, bool q222,
    bool q1111, bool typewise, bool mliap_edge_force_only) {
  return evaluate(offsets, rows, centers, neighbors, diff, types,
                  {radial, angular, hidden, bias, type_bias, output, atomic_bias, q},
                  num_local, cutoff, angular_cutoff, average_neighbors, degree,
                  q222, q1111, typewise, mliap_edge_force_only, {}, true);
}
