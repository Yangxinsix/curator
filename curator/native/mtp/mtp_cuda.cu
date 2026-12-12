#include <ATen/Context.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/types.h>
#include <cstdlib>
#include <type_traits>
#include <vector>

#include "mtp_math.h"
#include "mtp_cuda.h"

namespace {

using mtp::Dual;
using mtp::Basis;
using mtp::kMomentSize;

struct Upstream {
  const float *atomic, *edge, *forces, *features;
};

struct Graph {
  const int64_t *row_ptr, *centers, *neighbors, *types;
  const float* diff;
  int num_atoms, num_edges, channels;
};

template <typename T>
__device__ void read_edge(Graph graph, Upstream grad, int edge, T* v) {
  for (int i = 0; i < 3; ++i) {
    const int k = 3 * edge + i;
    if constexpr (std::is_same_v<T, Dual>) {
      float d = grad.edge ? grad.edge[k] : 0.0f;
      if (grad.forces) {
        d += grad.forces[3 * graph.centers[edge] + i]
           - grad.forces[3 * graph.neighbors[edge] + i];
      }
      v[i] = Dual(graph.diff[k], d);
    } else {
      v[i] = graph.diff[k];
    }
  }
}

template <typename T>
__global__ void moment_kernel(Graph graph, Basis basis, Upstream grad, T* moments) {
  const int atom = blockIdx.x * blockDim.x + threadIdx.x;
  if (atom >= graph.num_atoms) return;
  T* m = moments + static_cast<int64_t>(atom) * graph.channels * kMomentSize;
  for (int k = 0; k < graph.channels * kMomentSize; ++k) m[k] = 0.0f;
  for (int edge = graph.row_ptr[atom]; edge < graph.row_ptr[atom + 1]; ++edge) {
    T v[3];
    read_edge(graph, grad, edge, v);
    mtp::add_edge(basis, v, graph.types[graph.neighbors[edge]], m);
  }
}

template <typename T>
__global__ void invariant_kernel(
    Graph graph, Upstream grad, const T* moments, const float* coefficients,
    const float* bias, const int64_t* families, const int64_t* indices,
    int width, T* adjoints, float* energies, float* features,
    float* grad_coefficients, float* grad_bias) {
  const int atom = blockIdx.x * blockDim.x + threadIdx.x;
  if (atom >= graph.num_atoms) return;
  const int64_t offset = static_cast<int64_t>(atom) * graph.channels * kMomentSize;
  const int species = graph.types[atom];
  const float upstream = grad.atomic ? grad.atomic[atom] : 0.0f;
  float energy = bias[species];
  T* adjoint = adjoints ? adjoints + offset : nullptr;
  if (adjoint) {
    for (int k = 0; k < graph.channels * kMomentSize; ++k) adjoint[k] = 0.0f;
  }
  for (int feature = 0; feature < width; ++feature) {
    const int64_t entry = static_cast<int64_t>(atom) * width + feature;
    const int64_t index = static_cast<int64_t>(species) * width + feature;
    const float w = coefficients[index];
    if constexpr (std::is_same_v<T, Dual>) {
      // Seeding the readout tangent also adds the ordinary energy and
      // descriptor-loss terms to the position pullback.
      const float dw = upstream * w + (grad.features ? grad.features[entry] : 0.0f);
      const Dual inv = mtp::invariant(moments + offset, adjoint,
                                     families[feature], indices + 3 * feature, Dual(w, dw));
      atomicAdd(grad_coefficients + index, upstream * inv.value + inv.tangent);
    } else {
      const float inv = mtp::invariant(moments + offset, adjoint,
                                        families[feature], indices + 3 * feature, w);
      if (features) features[entry] = inv;
      energy += w * inv;
    }
  }
  if constexpr (std::is_same_v<T, Dual>) {
    if (grad.atomic) atomicAdd(grad_bias + species, upstream);
  } else {
    energies[atom] = energy;
  }
}

template <typename T>
__device__ void force_edge(
    Graph graph, Basis basis, Upstream grad, int edge, const T* atom_adjoint,
    float* edge_gradient, float* forces) {
  const int center = graph.centers[edge], neighbor = graph.neighbors[edge];
  T v[3], gradient[3];
  read_edge(graph, grad, edge, v);
  mtp::edge_adjoint(basis, v, graph.types[neighbor], atom_adjoint, gradient);
  for (int i = 0; i < 3; ++i) {
    if constexpr (std::is_same_v<T, Dual>) {
      edge_gradient[3 * edge + i] = gradient[i].tangent;
    } else {
      edge_gradient[3 * edge + i] = gradient[i];
      if (forces) {
        atomicAdd(forces + 3 * center + i, gradient[i]);
        atomicAdd(forces + 3 * neighbor + i, -gradient[i]);
      }
    }
  }
}

// Pybind exposes the entire output tensor. The native LAMMPS target only
// reads the compacted prefix and can skip all stores to inactive slots.
#if defined(CURATOR_HAS_KOKKOS) && !defined(TORCH_EXTENSION_NAME)
constexpr bool kWritePadding = false;
#else
constexpr bool kWritePadding = true;
#endif

template <typename T>
__global__ void force_kernel(
    Graph graph, Basis basis, Upstream grad, const T* adjoints,
    float* edge_gradient, float* forces) {
  const int edge = blockIdx.x * blockDim.x + threadIdx.x;
  if (edge >= graph.num_edges) return;
  // Inactive center and neighbor IDs may be invalid, including in Dual mode.
  if (edge >= graph.row_ptr[graph.num_atoms]) {
    if constexpr (kWritePadding) {
      for (int i = 0; i < 3; ++i) edge_gradient[3 * edge + i] = 0.f;
    }
    return;
  }
  const auto offset = graph.centers[edge] * graph.channels * kMomentSize;
  force_edge(graph, basis, grad, edge, adjoints + offset, edge_gradient, forces);
}

constexpr int kRowThreads = 128;

// A block owns its center's full CSR row. Shared atomics handle repeated
// channels within each phase, and barriers separate producers and readers.
template <bool NeedEdge>
__global__ void row_kernel(
    Graph graph, Basis basis, const float* coefficients, const float* bias,
    const int64_t* families, const int64_t* indices, int width,
    float* energies, float* features, float* edge_gradient, float* forces) {
  extern __shared__ float moments[];
  __shared__ float partials[kRowThreads / 32];
  const int atom = blockIdx.x, tid = threadIdx.x;
  const int size = graph.channels * kMomentSize;
  const int first = graph.row_ptr[atom], last = graph.row_ptr[atom + 1];
  // Energy fitting retains invariants for the linear readout backward. A
  // compile-time null adjoint removes all invariant scatter operations.
  float* adjoints = NeedEdge ? moments + size : nullptr;
  for (int k = tid; k < (NeedEdge ? 2 : 1) * size; k += kRowThreads) moments[k] = 0.f;
  __syncthreads();
  for (int edge = first + tid; edge < last; edge += kRowThreads) {
    mtp::add_edge<true>(basis, graph.diff + 3 * edge,
                        graph.types[graph.neighbors[edge]], moments);
  }
  __syncthreads();
  const int64_t species = graph.types[atom];
  float energy = 0.f;
  for (int f = tid; f < width; f += kRowThreads) {
    const float w = coefficients[species * width + f];
    const float inv = mtp::invariant<true>(moments, adjoints, families[f],
                                           indices + 3 * f, w);
    if (features) features[static_cast<int64_t>(atom) * width + f] = inv;
    energy += w * inv;
  }
  for (int d = 16; d; d /= 2) energy += __shfl_down_sync(0xffffffff, energy, d);
  if (tid % 32 == 0) partials[tid / 32] = energy;
  __syncthreads();
  if (tid == 0) {
    float sum = bias[species];
    for (int w = 0; w < kRowThreads / 32; ++w) sum += partials[w];
    energies[atom] = sum;
  }
  if constexpr (NeedEdge) {
    for (int edge = first + tid; edge < last; edge += kRowThreads) {
      force_edge(graph, basis, {}, edge, adjoints, edge_gradient, forces);
    }
    // The final block already knows the device-side CSR sentinel.
    if (kWritePadding && atom == graph.num_atoms - 1) {
      for (int64_t i = 3LL * last + tid; i < 3LL * graph.num_edges; i += kRowThreads) {
        edge_gradient[i] = 0.f;
      }
    }
  }
}

bool use_row_kernel(Graph graph, int width) {
  // Keep small descriptors and large shared-memory footprints on the
  // original kernels. Concurrent FP32 sums can differ in the last bits.
  if (!graph.num_atoms || width < kRowThreads || graph.channels > 128 ||
      at::globalContext().deterministicAlgorithms()) return false;
  const char* serial = std::getenv("CURATOR_MTP_SERIAL");
  return !(serial && serial[0] == '1' && serial[1] == '\0');
}

__global__ void energy_parameter_backward_kernel(
    const int64_t* atom_types,
    const float* invariants,
    const float* grad_atomic_energy,
    int num_atoms,
    int num_elements,
    int descriptor_dim,
    float* grad_linear_coefficients,
    float* grad_atomic_bias) {
  const int64_t task =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t tasks = static_cast<int64_t>(num_atoms) * descriptor_dim;
  if (task >= tasks) return;
  const int atom = task / descriptor_dim;
  const int feature = task % descriptor_dim;
  const int type = atom_types[atom];
  if (type < 0 || type >= num_elements) return;
  const float upstream = grad_atomic_energy[atom];
  atomicAdd(grad_linear_coefficients + type * descriptor_dim + feature,
            upstream * invariants[task]);
  if (feature == 0) atomicAdd(grad_atomic_bias + type, upstream);
}


template <typename T>
std::vector<torch::Tensor> evaluate(
    Graph graph, Basis basis, Upstream grad, const torch::Tensor& edge_diff,
    const torch::Tensor& types, const torch::Tensor& coefficients,
    const torch::Tensor& bias, const torch::Tensor& families,
    const torch::Tensor& indices, bool need_edge, bool edge_only = false,
    std::size_t* temporary_bytes = nullptr) {
  constexpr bool backward = std::is_same_v<T, Dual>;
  constexpr int lanes = backward ? 2 : 1;
  const int width = coefficients.size(1);
  auto options = edge_diff.options();
  torch::Tensor energies, features, forces, grad_coefficients, grad_bias;
  if constexpr (backward) {
    grad_coefficients = torch::zeros_like(coefficients);
    grad_bias = torch::zeros_like(bias);
  } else {
    energies = torch::empty({graph.num_atoms}, options);
    // LAMMPS owns the force scatter and does not consume training features.
    if (!edge_only) {
      features = torch::empty({graph.num_atoms, width}, options);
      forces = torch::zeros({need_edge ? types.numel() : 0, 3}, options);
    }
  }
  auto edge_gradient = need_edge ? torch::empty_like(edge_diff) : torch::empty({0}, options);

  constexpr int threads = 128;
  const int atom_blocks = (graph.num_atoms + threads - 1) / threads;
  const int edge_blocks = (graph.num_edges + threads - 1) / threads;
  const auto stream = at::cuda::getCurrentCUDAStream();
  if constexpr (!backward) {
    if (use_row_kernel(graph, width)) {
      // Per-block shared memory is not a global Torch allocation.
      if (temporary_bytes) *temporary_bytes = 0;
      auto launch = [&](auto derivatives) {
        constexpr bool need = decltype(derivatives)::value;
        const auto bytes = (need ? 2 : 1) * graph.channels * kMomentSize * sizeof(float);
        row_kernel<need><<<graph.num_atoms, kRowThreads, bytes, stream>>>(
            graph, basis, coefficients.data_ptr<float>(), bias.data_ptr<float>(),
            families.data_ptr<int64_t>(), indices.data_ptr<int64_t>(), width,
            energies.data_ptr<float>(), edge_only ? nullptr : features.data_ptr<float>(),
            need ? edge_gradient.data_ptr<float>() : nullptr,
            need && !edge_only ? forces.data_ptr<float>() : nullptr);
      };
      if (need_edge) launch(std::true_type{});
      else launch(std::false_type{});
      C10_CUDA_KERNEL_LAUNCH_CHECK();
      if (edge_only) return {energies, edge_gradient};
      return {energies, edge_gradient, forces, features};
    }
  }
  auto moments = torch::empty({graph.num_atoms, graph.channels, kMomentSize, lanes}, options);
  auto adjoints = need_edge ? torch::empty_like(moments) : torch::Tensor();
  if (temporary_bytes) *temporary_bytes = moments.nbytes() * (need_edge ? 2 : 1);
  auto* m = reinterpret_cast<T*>(moments.data_ptr<float>());
  auto* adj = need_edge ? reinterpret_cast<T*>(adjoints.data_ptr<float>()) : nullptr;
  if (graph.num_atoms > 0) {
    moment_kernel<T><<<atom_blocks, threads, 0, stream>>>(graph, basis, grad, m);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    invariant_kernel<T><<<atom_blocks, threads, 0, stream>>>(
        graph, grad, m, coefficients.data_ptr<float>(), bias.data_ptr<float>(),
        families.data_ptr<int64_t>(), indices.data_ptr<int64_t>(), width, adj,
        backward ? nullptr : energies.data_ptr<float>(),
        backward || edge_only ? nullptr : features.data_ptr<float>(),
        backward ? grad_coefficients.data_ptr<float>() : nullptr,
        backward ? grad_bias.data_ptr<float>() : nullptr);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
  if (graph.num_edges > 0 && need_edge) {
    force_kernel<T><<<edge_blocks, threads, 0, stream>>>(
        graph, basis, grad, adj, edge_gradient.data_ptr<float>(),
        backward || edge_only ? nullptr : forces.data_ptr<float>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
  if constexpr (backward) return {edge_gradient, grad_coefficients, grad_bias};
  if (edge_only) return {energies, edge_gradient};
  return {energies, edge_gradient, forces, features};
}

}  // namespace

std::vector<torch::Tensor> mtp_forward_cuda(
    const torch::Tensor& row_ptr,
    const torch::Tensor& centers,
    const torch::Tensor& neighbors,
    const torch::Tensor& edge_diff,
    const torch::Tensor& atom_types,
    const torch::Tensor& radial_weights,
    const torch::Tensor& linear_coefficients,
    const torch::Tensor& atomic_bias,
    const torch::Tensor& families,
    const torch::Tensor& basis_indices,
    int64_t num_local,
    double cutoff,
    double radial_prefactor,
    double cutoff_power,
    double average_neighbors,
    int64_t n_max,
    bool cosine_cutoff,
    const std::vector<torch::Tensor>& upstream,
    bool need_edge, bool edge_only, std::size_t* temporary_bytes) {
  c10::cuda::CUDAGuard guard(edge_diff.device());
  const Graph graph = {
      row_ptr.data_ptr<int64_t>(), centers.data_ptr<int64_t>(),
      neighbors.data_ptr<int64_t>(), atom_types.data_ptr<int64_t>(),
      edge_diff.data_ptr<float>(), static_cast<int>(num_local),
      static_cast<int>(edge_diff.size(0)),
      static_cast<int>(linear_coefficients.size(0) * n_max)};
  const Basis basis = {
      radial_weights.data_ptr<float>(), static_cast<int>(n_max),
      static_cast<float>(cutoff), static_cast<float>(radial_prefactor),
      static_cast<float>(cutoff_power), static_cast<float>(1.0 / average_neighbors),
      cosine_cutoff};
  if (upstream.empty()) {
    return evaluate<float>(graph, basis, {}, edge_diff, atom_types, linear_coefficients,
                           atomic_bias, families, basis_indices, need_edge, edge_only, temporary_bytes);
  }
  auto get = [&](int index) -> const float* {
    return upstream[index].numel() ? upstream[index].data_ptr<float>() : nullptr;
  };
  return evaluate<Dual>(graph, basis, {get(0), get(1), get(2), get(3)}, edge_diff,
                        atom_types, linear_coefficients, atomic_bias, families,
                        basis_indices, need_edge, false, temporary_bytes);
}

std::vector<torch::Tensor> mtp_energy_backward_cuda(
    const torch::Tensor& atom_types,
    const torch::Tensor& invariants,
    const torch::Tensor& grad_atomic_energy,
    const torch::Tensor& linear_coefficients,
    const torch::Tensor& atomic_bias) {
  c10::cuda::CUDAGuard device_guard(invariants.device());
  auto grad_linear_coefficients = torch::zeros_like(linear_coefficients);
  auto grad_atomic_bias = torch::zeros_like(atomic_bias);
  const int num_atoms = invariants.size(0);
  const int descriptor_dim = invariants.size(1);
  const int64_t tasks = static_cast<int64_t>(num_atoms) * descriptor_dim;
  if (tasks > 0) {
    const int threads = 256;
    const int64_t blocks = (tasks + threads - 1) / threads;
    energy_parameter_backward_kernel<<<
        static_cast<unsigned int>(blocks), threads, 0,
        at::cuda::getCurrentCUDAStream()>>>(
        atom_types.data_ptr<int64_t>(), invariants.data_ptr<float>(),
        grad_atomic_energy.data_ptr<float>(), num_atoms,
        linear_coefficients.size(0), descriptor_dim,
        grad_linear_coefficients.data_ptr<float>(),
        grad_atomic_bias.data_ptr<float>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
  return {grad_linear_coefficients, grad_atomic_bias};
}
