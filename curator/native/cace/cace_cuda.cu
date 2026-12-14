#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/types.h>

#include "cace_cuda.h"
#include "../radial.h"

#include <cmath>
#include <limits>
#include <vector>

namespace {

constexpr int kMaxRawRadial = 32;
constexpr int kMaxMonomials = 35;

__device__ __forceinline__ float integer_power(float value, int exponent) {
  float result = 1.0f;
  for (int i = 0; i < exponent; ++i) result *= value;
  return result;
}

__device__ __forceinline__ void cartesian_monomials(
    float x,
    float y,
    float z,
    const int64_t* exponents,
    int count,
    float* values) {
  for (int monomial = 0; monomial < count; ++monomial) {
    const int lx = exponents[3 * monomial];
    const int ly = exponents[3 * monomial + 1];
    const int lz = exponents[3 * monomial + 2];
    values[monomial] = integer_power(x, lx) * integer_power(y, ly)
        * integer_power(z, lz);
  }
}

__global__ void raw_density_kernel(
    const int64_t* row_ptr,
    const int64_t* neighbors,
    const float* edge_diff,
    const int64_t* atom_types,
    const float* radial_weights,
    const float* element_embedding,
    const int64_t* cartesian_exponents,
    float cutoff,
    float radial_prefactor,
    float cutoff_power,
    int embedding_dim,
    int raw_radial_count,
    int monomial_count,
    bool cosine_cutoff,
    float* raw_density) {
  const int atom = blockIdx.x;
  const int channels = embedding_dim * embedding_dim;
  const int atom_width = channels * raw_radial_count * monomial_count;
  extern __shared__ float shared_density[];
  for (int index = threadIdx.x; index < atom_width; index += blockDim.x) {
    shared_density[index] = 0.0f;
  }
  __syncthreads();

  const int center_type = atom_types[atom];
  for (int64_t edge = row_ptr[atom] + threadIdx.x;
       edge < row_ptr[atom + 1]; edge += blockDim.x) {
    const float x = edge_diff[3 * edge];
    const float y = edge_diff[3 * edge + 1];
    const float z = edge_diff[3 * edge + 2];
    const float distance = sqrtf(x * x + y * y + z * z);
    if (distance <= 0.0f || distance >= cutoff) continue;
    float radial[kMaxRawRadial];
    curator::radial_basis::evaluate(
        distance, cutoff, radial_prefactor, cutoff_power, cosine_cutoff,
        radial_weights, raw_radial_count, radial, nullptr);
    const float inverse_distance = distance > 0.0f ? 1.0f / distance : 0.0f;
    float angular[kMaxMonomials];
    cartesian_monomials(
        x * inverse_distance, y * inverse_distance, z * inverse_distance,
        cartesian_exponents, monomial_count, angular);

    const int neighbor_type = atom_types[neighbors[edge]];
    for (int left = 0; left < embedding_dim; ++left) {
      const float center_value =
          element_embedding[center_type * embedding_dim + left];
      for (int right = 0; right < embedding_dim; ++right) {
        const int channel = left * embedding_dim + right;
        const float edge_type = center_value *
            element_embedding[neighbor_type * embedding_dim + right];
        for (int raw = 0; raw < raw_radial_count; ++raw) {
          const float edge_radial = edge_type * radial[raw];
          const int offset =
              (channel * raw_radial_count + raw) * monomial_count;
          for (int monomial = 0; monomial < monomial_count; ++monomial) {
            atomicAdd(
                shared_density + offset + monomial,
                edge_radial * angular[monomial]);
          }
        }
      }
    }
  }
  __syncthreads();
  for (int index = threadIdx.x; index < atom_width; index += blockDim.x) {
    raw_density[static_cast<int64_t>(atom) * atom_width + index] = shared_density[index];
  }
}

__global__ void radial_mix_forward_kernel(
    const float* raw_density,
    const float* radial_mixing,
    const int64_t* angular_degrees,
    int64_t tasks,
    int channels,
    int raw_radial_count,
    int radial_count,
    int l_max,
    int monomial_count,
    float inverse_average,
    float* density) {
  const int64_t task =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (task >= tasks) return;
  int64_t remainder = task;
  const int monomial = remainder % monomial_count;
  remainder /= monomial_count;
  const int radial = remainder % radial_count;
  remainder /= radial_count;
  const int channel = remainder % channels;
  const int atom = remainder / channels;
  const int degree = angular_degrees[monomial];
  float value = 0.0f;
  for (int raw = 0; raw < raw_radial_count; ++raw) {
    const int64_t raw_index =
        ((static_cast<int64_t>(atom) * channels + channel)
             * raw_radial_count + raw) * monomial_count + monomial;
    const int64_t mixing_index =
        ((static_cast<int64_t>(channel) * (l_max + 1) + degree)
             * raw_radial_count + raw) * radial_count + radial;
    value += raw_density[raw_index] * radial_mixing[mixing_index];
  }
  density[task] = value * inverse_average;
}

__global__ void invariant_forward_kernel(
    const float* density,
    const int64_t* term_indices,
    const float* term_weights,
    const int64_t* term_outputs,
    const int64_t* term_orders,
    int64_t tasks,
    int radial_count,
    int monomial_count,
    int angular_features,
    int term_count,
    float* descriptor) {
  const int64_t task =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (task >= tasks) return;
  const int64_t descriptor_offset = task * angular_features;
  const int64_t density_offset = task * monomial_count;
  descriptor[descriptor_offset] = density[density_offset];
  for (int feature = 1; feature < angular_features; ++feature) {
    descriptor[descriptor_offset + feature] = 0.0f;
  }
  for (int term = 0; term < term_count; ++term) {
    float value = term_weights[term];
    const int order = term_orders[term];
    for (int factor = 0; factor < order; ++factor) {
      value *= density[density_offset + term_indices[4 * term + factor]];
    }
    descriptor[descriptor_offset + term_outputs[term]] += value;
  }
}

__global__ void invariant_backward_kernel(
    const float* density,
    const float* descriptor_adjoint,
    const int64_t* term_indices,
    const float* term_weights,
    const int64_t* term_outputs,
    const int64_t* term_orders,
    int64_t tasks,
    int monomial_count,
    int angular_features,
    int term_count,
    float* density_adjoint) {
  const int64_t task =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (task >= tasks) return;
  const int64_t density_offset = task * monomial_count;
  const int64_t descriptor_offset = task * angular_features;
  for (int monomial = 0; monomial < monomial_count; ++monomial) {
    density_adjoint[density_offset + monomial] = 0.0f;
  }
  density_adjoint[density_offset] = descriptor_adjoint[descriptor_offset];
  for (int term = 0; term < term_count; ++term) {
    const int order = term_orders[term];
    const float upstream = descriptor_adjoint[
        descriptor_offset + term_outputs[term]] * term_weights[term];
    for (int differentiated = 0; differentiated < order; ++differentiated) {
      float value = upstream;
      for (int factor = 0; factor < order; ++factor) {
        if (factor != differentiated) {
          value *= density[
              density_offset + term_indices[4 * term + factor]];
        }
      }
      density_adjoint[
          density_offset + term_indices[4 * term + differentiated]] += value;
    }
  }
}

__global__ void radial_mix_backward_kernel(
    const float* density_adjoint,
    const float* radial_mixing,
    const int64_t* angular_degrees,
    int64_t tasks,
    int channels,
    int raw_radial_count,
    int radial_count,
    int l_max,
    int monomial_count,
    float inverse_average,
    float* raw_density_adjoint) {
  const int64_t task =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (task >= tasks) return;
  int64_t remainder = task;
  const int monomial = remainder % monomial_count;
  remainder /= monomial_count;
  const int raw = remainder % raw_radial_count;
  remainder /= raw_radial_count;
  const int channel = remainder % channels;
  const int atom = remainder / channels;
  const int degree = angular_degrees[monomial];
  float value = 0.0f;
  for (int radial = 0; radial < radial_count; ++radial) {
    const int64_t density_index =
        ((static_cast<int64_t>(atom) * channels + channel) * radial_count
             + radial) * monomial_count + monomial;
    const int64_t mixing_index =
        ((static_cast<int64_t>(channel) * (l_max + 1) + degree)
             * raw_radial_count + raw) * radial_count + radial;
    value += density_adjoint[density_index] * radial_mixing[mixing_index];
  }
  raw_density_adjoint[task] = value * inverse_average;
}

__global__ void edge_gradient_kernel(
    const int64_t* centers,
    const int64_t* neighbors,
    const float* edge_diff,
    const int64_t* atom_types,
    const float* radial_weights,
    const float* element_embedding,
    const int64_t* cartesian_exponents,
    const int64_t* angular_degrees,
    const float* raw_density_adjoint,
    float cutoff,
    float radial_prefactor,
    float cutoff_power,
    int64_t num_edges,
    const int64_t* active_edges,
    int embedding_dim,
    int raw_radial_count,
    int monomial_count,
    bool cosine_cutoff,
    float* edge_gradient,
    float* forces) {
  const int64_t edge = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (edge >= num_edges) return;
  if (edge >= *active_edges) {
    edge_gradient[3 * edge] = 0.0f;
    edge_gradient[3 * edge + 1] = 0.0f;
    edge_gradient[3 * edge + 2] = 0.0f;
    return;
  }
  const int64_t center = centers[edge];
  const int64_t neighbor = neighbors[edge];
  const float x = edge_diff[3 * edge];
  const float y = edge_diff[3 * edge + 1];
  const float z = edge_diff[3 * edge + 2];
  const float distance = sqrtf(x * x + y * y + z * z);
  const float inverse_distance = distance > 0.0f ? 1.0f / distance : 0.0f;
  const float ux = x * inverse_distance;
  const float uy = y * inverse_distance;
  const float uz = z * inverse_distance;
  float radial[kMaxRawRadial];
  float radial_derivative[kMaxRawRadial];
  curator::radial_basis::evaluate(
      distance, cutoff, radial_prefactor, cutoff_power, cosine_cutoff,
      radial_weights, raw_radial_count, radial, radial_derivative);
  float angular[kMaxMonomials];
  cartesian_monomials(
      ux, uy, uz, cartesian_exponents, monomial_count, angular);

  const int center_type = atom_types[center];
  const int neighbor_type = atom_types[neighbor];
  const int channels = embedding_dim * embedding_dim;
  float gx = 0.0f;
  float gy = 0.0f;
  float gz = 0.0f;
  for (int left = 0; left < embedding_dim; ++left) {
    const float center_value =
        element_embedding[center_type * embedding_dim + left];
    for (int right = 0; right < embedding_dim; ++right) {
      const int channel = left * embedding_dim + right;
      const float edge_type = center_value *
          element_embedding[neighbor_type * embedding_dim + right];
      for (int raw = 0; raw < raw_radial_count; ++raw) {
        const int64_t adjoint_offset =
            ((static_cast<int64_t>(center) * channels + channel)
                 * raw_radial_count + raw) * monomial_count;
        for (int monomial = 0; monomial < monomial_count; ++monomial) {
          const float adjoint =
              raw_density_adjoint[adjoint_offset + monomial] * edge_type;
          const int lx = cartesian_exponents[3 * monomial];
          const int ly = cartesian_exponents[3 * monomial + 1];
          const int lz = cartesian_exponents[3 * monomial + 2];
          const int degree = angular_degrees[monomial];
          const float monomial_value = angular[monomial];
          const float dux = lx == 0 ? 0.0f :
              lx * integer_power(ux, lx - 1) * integer_power(uy, ly)
                  * integer_power(uz, lz);
          const float duy = ly == 0 ? 0.0f :
              ly * integer_power(ux, lx) * integer_power(uy, ly - 1)
                  * integer_power(uz, lz);
          const float duz = lz == 0 ? 0.0f :
              lz * integer_power(ux, lx) * integer_power(uy, ly)
                  * integer_power(uz, lz - 1);
          const float tangent_x =
              (dux - degree * monomial_value * ux) * inverse_distance;
          const float tangent_y =
              (duy - degree * monomial_value * uy) * inverse_distance;
          const float tangent_z =
              (duz - degree * monomial_value * uz) * inverse_distance;
          const float radial_value = radial[raw];
          const float radial_slope = radial_derivative[raw];
          gx += adjoint * (radial_slope * monomial_value * ux
                           + radial_value * tangent_x);
          gy += adjoint * (radial_slope * monomial_value * uy
                           + radial_value * tangent_y);
          gz += adjoint * (radial_slope * monomial_value * uz
                           + radial_value * tangent_z);
        }
      }
    }
  }
  edge_gradient[3 * edge] = gx;
  edge_gradient[3 * edge + 1] = gy;
  edge_gradient[3 * edge + 2] = gz;
  if (!forces) return;
  atomicAdd(forces + 3 * center, gx);
  atomicAdd(forces + 3 * center + 1, gy);
  atomicAdd(forces + 3 * center + 2, gz);
  atomicAdd(forces + 3 * neighbor, -gx);
  atomicAdd(forces + 3 * neighbor + 1, -gy);
  atomicAdd(forces + 3 * neighbor + 2, -gz);
}

}  // namespace

std::vector<torch::Tensor> cace_descriptor_cuda(
    const torch::Tensor& row_ptr,
    const torch::Tensor& centers,
    const torch::Tensor& neighbors,
    const torch::Tensor& edge_diff,
    const torch::Tensor& atom_types,
    const torch::Tensor& radial_weights,
    const torch::Tensor& element_embedding,
    const torch::Tensor& radial_mixing,
    const torch::Tensor& cartesian_exponents,
    const torch::Tensor& angular_degrees,
    const torch::Tensor& term_indices,
    const torch::Tensor& term_weights,
    const torch::Tensor& term_outputs,
    const torch::Tensor& term_orders,
    int64_t num_local,
    double cutoff,
    double radial_prefactor,
    double cutoff_power,
    double average_neighbors,
    int64_t num_raw_radial,
    int64_t num_radial,
    int64_t l_max,
    int64_t num_angular_features,
    bool cosine_cutoff) {
  c10::cuda::CUDAGuard device_guard(edge_diff.device());
  TORCH_CHECK(num_local >= 0 && num_local <= std::numeric_limits<int>::max()
              && edge_diff.size(0) <= std::numeric_limits<int>::max(),
              "Descriptor graph exceeds native row or edge capacity");
  const int num_atoms = num_local;
  const int embedding_dim = element_embedding.size(1);
  const int channels = embedding_dim * embedding_dim;
  const int monomials = cartesian_exponents.size(0);
  const int terms = term_weights.numel();
  const auto options = edge_diff.options();
  auto raw_density = torch::empty(
      {num_atoms, channels, num_raw_radial, monomials}, options);
  auto density = torch::empty(
      {num_atoms, channels, num_radial, monomials}, options);
  auto descriptor = torch::empty(
      {num_atoms, channels * num_radial * num_angular_features}, options);
  const auto stream = at::cuda::getCurrentCUDAStream();
  const int threads = 128;
  if (num_atoms > 0) {
    const int shared_bytes =
        channels * num_raw_radial * monomials * sizeof(float);
    TORCH_CHECK(shared_bytes <= at::cuda::getDeviceProperties(edge_diff.device().index())->sharedMemPerBlock,
                "CACE density exceeds shared memory per block");
    raw_density_kernel<<<num_atoms, threads, shared_bytes, stream>>>(
        row_ptr.data_ptr<int64_t>(), neighbors.data_ptr<int64_t>(),
        edge_diff.data_ptr<float>(), atom_types.data_ptr<int64_t>(),
        radial_weights.data_ptr<float>(), element_embedding.data_ptr<float>(),
        cartesian_exponents.data_ptr<int64_t>(), static_cast<float>(cutoff),
        static_cast<float>(radial_prefactor), static_cast<float>(cutoff_power),
        embedding_dim, num_raw_radial, monomials, cosine_cutoff,
        raw_density.data_ptr<float>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    const int64_t density_tasks = static_cast<int64_t>(num_atoms) * channels
        * num_radial * monomials;
    radial_mix_forward_kernel<<<
        static_cast<unsigned int>((density_tasks + threads - 1) / threads),
        threads, 0, stream>>>(
        raw_density.data_ptr<float>(), radial_mixing.data_ptr<float>(),
        angular_degrees.data_ptr<int64_t>(), density_tasks, channels,
        num_raw_radial, num_radial, l_max, monomials,
        static_cast<float>(1.0 / average_neighbors), density.data_ptr<float>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    const int64_t invariant_tasks =
        static_cast<int64_t>(num_atoms) * channels * num_radial;
    invariant_forward_kernel<<<
        static_cast<unsigned int>((invariant_tasks + threads - 1) / threads),
        threads, 0, stream>>>(
        density.data_ptr<float>(), term_indices.data_ptr<int64_t>(),
        term_weights.data_ptr<float>(), term_outputs.data_ptr<int64_t>(),
        term_orders.data_ptr<int64_t>(), invariant_tasks, num_radial,
        monomials, num_angular_features, terms, descriptor.data_ptr<float>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
  return {descriptor, density};
}

std::vector<torch::Tensor> cace_geometry_backward_cuda(
    const torch::Tensor& row_ptr,
    const torch::Tensor& centers,
    const torch::Tensor& neighbors,
    const torch::Tensor& edge_diff,
    const torch::Tensor& atom_types,
    const torch::Tensor& radial_weights,
    const torch::Tensor& element_embedding,
    const torch::Tensor& radial_mixing,
    const torch::Tensor& cartesian_exponents,
    const torch::Tensor& angular_degrees,
    const torch::Tensor& term_indices,
    const torch::Tensor& term_weights,
    const torch::Tensor& term_outputs,
    const torch::Tensor& term_orders,
    int64_t num_local,
    double cutoff,
    double radial_prefactor,
    double cutoff_power,
    double average_neighbors,
    int64_t num_raw_radial,
    int64_t num_radial,
    int64_t l_max,
    int64_t num_angular_features,
    bool cosine_cutoff,
    const torch::Tensor& density,
    const torch::Tensor& descriptor_adjoint,
    bool compute_atomic_forces) {
  c10::cuda::CUDAGuard device_guard(edge_diff.device());
  TORCH_CHECK(num_local >= 0 && num_local <= std::numeric_limits<int>::max()
              && edge_diff.size(0) <= std::numeric_limits<int>::max(),
              "Descriptor graph exceeds native row or edge capacity");
  const int num_atoms = num_local;
  const int64_t num_edges = edge_diff.size(0);
  const int64_t num_force_atoms = compute_atomic_forces ? atom_types.numel() : 0;
  const int embedding_dim = element_embedding.size(1);
  const int channels = embedding_dim * embedding_dim;
  const int monomials = cartesian_exponents.size(0);
  const int terms = term_weights.numel();
  auto density_adjoint = torch::empty_like(density);
  auto raw_density_adjoint = torch::empty(
      {num_atoms, channels, num_raw_radial, monomials}, edge_diff.options());
  auto edge_gradient = torch::empty_like(edge_diff);
  auto forces = torch::zeros({num_force_atoms, 3}, edge_diff.options());
  const auto stream = at::cuda::getCurrentCUDAStream();
  const int threads = 128;
  if (num_atoms > 0) {
    const int64_t invariant_tasks =
        static_cast<int64_t>(num_atoms) * channels * num_radial;
    invariant_backward_kernel<<<
        static_cast<unsigned int>((invariant_tasks + threads - 1) / threads),
        threads, 0, stream>>>(
        density.data_ptr<float>(), descriptor_adjoint.data_ptr<float>(),
        term_indices.data_ptr<int64_t>(), term_weights.data_ptr<float>(),
        term_outputs.data_ptr<int64_t>(), term_orders.data_ptr<int64_t>(),
        invariant_tasks, monomials, num_angular_features, terms,
        density_adjoint.data_ptr<float>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    const int64_t raw_tasks = static_cast<int64_t>(num_atoms) * channels
        * num_raw_radial * monomials;
    radial_mix_backward_kernel<<<
        static_cast<unsigned int>((raw_tasks + threads - 1) / threads),
        threads, 0, stream>>>(
        density_adjoint.data_ptr<float>(), radial_mixing.data_ptr<float>(),
        angular_degrees.data_ptr<int64_t>(), raw_tasks, channels,
        num_raw_radial, num_radial, l_max, monomials,
        static_cast<float>(1.0 / average_neighbors),
        raw_density_adjoint.data_ptr<float>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
  if (num_edges > 0) {
    edge_gradient_kernel<<<
        (num_edges + threads - 1) / threads, threads, 0, stream>>>(
        centers.data_ptr<int64_t>(), neighbors.data_ptr<int64_t>(),
        edge_diff.data_ptr<float>(), atom_types.data_ptr<int64_t>(),
        radial_weights.data_ptr<float>(), element_embedding.data_ptr<float>(),
        cartesian_exponents.data_ptr<int64_t>(),
        angular_degrees.data_ptr<int64_t>(),
        raw_density_adjoint.data_ptr<float>(), static_cast<float>(cutoff),
        static_cast<float>(radial_prefactor), static_cast<float>(cutoff_power),
        num_edges, row_ptr.data_ptr<int64_t>() + num_atoms, embedding_dim,
        num_raw_radial, monomials,
        cosine_cutoff, edge_gradient.data_ptr<float>(), compute_atomic_forces ? forces.data_ptr<float>() : nullptr);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
  return {edge_gradient, forces};
}
