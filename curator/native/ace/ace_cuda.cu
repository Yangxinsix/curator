#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/types.h>

#include "ace_cuda.h"
#include "../radial.h"

#include <cmath>
#include <limits>
#include <vector>

namespace {

constexpr int kMaxRadial = 32;
constexpr int kMaxAngular = 25;

struct Dual3 {
  float value;
  float dx;
  float dy;
  float dz;
};

__device__ __forceinline__ Dual3 dual(
    float value, float dx = 0.0f, float dy = 0.0f, float dz = 0.0f) {
  return {value, dx, dy, dz};
}

__device__ __forceinline__ Dual3 add(Dual3 a, Dual3 b) {
  return {a.value + b.value, a.dx + b.dx, a.dy + b.dy, a.dz + b.dz};
}

__device__ __forceinline__ Dual3 sub(Dual3 a, Dual3 b) {
  return {a.value - b.value, a.dx - b.dx, a.dy - b.dy, a.dz - b.dz};
}

__device__ __forceinline__ Dual3 scale(float a, Dual3 b) {
  return {a * b.value, a * b.dx, a * b.dy, a * b.dz};
}

__device__ __forceinline__ Dual3 mul(Dual3 a, Dual3 b) {
  return {
      a.value * b.value,
      a.dx * b.value + a.value * b.dx,
      a.dy * b.value + a.value * b.dy,
      a.dz * b.value + a.value * b.dz};
}

// e3nn real spherical harmonics in Curator's component normalization.
__device__ __forceinline__ void spherical_harmonics(
    float x, float y, float z, int l_max, float* output) {
  output[0] = 1.0f;
  if (l_max == 0) return;
  const float sqrt3 = 1.7320508075688772f;
  output[1] = sqrt3 * x;
  output[2] = sqrt3 * y;
  output[3] = sqrt3 * z;
  if (l_max == 1) return;

  const float x2 = x * x;
  const float y2 = y * y;
  const float z2 = z * z;
  const float sqrt5 = 2.2360679774997898f;
  output[4] = sqrt5 * sqrt3 * x * z;
  output[5] = sqrt5 * sqrt3 * x * y;
  output[6] = sqrt5 * (y2 - 0.5f * (x2 + z2));
  output[7] = sqrt5 * sqrt3 * y * z;
  output[8] = sqrt5 * 0.5f * sqrt3 * (z2 - x2);
  if (l_max == 2) return;

  // Recurrences below use norm-normalized lower-order values.
  const float h20 = output[4] / sqrt5;
  const float h24 = output[8] / sqrt5;
  const float common = 4.0f * y2 - x2 - z2;
  const float sqrt7 = 2.6457513105737893f;
  float h3[7];
  h3[0] = 0.9128709291752769f * (h20 * z + h24 * x);
  h3[1] = 2.2360679774997898f * h20 * y;
  h3[2] = 0.6123724356957945f * common * x;
  h3[3] = 0.5f * y * (2.0f * y2 - 3.0f * (x2 + z2));
  h3[4] = 0.6123724356957945f * z * common;
  h3[5] = 2.2360679774997898f * h24 * y;
  h3[6] = 0.9128709291752769f * (h24 * z - h20 * x);
  for (int m = 0; m < 7; ++m) output[9 + m] = sqrt7 * h3[m];
  if (l_max == 3) return;

  float h4[9];
  h4[0] = 0.935414346693485f * (h3[0] * z + h3[6] * x);
  h4[1] = 0.661437827766148f * h3[0] * y
      + 0.810092587300982f * h3[1] * z
      + 0.810092587300983f * h3[5] * x;
  h4[2] = -0.176776695296637f * h3[0] * z
      + 0.866025403784439f * h3[1] * y
      + 0.684653196881458f * h3[2] * z
      + 0.684653196881457f * h3[4] * x
      + 0.176776695296637f * h3[6] * x;
  h4[3] = -0.306186217847897f * h3[1] * z
      + 0.968245836551855f * h3[2] * y
      + 0.790569415042095f * h3[3] * x
      + 0.306186217847897f * h3[5] * x;
  h4[4] = -0.612372435695795f * h3[2] * x + h3[3] * y
      - 0.612372435695795f * h3[4] * z;
  h4[5] = -0.306186217847897f * h3[1] * x
      + 0.790569415042096f * h3[3] * z
      + 0.968245836551854f * h3[4] * y
      - 0.306186217847897f * h3[5] * z;
  h4[6] = -0.176776695296637f * h3[0] * x
      - 0.684653196881457f * h3[2] * x
      + 0.684653196881457f * h3[4] * z
      + 0.866025403784439f * h3[5] * y
      - 0.176776695296637f * h3[6] * z;
  h4[7] = -0.810092587300982f * h3[1] * x
      + 0.810092587300982f * h3[5] * z
      + 0.661437827766148f * h3[6] * y;
  h4[8] = -0.935414346693485f * h3[0] * x
      + 0.935414346693486f * h3[6] * z;
  for (int m = 0; m < 9; ++m) output[16 + m] = 3.0f * h4[m];
}

__device__ __forceinline__ void spherical_harmonics_dual(
    float x, float y, float z, int l_max, Dual3* output) {
  const Dual3 xd = dual(x, 1.0f, 0.0f, 0.0f);
  const Dual3 yd = dual(y, 0.0f, 1.0f, 0.0f);
  const Dual3 zd = dual(z, 0.0f, 0.0f, 1.0f);
  output[0] = dual(1.0f);
  if (l_max == 0) return;
  const float sqrt3 = 1.7320508075688772f;
  output[1] = scale(sqrt3, xd);
  output[2] = scale(sqrt3, yd);
  output[3] = scale(sqrt3, zd);
  if (l_max == 1) return;

  const Dual3 x2 = mul(xd, xd);
  const Dual3 y2 = mul(yd, yd);
  const Dual3 z2 = mul(zd, zd);
  const Dual3 x2z2 = add(x2, z2);
  Dual3 h2[5];
  h2[0] = scale(sqrt3, mul(xd, zd));
  h2[1] = scale(sqrt3, mul(xd, yd));
  h2[2] = sub(y2, scale(0.5f, x2z2));
  h2[3] = scale(sqrt3, mul(yd, zd));
  h2[4] = scale(0.5f * sqrt3, sub(z2, x2));
  const float sqrt5 = 2.2360679774997898f;
  for (int m = 0; m < 5; ++m) output[4 + m] = scale(sqrt5, h2[m]);
  if (l_max == 2) return;

  const Dual3 common = sub(scale(4.0f, y2), x2z2);
  Dual3 h3[7];
  h3[0] = scale(0.9128709291752769f, add(mul(h2[0], zd), mul(h2[4], xd)));
  h3[1] = scale(2.2360679774997898f, mul(h2[0], yd));
  h3[2] = scale(0.6123724356957945f, mul(common, xd));
  h3[3] = scale(0.5f, mul(yd, sub(scale(2.0f, y2), scale(3.0f, x2z2))));
  h3[4] = scale(0.6123724356957945f, mul(zd, common));
  h3[5] = scale(2.2360679774997898f, mul(h2[4], yd));
  h3[6] = scale(0.9128709291752769f, sub(mul(h2[4], zd), mul(h2[0], xd)));
  const float sqrt7 = 2.6457513105737893f;
  for (int m = 0; m < 7; ++m) output[9 + m] = scale(sqrt7, h3[m]);
  if (l_max == 3) return;

  Dual3 h4[9];
  h4[0] = scale(0.935414346693485f, add(mul(h3[0], zd), mul(h3[6], xd)));
  h4[1] = add(
      scale(0.661437827766148f, mul(h3[0], yd)),
      add(scale(0.810092587300982f, mul(h3[1], zd)),
          scale(0.810092587300983f, mul(h3[5], xd))));
  h4[2] = add(
      add(scale(-0.176776695296637f, mul(h3[0], zd)),
          scale(0.866025403784439f, mul(h3[1], yd))),
      add(add(scale(0.684653196881458f, mul(h3[2], zd)),
              scale(0.684653196881457f, mul(h3[4], xd))),
          scale(0.176776695296637f, mul(h3[6], xd))));
  h4[3] = add(
      add(scale(-0.306186217847897f, mul(h3[1], zd)),
          scale(0.968245836551855f, mul(h3[2], yd))),
      add(scale(0.790569415042095f, mul(h3[3], xd)),
          scale(0.306186217847897f, mul(h3[5], xd))));
  h4[4] = add(add(scale(-0.612372435695795f, mul(h3[2], xd)), mul(h3[3], yd)),
              scale(-0.612372435695795f, mul(h3[4], zd)));
  h4[5] = add(
      add(scale(-0.306186217847897f, mul(h3[1], xd)),
          scale(0.790569415042096f, mul(h3[3], zd))),
      add(scale(0.968245836551854f, mul(h3[4], yd)),
          scale(-0.306186217847897f, mul(h3[5], zd))));
  h4[6] = add(
      add(scale(-0.176776695296637f, mul(h3[0], xd)),
          scale(-0.684653196881457f, mul(h3[2], xd))),
      add(add(scale(0.684653196881457f, mul(h3[4], zd)),
              scale(0.866025403784439f, mul(h3[5], yd))),
          scale(-0.176776695296637f, mul(h3[6], zd))));
  h4[7] = add(
      add(scale(-0.810092587300982f, mul(h3[1], xd)),
          scale(0.810092587300982f, mul(h3[5], zd))),
      scale(0.661437827766148f, mul(h3[6], yd)));
  h4[8] = add(scale(-0.935414346693485f, mul(h3[0], xd)),
              scale(0.935414346693486f, mul(h3[6], zd)));
  for (int m = 0; m < 9; ++m) output[16 + m] = scale(3.0f, h4[m]);
}

__global__ void density_kernel(
    const int64_t* row_ptr,
    const int64_t* neighbors,
    const float* edge_diff,
    const int64_t* atom_types,
    const float* radial_weights,
    float cutoff,
    float radial_prefactor,
    float cutoff_power,
    float inverse_average,
    int num_atoms,
    int num_elements,
    int n_max,
    int l_max,
    int angular_size,
    bool cosine_cutoff,
    float* density) {
  const int atom = blockIdx.x;
  if (atom >= num_atoms) return;
  const int channels = num_elements * n_max;
  extern __shared__ float sums[];
  for (int index = threadIdx.x; index < channels * angular_size;
       index += blockDim.x) {
    sums[index] = 0.0f;
  }
  __syncthreads();

  const int64_t begin = row_ptr[atom];
  const int64_t end = row_ptr[atom + 1];
  for (int64_t edge = begin + threadIdx.x; edge < end; edge += blockDim.x) {
    const float dx = edge_diff[3 * edge];
    const float dy = edge_diff[3 * edge + 1];
    const float dz = edge_diff[3 * edge + 2];
    const float distance = sqrtf(dx * dx + dy * dy + dz * dz);
    if (distance <= 0.0f || distance >= cutoff) continue;
    float radial[kMaxRadial];
    float angular[kMaxAngular];
    curator::radial_basis::evaluate(
        distance, cutoff, radial_prefactor, cutoff_power, cosine_cutoff,
        radial_weights, n_max, radial, nullptr);
    spherical_harmonics(dx / distance, dy / distance, dz / distance, l_max, angular);
    const int species = atom_types[neighbors[edge]];
    for (int n = 0; n < n_max; ++n) {
      const int channel_offset = (species * n_max + n) * angular_size;
      for (int m = 0; m < angular_size; ++m) {
        atomicAdd(sums + channel_offset + m, radial[n] * angular[m]);
      }
    }
  }
  __syncthreads();
  float* atom_density = density + static_cast<int64_t>(atom) * channels * angular_size;
  for (int index = threadIdx.x; index < channels * angular_size;
       index += blockDim.x) {
    atom_density[index] = sums[index] * inverse_average;
  }
}

__global__ void invariant_kernel(
    const float* density,
    const int64_t* atom_types,
    const float* linear_coefficients,
    const float* atomic_bias,
    const int64_t* channel_combinations,
    const int64_t* combination_offsets,
    const int64_t* coupling_indices,
    const float* coupling_values,
    const int64_t* coupling_offsets,
    const int64_t* path_counts,
    const int64_t* feature_offsets,
    int num_atoms,
    int channels,
    int angular_size,
    int correlation,
    int descriptor_dim,
    float* atomic_energy,
    float* invariants,
    float* density_adjoint) {
  const int atom = blockIdx.x * blockDim.x + threadIdx.x;
  if (atom >= num_atoms) return;
  const float* atom_density = density + static_cast<int64_t>(atom) * channels * angular_size;
  float* atom_features = invariants + static_cast<int64_t>(atom) * descriptor_dim;
  float* atom_adjoint = density_adjoint + static_cast<int64_t>(atom) * channels * angular_size;
  for (int index = 0; index < descriptor_dim; ++index) atom_features[index] = 0.0f;
  for (int index = 0; index < channels * angular_size; ++index) {
    atom_adjoint[index] = 0.0f;
  }

  const int type = atom_types[atom];
  const float* coefficients = linear_coefficients + static_cast<int64_t>(type) * descriptor_dim;
  float energy = atomic_bias[type];
  for (int order = 1; order <= correlation; ++order) {
    const int combination_begin = combination_offsets[order - 1];
    const int combination_end = combination_offsets[order];
    const int coupling_begin = coupling_offsets[order - 1];
    const int coupling_end = coupling_offsets[order];
    const int paths = path_counts[order - 1];
    const int feature_begin = feature_offsets[order - 1];
    for (int combination = combination_begin; combination < combination_end;
         ++combination) {
      const int local_combination = combination - combination_begin;
      const int64_t* selected = channel_combinations + 4 * combination;
      for (int entry = coupling_begin; entry < coupling_end; ++entry) {
        const int64_t* indices = coupling_indices + 5 * entry;
        const int path = indices[4];
        const int feature = feature_begin + local_combination * paths + path;
        float term = coupling_values[entry];
        for (int factor = 0; factor < order; ++factor) {
          term *= atom_density[selected[factor] * angular_size + indices[factor]];
        }
        atom_features[feature] += term;
        energy += coefficients[feature] * term;
        for (int factor = 0; factor < order; ++factor) {
          float derivative = coupling_values[entry] * coefficients[feature];
          for (int other = 0; other < order; ++other) {
            if (other == factor) continue;
            derivative *= atom_density[
                selected[other] * angular_size + indices[other]];
          }
          atom_adjoint[selected[factor] * angular_size + indices[factor]] += derivative;
        }
      }
    }
  }
  atomic_energy[atom] = energy;
}

__global__ void force_kernel(
    const int64_t* centers,
    const int64_t* neighbors,
    const float* edge_diff,
    const int64_t* atom_types,
    const float* radial_weights,
    const float* density_adjoint,
    float cutoff,
    float radial_prefactor,
    float cutoff_power,
    float inverse_average,
    int64_t num_edges,
    const int64_t* active_edges,
    int channels,
    int n_max,
    int l_max,
    int angular_size,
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
  const float dx = edge_diff[3 * edge];
  const float dy = edge_diff[3 * edge + 1];
  const float dz = edge_diff[3 * edge + 2];
  const float distance = sqrtf(dx * dx + dy * dy + dz * dz);
  float gx = 0.0f;
  float gy = 0.0f;
  float gz = 0.0f;
  if (distance > 0.0f && distance < cutoff) {
    const float ux = dx / distance;
    const float uy = dy / distance;
    const float uz = dz / distance;
    float radial[kMaxRadial];
    float radial_derivative[kMaxRadial];
    Dual3 angular[kMaxAngular];
    curator::radial_basis::evaluate(
        distance, cutoff, radial_prefactor, cutoff_power, cosine_cutoff,
        radial_weights, n_max, radial, radial_derivative);
    spherical_harmonics_dual(ux, uy, uz, l_max, angular);
    const int species = atom_types[neighbor];
    const float* atom_adjoint =
        density_adjoint + center * channels * angular_size;
    for (int n = 0; n < n_max; ++n) {
      const int channel = species * n_max + n;
      for (int degree = 0; degree <= l_max; ++degree) {
        const int begin = degree * degree;
        const int width = 2 * degree + 1;
        for (int local_m = 0; local_m < width; ++local_m) {
          const int m = begin + local_m;
          const float adjoint = inverse_average *
              atom_adjoint[channel * angular_size + m];
          const Dual3 harmonic = angular[m];
          const float tangent_x =
              (harmonic.dx - degree * harmonic.value * ux) / distance;
          const float tangent_y =
              (harmonic.dy - degree * harmonic.value * uy) / distance;
          const float tangent_z =
              (harmonic.dz - degree * harmonic.value * uz) / distance;
          gx += adjoint * (radial_derivative[n] * harmonic.value * ux
                           + radial[n] * tangent_x);
          gy += adjoint * (radial_derivative[n] * harmonic.value * uy
                           + radial[n] * tangent_y);
          gz += adjoint * (radial_derivative[n] * harmonic.value * uz
                           + radial[n] * tangent_z);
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
  atomicAdd(
      grad_linear_coefficients + static_cast<int64_t>(type) * descriptor_dim + feature,
      upstream * invariants[task]);
  if (feature == 0) atomicAdd(grad_atomic_bias + type, upstream);
}

}  // namespace

std::vector<torch::Tensor> ace_forward_cuda(
    const torch::Tensor& row_ptr,
    const torch::Tensor& centers,
    const torch::Tensor& neighbors,
    const torch::Tensor& edge_diff,
    const torch::Tensor& atom_types,
    const torch::Tensor& radial_weights,
    const torch::Tensor& linear_coefficients,
    const torch::Tensor& atomic_bias,
    const torch::Tensor& channel_combinations,
    const torch::Tensor& combination_offsets,
    const torch::Tensor& coupling_indices,
    const torch::Tensor& coupling_values,
    const torch::Tensor& coupling_offsets,
    const torch::Tensor& path_counts,
    const torch::Tensor& feature_offsets,
    int64_t num_local,
    double cutoff,
    double radial_prefactor,
    double cutoff_power,
    double average_neighbors,
    int64_t n_max,
    int64_t l_max,
    int64_t correlation,
    bool cosine_cutoff,
    bool compute_atomic_forces) {
  c10::cuda::CUDAGuard device_guard(edge_diff.device());
  TORCH_CHECK(num_local >= 0 && num_local <= std::numeric_limits<int>::max()
              && edge_diff.size(0) <= std::numeric_limits<int>::max(),
              "Descriptor graph exceeds native row or edge capacity");
  const int num_atoms = num_local;
  const int64_t num_force_atoms = compute_atomic_forces ? atom_types.numel() : 0;
  const int64_t num_edges = edge_diff.size(0);
  const int num_elements = linear_coefficients.size(0);
  const int channels = num_elements * n_max;
  const int angular_size = (l_max + 1) * (l_max + 1);
  const int descriptor_dim = linear_coefficients.size(1);

  const auto options = edge_diff.options();
  auto density = torch::empty({num_atoms, channels, angular_size}, options);
  auto density_adjoint = torch::empty_like(density);
  auto invariants = torch::empty({num_atoms, descriptor_dim}, options);
  auto atomic_energy = torch::empty({num_atoms}, options);
  auto edge_gradient = torch::empty_like(edge_diff);
  auto forces = torch::zeros({num_force_atoms, 3}, options);

  const int threads = 128;
  const int atom_blocks = (num_local + threads - 1) / threads;
  const int edge_blocks = (num_edges + threads - 1) / threads;
  const int density_threads = 64;
  const int shared_bytes = channels * angular_size * sizeof(float);
  const auto* device_properties =
      at::cuda::getDeviceProperties(edge_diff.device().index());
  TORCH_CHECK(shared_bytes <= device_properties->sharedMemPerBlock,
              "ACE density needs ", shared_bytes,
              " bytes of shared memory, but the device limit is ",
              device_properties->sharedMemPerBlock);
  const auto stream = at::cuda::getCurrentCUDAStream();

  if (num_atoms > 0) {
    density_kernel<<<num_atoms, density_threads, shared_bytes, stream>>>(
        row_ptr.data_ptr<int64_t>(), neighbors.data_ptr<int64_t>(),
        edge_diff.data_ptr<float>(), atom_types.data_ptr<int64_t>(),
        radial_weights.data_ptr<float>(), static_cast<float>(cutoff),
        static_cast<float>(radial_prefactor), static_cast<float>(cutoff_power),
        static_cast<float>(1.0 / average_neighbors), num_atoms, num_elements,
        n_max, l_max, angular_size, cosine_cutoff, density.data_ptr<float>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    invariant_kernel<<<atom_blocks, threads, 0, stream>>>(
        density.data_ptr<float>(), atom_types.data_ptr<int64_t>(),
        linear_coefficients.data_ptr<float>(), atomic_bias.data_ptr<float>(),
        channel_combinations.data_ptr<int64_t>(),
        combination_offsets.data_ptr<int64_t>(),
        coupling_indices.data_ptr<int64_t>(), coupling_values.data_ptr<float>(),
        coupling_offsets.data_ptr<int64_t>(), path_counts.data_ptr<int64_t>(),
        feature_offsets.data_ptr<int64_t>(), num_atoms, channels, angular_size,
        correlation, descriptor_dim, atomic_energy.data_ptr<float>(),
        invariants.data_ptr<float>(), density_adjoint.data_ptr<float>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }

  if (num_edges > 0) {
    force_kernel<<<edge_blocks, threads, 0, stream>>>(
        centers.data_ptr<int64_t>(), neighbors.data_ptr<int64_t>(),
        edge_diff.data_ptr<float>(), atom_types.data_ptr<int64_t>(),
        radial_weights.data_ptr<float>(), density_adjoint.data_ptr<float>(),
        static_cast<float>(cutoff), static_cast<float>(radial_prefactor),
        static_cast<float>(cutoff_power),
        static_cast<float>(1.0 / average_neighbors), num_edges,
        row_ptr.data_ptr<int64_t>() + num_atoms, channels, n_max,
        l_max, angular_size, cosine_cutoff, edge_gradient.data_ptr<float>(),
        compute_atomic_forces ? forces.data_ptr<float>() : nullptr);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
  return {atomic_energy, edge_gradient, forces, invariants};
}

std::vector<torch::Tensor> ace_energy_backward_cuda(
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
