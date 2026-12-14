#include <torch/extension.h>

#include <vector>

#include "ace_cuda.h"

namespace {

void check_cuda_contiguous(const torch::Tensor& tensor, const char* name) {
  TORCH_CHECK(tensor.is_cuda(), name, " must be a CUDA tensor");
  TORCH_CHECK(tensor.is_contiguous(), name, " must be contiguous");
}

template <bool AtomicForces>
std::vector<torch::Tensor> ace_forward(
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
    bool cosine_cutoff) {
  const std::vector<std::pair<const torch::Tensor*, const char*>> tensors = {
      {&row_ptr, "row_ptr"},
      {&centers, "centers"},
      {&neighbors, "neighbors"},
      {&edge_diff, "edge_diff"},
      {&atom_types, "atom_types"},
      {&radial_weights, "radial_weights"},
      {&linear_coefficients, "linear_coefficients"},
      {&atomic_bias, "atomic_bias"},
      {&channel_combinations, "channel_combinations"},
      {&combination_offsets, "combination_offsets"},
      {&coupling_indices, "coupling_indices"},
      {&coupling_values, "coupling_values"},
      {&coupling_offsets, "coupling_offsets"},
      {&path_counts, "path_counts"},
      {&feature_offsets, "feature_offsets"},
  };
  const auto device = edge_diff.device();
  for (const auto& item : tensors) {
    check_cuda_contiguous(*item.first, item.second);
    TORCH_CHECK(item.first->device() == device, item.second, " must be on ", device);
  }

  TORCH_CHECK(edge_diff.scalar_type() == torch::kFloat32,
              "native ACE currently supports float32 tensors");
  TORCH_CHECK(radial_weights.scalar_type() == torch::kFloat32 &&
                  linear_coefficients.scalar_type() == torch::kFloat32 &&
                  atomic_bias.scalar_type() == torch::kFloat32 &&
                  coupling_values.scalar_type() == torch::kFloat32,
              "all ACE floating point tensors must be float32");
  for (const auto* tensor : {&row_ptr, &centers, &neighbors, &atom_types,
                             &channel_combinations, &combination_offsets,
                             &coupling_indices, &coupling_offsets, &path_counts,
                             &feature_offsets}) {
    TORCH_CHECK(tensor->scalar_type() == torch::kInt64,
                "ACE index tensors must be int64");
  }
  TORCH_CHECK(edge_diff.dim() == 2 && edge_diff.size(1) == 3,
              "edge_diff must have shape [edges, 3]");
  TORCH_CHECK(centers.numel() == edge_diff.size(0) &&
                  neighbors.numel() == edge_diff.size(0),
              "edge indices and edge_diff must contain the same number of edges");
  TORCH_CHECK(num_local >= 0 && num_local <= atom_types.numel(),
              "num_local must be between zero and the number of atom types");
  TORCH_CHECK(row_ptr.numel() == num_local + 1,
              "row_ptr must have one entry per local atom plus one");
  TORCH_CHECK(cutoff > 0.0 && average_neighbors > 0.0,
              "cutoff and average_neighbors must be positive");
  TORCH_CHECK(n_max >= 1 && n_max <= 32,
              "native ACE supports 1 <= n_max <= 32");
  TORCH_CHECK(radial_weights.numel() == n_max, "ACE radial weight count disagrees with n_max");
  TORCH_CHECK(l_max >= 0 && l_max <= 4,
              "native ACE supports 0 <= l_max <= 4");
  TORCH_CHECK(correlation >= 1 && correlation <= 4,
              "native ACE supports correlation from 1 to 4");
  TORCH_CHECK(channel_combinations.dim() == 2 &&
                  channel_combinations.size(1) == 4,
              "channel_combinations must have shape [combinations, 4]");
  TORCH_CHECK(coupling_indices.dim() == 2 && coupling_indices.size(1) == 5,
              "coupling_indices must have shape [nonzero couplings, 5]");
  TORCH_CHECK(coupling_indices.size(0) == coupling_values.numel(),
              "coupling indices and values must have the same length");
  TORCH_CHECK(combination_offsets.numel() == 5 &&
                  coupling_offsets.numel() == 5 && path_counts.numel() == 4 &&
                  feature_offsets.numel() == 5,
              "ACE metadata tensors have invalid shapes");
  TORCH_CHECK(linear_coefficients.dim() == 2 && atomic_bias.dim() == 1 &&
                  linear_coefficients.size(0) == atomic_bias.numel(),
              "ACE readout tensors have invalid shapes");

  return ace_forward_cuda(
      row_ptr, centers, neighbors, edge_diff, atom_types, radial_weights,
      linear_coefficients, atomic_bias, channel_combinations,
      combination_offsets, coupling_indices, coupling_values, coupling_offsets,
      path_counts, feature_offsets, num_local, cutoff, radial_prefactor,
      cutoff_power, average_neighbors, n_max, l_max, correlation,
      cosine_cutoff, AtomicForces);
}

std::vector<torch::Tensor> ace_energy_backward(
    const torch::Tensor& atom_types,
    const torch::Tensor& invariants,
    const torch::Tensor& grad_atomic_energy,
    const torch::Tensor& linear_coefficients,
    const torch::Tensor& atomic_bias) {
  const std::vector<std::pair<const torch::Tensor*, const char*>> tensors = {
      {&atom_types, "atom_types"},
      {&invariants, "invariants"},
      {&grad_atomic_energy, "grad_atomic_energy"},
      {&linear_coefficients, "linear_coefficients"},
      {&atomic_bias, "atomic_bias"},
  };
  const auto device = invariants.device();
  for (const auto& item : tensors) {
    check_cuda_contiguous(*item.first, item.second);
    TORCH_CHECK(item.first->device() == device, item.second, " must be on ", device);
  }
  TORCH_CHECK(atom_types.scalar_type() == torch::kInt64,
              "atom_types must be int64");
  TORCH_CHECK(invariants.scalar_type() == torch::kFloat32 &&
                  grad_atomic_energy.scalar_type() == torch::kFloat32 &&
                  linear_coefficients.scalar_type() == torch::kFloat32 &&
                  atomic_bias.scalar_type() == torch::kFloat32,
              "native ACE backward requires float32 tensors");
  TORCH_CHECK(invariants.dim() == 2 &&
                  invariants.size(1) == linear_coefficients.size(1),
              "invariants and linear coefficients have incompatible shapes");
  TORCH_CHECK(atom_types.numel() >= invariants.size(0) &&
                  grad_atomic_energy.numel() == invariants.size(0),
              "atom types, invariants, and upstream gradient have incompatible shapes");
  TORCH_CHECK(linear_coefficients.dim() == 2 && atomic_bias.dim() == 1 &&
                  linear_coefficients.size(0) == atomic_bias.numel(),
              "ACE readout tensors have invalid shapes");
  return ace_energy_backward_cuda(
      atom_types, invariants, grad_atomic_energy, linear_coefficients,
      atomic_bias);
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
  module.def("evaluate_edges", &ace_forward<false>,
             "Evaluate ACE edge gradients without atomic scatter");
  module.def("forward", &ace_forward<true>, "Analytic linear ACE energy and force evaluation");
  module.def(
      "energy_backward", &ace_energy_backward,
      "Analytic linear ACE energy-loss parameter backward");
}
