#include <torch/extension.h>

#include <algorithm>
#include <cmath>
#include <vector>

#include "dpa4c_cuda.h"

namespace {

void check_cuda_contiguous(const torch::Tensor& tensor, const char* name) {
  TORCH_CHECK(tensor.is_cuda(), name, " must be a CUDA tensor");
  TORCH_CHECK(tensor.is_contiguous(), name, " must be contiguous");
}

template <bool EdgeOnly>
std::vector<torch::Tensor> forward(
    const torch::Tensor& row_ptr,
    const torch::Tensor& centers,
    const torch::Tensor& neighbors,
    const torch::Tensor& edge_diff,
    const torch::Tensor& atom_types,
    const torch::Tensor& radial_table,
    const torch::Tensor& pair_scale,
    const torch::Tensor& pair_shift,
    const torch::Tensor& type_embedding,
    const torch::Tensor& alignment_1,
    const torch::Tensor& alignment_2,
    const torch::Tensor& projection_1,
    const torch::Tensor& projection_2,
    const torch::Tensor& bispectrum_degrees,
    const torch::Tensor& bispectrum_indices,
    const torch::Tensor& bispectrum_scale,
    const torch::Tensor& calibration_mean,
    const torch::Tensor& calibration_inv_std,
    const torch::Tensor& readout_weights,
    const torch::Tensor& readout_biases,
    const torch::Tensor& atomic_bias,
    int64_t num_local,
    double cutoff,
    double table_step,
    const std::vector<int64_t>& readout_dims,
    int64_t readout_activation) {
  const std::vector<std::pair<const torch::Tensor*, const char*>> tensors = {
      {&row_ptr, "row_ptr"},
      {&centers, "centers"},
      {&neighbors, "neighbors"},
      {&edge_diff, "edge_diff"},
      {&atom_types, "atom_types"},
      {&radial_table, "radial_table"},
      {&pair_scale, "pair_scale"},
      {&pair_shift, "pair_shift"},
      {&type_embedding, "type_embedding"},
      {&alignment_1, "alignment_1"},
      {&alignment_2, "alignment_2"},
      {&projection_1, "projection_1"},
      {&projection_2, "projection_2"},
      {&bispectrum_degrees, "bispectrum_degrees"},
      {&bispectrum_indices, "bispectrum_indices"},
      {&bispectrum_scale, "bispectrum_scale"},
      {&calibration_mean, "calibration_mean"},
      {&calibration_inv_std, "calibration_inv_std"},
      {&readout_weights, "readout_weights"},
      {&readout_biases, "readout_biases"},
      {&atomic_bias, "atomic_bias"},
  };
  const auto device = edge_diff.device();
  for (const auto& item : tensors) {
    check_cuda_contiguous(*item.first, item.second);
    TORCH_CHECK(item.first->device() == device, item.second, " must be on ", device);
  }
  for (const auto* tensor : {&row_ptr, &centers, &neighbors, &atom_types,
                             &bispectrum_degrees, &bispectrum_indices}) {
    TORCH_CHECK(tensor->scalar_type() == torch::kInt64,
                "DPA4C index tensors must be int64");
  }
  for (const auto* tensor : {&edge_diff, &radial_table, &pair_scale,
                             &pair_shift, &type_embedding, &alignment_1,
                             &alignment_2, &projection_1, &projection_2,
                             &bispectrum_scale, &calibration_mean,
                             &calibration_inv_std, &readout_weights,
                             &readout_biases, &atomic_bias}) {
    TORCH_CHECK(tensor->scalar_type() == torch::kFloat32,
                "native DPA4C requires float32 floating tensors");
  }
  TORCH_CHECK(edge_diff.dim() == 2 && edge_diff.size(1) == 3,
              "edge_diff must have shape [edges, 3]");
  TORCH_CHECK(row_ptr.dim() == 1 && centers.dim() == 1 && neighbors.dim() == 1 &&
                  atom_types.dim() == 1, "Expected one-dimensional DPA4C indices");
  TORCH_CHECK(centers.numel() == edge_diff.size(0) &&
                  neighbors.numel() == edge_diff.size(0),
              "edge indices and edge_diff must contain the same number of edges");
  TORCH_CHECK(num_local >= 0 && num_local <= atom_types.numel(),
              "num_local is outside the atom array");
  TORCH_CHECK(row_ptr.numel() == num_local + 1,
              "row_ptr must have one entry per local atom plus one");
  TORCH_CHECK(cutoff > 0.0 && table_step > 0.0 && std::isfinite(cutoff) &&
                  std::isfinite(table_step),
              "cutoff and table_step must be positive");
  TORCH_CHECK(radial_table.dim() == 3 && radial_table.size(2) == 3 &&
                  radial_table.size(0) >= 2,
              "radial_table must have shape [knots, channels, 3]");
  const int64_t channels = radial_table.size(1);
  TORCH_CHECK(channels == 8,
              "native DPA4C v1 supports the Nano channels=8 profile");
  TORCH_CHECK(std::abs((radial_table.size(0) - 1) * table_step - cutoff) <=
                  1.0e-5 * std::max(1.0, cutoff),
              "radial_table must cover [0, cutoff] exactly");
  TORCH_CHECK(type_embedding.dim() == 2 && type_embedding.size(1) == channels,
              "type_embedding must have shape [types, channels]");
  const int64_t type_count = type_embedding.size(0);
  TORCH_CHECK(pair_scale.sizes() ==
                  torch::IntArrayRef({type_count, type_count, channels}) &&
                  pair_shift.sizes() == pair_scale.sizes(),
              "pair tables must have shape [types, types, channels]");
  TORCH_CHECK(alignment_1.dim() == 2 &&
                  alignment_1.size(0) == alignment_1.size(1) &&
                  alignment_2.dim() == 2 &&
                  alignment_2.size(0) == alignment_2.size(1),
              "alignment matrices must be square");
  const int64_t c1 = alignment_1.size(0);
  const int64_t c2 = alignment_2.size(0);
  TORCH_CHECK(c1 == 4 && c2 == 4,
              "native DPA4C v1 requires Nano angular widths C1=C2=4");
  TORCH_CHECK(projection_1.dim() == 2 && projection_1.size(0) == c1 &&
                  projection_2.dim() == 2 && projection_2.size(0) == c2,
              "projection matrices have incompatible shapes");
  const int64_t k1 = projection_1.size(1);
  const int64_t k2 = projection_2.size(1);
  TORCH_CHECK(k1 == 4 && k2 == 2,
              "native DPA4C v1 requires Nano probe ranks K1=4,K2=2");
  TORCH_CHECK(bispectrum_indices.dim() == 2 &&
                  bispectrum_indices.size(1) == 3 &&
                  bispectrum_degrees.numel() == bispectrum_indices.size(0) &&
                  bispectrum_scale.numel() == bispectrum_indices.size(0),
              "bispectrum metadata has incompatible shapes");
  const int64_t descriptor_dim =
      2 * channels + c1 * (c1 + 1) / 2 + c2 * (c2 + 1) / 2 +
      bispectrum_indices.size(0) + k1 * k2 + 2;
  TORCH_CHECK(calibration_mean.numel() == descriptor_dim &&
                  calibration_inv_std.numel() == descriptor_dim,
              "calibration vectors do not match the descriptor width");
  TORCH_CHECK(descriptor_dim == 70 && bispectrum_indices.size(0) == 24,
              "native DPA4C v1 requires the 70-component Nano descriptor");
  TORCH_CHECK(readout_dims == std::vector<int64_t>({70, 96, 96, 96, 1}) &&
                  readout_weights.numel() == 25248 &&
                  readout_biases.numel() == 289,
              "native DPA4C v1 requires readout dimensions [70,96,96,96,1]");
  TORCH_CHECK(atomic_bias.numel() == type_count,
              "atomic_bias must contain one value per type");
  TORCH_CHECK(readout_activation == 0,
              "native DPA4C v1 supports only SiLU readout activation");
  return dpa4c_forward_cuda(
      row_ptr, centers, neighbors, edge_diff, atom_types, radial_table,
      pair_scale, pair_shift, type_embedding, alignment_1, alignment_2,
      projection_1, projection_2, bispectrum_degrees, bispectrum_indices,
      bispectrum_scale, calibration_mean, calibration_inv_std,
      readout_weights, readout_biases, atomic_bias, num_local, cutoff,
      table_step, readout_dims, readout_activation, !EdgeOnly);
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
  module.def("forward", &forward<false>, "DPA4C native CUDA forward");
  module.def("evaluate_edges", &forward<true>, "DPA4C Nano edge gradients for external scatter");
}
