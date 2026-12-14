#include <torch/extension.h>

#include <vector>

#include "cace_cuda.h"

namespace {

void check_cuda_contiguous(const torch::Tensor& tensor, const char* name) {
  TORCH_CHECK(tensor.is_cuda(), name, " must be a CUDA tensor");
  TORCH_CHECK(tensor.is_contiguous(), name, " must be contiguous");
}

void check_inputs(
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
    double average_neighbors,
    int64_t num_raw_radial,
    int64_t num_radial,
    int64_t l_max,
    int64_t num_angular_features) {
  const std::vector<std::pair<const torch::Tensor*, const char*>> tensors = {
      {&row_ptr, "row_ptr"},
      {&centers, "centers"},
      {&neighbors, "neighbors"},
      {&edge_diff, "edge_diff"},
      {&atom_types, "atom_types"},
      {&radial_weights, "radial_weights"},
      {&element_embedding, "element_embedding"},
      {&radial_mixing, "radial_mixing"},
      {&cartesian_exponents, "cartesian_exponents"},
      {&angular_degrees, "angular_degrees"},
      {&term_indices, "term_indices"},
      {&term_weights, "term_weights"},
      {&term_outputs, "term_outputs"},
      {&term_orders, "term_orders"},
  };
  const auto device = edge_diff.device();
  for (const auto& item : tensors) {
    check_cuda_contiguous(*item.first, item.second);
    TORCH_CHECK(item.first->device() == device, item.second, " must be on ", device);
  }
  TORCH_CHECK(edge_diff.scalar_type() == torch::kFloat32 &&
                  radial_weights.scalar_type() == torch::kFloat32 &&
                  element_embedding.scalar_type() == torch::kFloat32 &&
                  radial_mixing.scalar_type() == torch::kFloat32 &&
                  term_weights.scalar_type() == torch::kFloat32,
              "native CACE requires float32 floating-point tensors");
  for (const auto* tensor : {&row_ptr, &centers, &neighbors, &atom_types,
                             &cartesian_exponents, &angular_degrees,
                             &term_indices, &term_outputs, &term_orders}) {
    TORCH_CHECK(tensor->scalar_type() == torch::kInt64,
                "CACE index tensors must be int64");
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
  TORCH_CHECK(num_raw_radial >= 1 && num_raw_radial <= 32 &&
                  num_radial >= 1 && num_radial <= 32,
              "native CACE supports radial dimensions from 1 to 32");
  TORCH_CHECK(l_max >= 0 && l_max <= 4,
              "native CACE supports 0 <= l_max <= 4");
  TORCH_CHECK(element_embedding.dim() == 2 &&
                  element_embedding.size(1) >= 1 &&
                  element_embedding.size(1) <= 4,
              "element_embedding must have shape [elements, 1..4]");
  const int64_t channels =
      element_embedding.size(1) * element_embedding.size(1);
  TORCH_CHECK(radial_weights.numel() == num_raw_radial,
              "radial weight count does not match num_raw_radial");
  TORCH_CHECK(radial_mixing.dim() == 4 &&
                  radial_mixing.size(0) == channels &&
                  radial_mixing.size(1) == l_max + 1 &&
                  radial_mixing.size(2) == num_raw_radial &&
                  radial_mixing.size(3) == num_radial,
              "radial_mixing has an invalid shape");
  TORCH_CHECK(cartesian_exponents.dim() == 2 &&
                  cartesian_exponents.size(1) == 3 &&
                  cartesian_exponents.size(0) <= 35 &&
                  angular_degrees.numel() == cartesian_exponents.size(0),
              "Cartesian angular metadata has an invalid shape");
  TORCH_CHECK(term_indices.dim() == 2 && term_indices.size(1) == 4 &&
                  term_indices.size(0) == term_weights.numel() &&
                  term_indices.size(0) == term_outputs.numel() &&
                  term_indices.size(0) == term_orders.numel(),
              "contraction metadata has incompatible shapes");
  TORCH_CHECK(num_angular_features >= 1,
              "num_angular_features must be positive");
}

std::vector<torch::Tensor> descriptor(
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
  check_inputs(
      row_ptr, centers, neighbors, edge_diff, atom_types, radial_weights,
      element_embedding, radial_mixing, cartesian_exponents, angular_degrees,
      term_indices, term_weights, term_outputs, term_orders, num_local, cutoff,
      average_neighbors, num_raw_radial, num_radial, l_max,
      num_angular_features);
  return cace_descriptor_cuda(
      row_ptr, centers, neighbors, edge_diff, atom_types, radial_weights,
      element_embedding, radial_mixing, cartesian_exponents, angular_degrees,
      term_indices, term_weights, term_outputs, term_orders, num_local, cutoff,
      radial_prefactor, cutoff_power, average_neighbors, num_raw_radial,
      num_radial, l_max, num_angular_features, cosine_cutoff);
}

template <bool AtomicForces>
std::vector<torch::Tensor> geometry_backward(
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
    const torch::Tensor& descriptor_adjoint) {
  check_inputs(
      row_ptr, centers, neighbors, edge_diff, atom_types, radial_weights,
      element_embedding, radial_mixing, cartesian_exponents, angular_degrees,
      term_indices, term_weights, term_outputs, term_orders, num_local, cutoff,
      average_neighbors, num_raw_radial, num_radial, l_max,
      num_angular_features);
  check_cuda_contiguous(density, "density");
  check_cuda_contiguous(descriptor_adjoint, "descriptor_adjoint");
  TORCH_CHECK(density.device() == edge_diff.device() &&
                  descriptor_adjoint.device() == edge_diff.device(),
              "backward tensors must be on the edge device");
  TORCH_CHECK(density.scalar_type() == torch::kFloat32 &&
                  descriptor_adjoint.scalar_type() == torch::kFloat32,
              "native CACE backward requires float32 tensors");
  const int64_t channels =
      element_embedding.size(1) * element_embedding.size(1);
  const int64_t monomials = cartesian_exponents.size(0);
  TORCH_CHECK(density.sizes() ==
                  torch::IntArrayRef({num_local, channels, num_radial, monomials}),
              "density has an invalid shape");
  TORCH_CHECK(descriptor_adjoint.sizes() == torch::IntArrayRef(
                  {num_local, channels * num_radial * num_angular_features}),
              "descriptor_adjoint has an invalid shape");
  return cace_geometry_backward_cuda(
      row_ptr, centers, neighbors, edge_diff, atom_types, radial_weights,
      element_embedding, radial_mixing, cartesian_exponents, angular_degrees,
      term_indices, term_weights, term_outputs, term_orders, num_local, cutoff,
      radial_prefactor, cutoff_power, average_neighbors, num_raw_radial,
      num_radial, l_max, num_angular_features, cosine_cutoff, density,
      descriptor_adjoint, AtomicForces);
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
  module.def("descriptor", &descriptor, "Native CACE descriptor evaluation");
  module.def("geometry_backward_edges", &geometry_backward<false>,
             "Evaluate CACE edge gradients without atomic scatter");
  module.def("geometry_backward", &geometry_backward<true>,
             "Native CACE edge-gradient and force evaluation");
}
