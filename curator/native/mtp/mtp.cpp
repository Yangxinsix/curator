#include <torch/extension.h>

#include <vector>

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
    bool need_edge);

std::vector<torch::Tensor> mtp_energy_backward_cuda(
    const torch::Tensor& atom_types,
    const torch::Tensor& invariants,
    const torch::Tensor& grad_atomic_energy,
    const torch::Tensor& linear_coefficients,
    const torch::Tensor& atomic_bias);

namespace {

void check_cuda_contiguous(const torch::Tensor& tensor, const char* name) {
  TORCH_CHECK(tensor.is_cuda(), name, " must be a CUDA tensor");
  TORCH_CHECK(tensor.is_contiguous(), name, " must be contiguous");
}

std::vector<torch::Tensor> mtp_forward(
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
    bool need_edge) {
  const std::vector<std::pair<const torch::Tensor*, const char*>> tensors = {
      {&row_ptr, "row_ptr"},
      {&centers, "centers"},
      {&neighbors, "neighbors"},
      {&edge_diff, "edge_diff"},
      {&atom_types, "atom_types"},
      {&radial_weights, "radial_weights"},
      {&linear_coefficients, "linear_coefficients"},
      {&atomic_bias, "atomic_bias"},
      {&families, "families"},
      {&basis_indices, "basis_indices"},
  };
  const auto device = edge_diff.device();
  for (const auto& item : tensors) {
    check_cuda_contiguous(*item.first, item.second);
    TORCH_CHECK(item.first->device() == device, item.second, " must be on ", device);
  }
  TORCH_CHECK(edge_diff.scalar_type() == torch::kFloat32 &&
                  radial_weights.scalar_type() == torch::kFloat32 &&
                  linear_coefficients.scalar_type() == torch::kFloat32 &&
                  atomic_bias.scalar_type() == torch::kFloat32,
              "native MTP currently supports float32 tensors");
  for (const auto* tensor : {&row_ptr, &centers, &neighbors, &atom_types,
                             &families, &basis_indices}) {
    TORCH_CHECK(tensor->scalar_type() == torch::kInt64,
                "MTP index tensors must be int64");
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
              "native MTP supports 1 <= n_max <= 32");
  TORCH_CHECK(linear_coefficients.dim() == 2 && atomic_bias.dim() == 1 &&
                  linear_coefficients.size(0) == atomic_bias.numel(),
              "MTP readout tensors have invalid shapes");
  TORCH_CHECK(families.dim() == 1 &&
                  families.numel() == linear_coefficients.size(1),
              "MTP family metadata has the wrong shape");
  TORCH_CHECK(basis_indices.dim() == 2 && basis_indices.size(1) == 3 &&
                  basis_indices.size(0) == linear_coefficients.size(1),
              "MTP basis index metadata has the wrong shape");

  TORCH_CHECK(radial_weights.numel() == n_max && atom_types.dim() == 1,
              "MTP basis and types have invalid shapes");
  TORCH_CHECK(atom_types.numel() <= INT_MAX / 3 && edge_diff.size(0) <= INT_MAX / 3 &&
                  families.numel() <= INT_MAX / 3,
              "native MTP graph or descriptor exceeds its indexing range");
  if (!upstream.empty()) {
    const int64_t counts[] = {num_local, edge_diff.numel(), atom_types.numel() * 3,
                              num_local * linear_coefficients.size(1)};
    TORCH_CHECK(upstream.size() == 4, "MTP backward expects four output gradients");
    for (int i = 0; i < 4; ++i) {
      const auto& tensor = upstream[i];
      check_cuda_contiguous(tensor, "output gradient");
      TORCH_CHECK(tensor.device() == device && tensor.scalar_type() == torch::kFloat32 &&
                      (!tensor.numel() || tensor.numel() == counts[i]),
                  "invalid MTP output gradient ", i);
    }
  }

  return mtp_forward_cuda(
      row_ptr, centers, neighbors, edge_diff, atom_types, radial_weights,
      linear_coefficients, atomic_bias, families, basis_indices, num_local,
      cutoff, radial_prefactor, cutoff_power, average_neighbors, n_max,
      cosine_cutoff, upstream, need_edge);
}

std::vector<torch::Tensor> mtp_energy_backward(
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
              "native MTP backward requires float32 tensors");
  TORCH_CHECK(invariants.dim() == 2 &&
                  invariants.size(1) == linear_coefficients.size(1),
              "invariants and linear coefficients have incompatible shapes");
  TORCH_CHECK(atom_types.numel() >= invariants.size(0) &&
                  grad_atomic_energy.numel() == invariants.size(0),
              "atom types, invariants, and upstream gradient have incompatible shapes");
  TORCH_CHECK(linear_coefficients.dim() == 2 && atomic_bias.dim() == 1 &&
                  linear_coefficients.size(0) == atomic_bias.numel(),
              "MTP readout tensors have invalid shapes");
  return mtp_energy_backward_cuda(
      atom_types, invariants, grad_atomic_energy, linear_coefficients,
      atomic_bias);
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
  module.def("evaluate", &mtp_forward,
             "Linear MTP evaluation and mixed force backward");
  module.def("energy_backward", &mtp_energy_backward,
             "Analytic linear MTP energy-loss parameter backward");
}
