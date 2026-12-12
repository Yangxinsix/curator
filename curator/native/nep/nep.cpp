#include <torch/extension.h>

std::vector<at::Tensor> nep_evaluate_cuda(
    const at::Tensor& row_ptr, const at::Tensor& centers, const at::Tensor& neighbors,
    const at::Tensor& diff, const at::Tensor& types, const std::vector<at::Tensor>& weights,
    int64_t num_local, double cutoff, double angular_cutoff, double average_neighbors,
    int64_t degree, bool q222, bool q1111, bool typewise,
    const std::vector<at::Tensor>& upstream, bool need_edge);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
  module.def("evaluate", &nep_evaluate_cuda, "Analytic NEP evaluation and mixed backward");
}
