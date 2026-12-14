#include <torch/extension.h>

#include "nep_cuda.h"

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
  module.def("evaluate_edges", &nep_forward_cuda,
             "NEP atomic energies and edge gradients over explicit local rows");
  module.def("evaluate", &nep_evaluate_cuda, "Analytic NEP evaluation and mixed backward");
}
