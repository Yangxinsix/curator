// A single row of the CUDA evaluator, compiled by an ordinary host compiler
// so CPU CI exercises the same moment contractions and their derivatives.
#include "mtp_math.h"
#include <vector>

extern "C" void row(
    int n_edges, int width, int n_max, int channels, float cutoff,
    float prefactor, float power, float inv_average, bool cosine_cutoff,
    const float* weights, const int64_t* species, const float* positions,
    const float* directions, const int64_t* families, const int64_t* indices,
    const float* coefficients, const float* d_coefficients, float* features,
    float* d_features, float* gradient, float* d_gradient) {
  using mtp::Dual;
  const mtp::Basis basis{weights, n_max, cutoff, prefactor, power,
                         inv_average, cosine_cutoff};
  std::vector<Dual> v(3 * n_edges);
  std::vector<Dual> m(channels * mtp::kMomentSize, Dual(0.0f));
  std::vector<Dual> adj(m.size(), Dual(0.0f));
  for (int i = 0; i < 3 * n_edges; ++i) v[i] = Dual(positions[i], directions[i]);
  for (int e = 0; e < n_edges; ++e) {
    mtp::add_edge(basis, v.data() + 3 * e, species[e], m.data());
  }
  for (int k = 0; k < width; ++k) {
    const Dual w(coefficients[k], d_coefficients[k]);
    const Dual inv = mtp::invariant(
        m.data(), adj.data(), families[k], indices + 3 * k, w);
    features[k] = inv.value;
    d_features[k] = inv.tangent;
  }
  for (int e = 0; e < n_edges; ++e) {
    Dual g[3];
    mtp::edge_adjoint(basis, v.data() + 3 * e, species[e], adj.data(), g);
    for (int i = 0; i < 3; ++i) {
      gradient[3 * e + i] = g[i].value;
      d_gradient[3 * e + i] = g[i].tangent;
    }
  }
}
