// Exercise the same functions as the CUDA kernels without CUDA or a Torch C++
// build. The driver provides a validated and sorted CSR and initialized arrays.
#include "nep/nep_math.h"
#include <vector>

using namespace nep;

template <class T>
void run(const Shape& s, int n, const int64_t* rows, const int64_t* neighbors,
         const float* diff, const int64_t* types, Weights w, Upstream up, Gradients grads,
         float* energy, float* hidden, float* edge_grad) {
  for (int i = 0; i < n; ++i) {
    std::vector<T> sums(s.radial + s.angular * s.harmonics, T(0.0f));
    std::vector<T> descriptor(s.features), dd(s.features), drho(s.angular * s.harmonics);
    auto edge = [&](int e) {
      const int j = neighbors[e];
      return geometry<T>(diff, e, i, j, types[i] * s.elements + types[j], up);
    };
    for (int e = rows[i]; e < rows[i + 1]; ++e) add_neighbor(s, w, edge(e), sums.data());
    for (auto& x : sums) x = x * s.inverse_average;
    for (int c = 0; c < s.radial; ++c) descriptor[c] = sums[c];
    const T* density = sums.data() + s.radial;
    for (int c = 0; c < s.angular; ++c) {
      invariants(s, w.q, c, density + c * s.harmonics, descriptor.data());
    }
    readout(s, w, i, types[i], descriptor.data(), up, grads, energy, hidden, dd.data());
    for (int c = 0; c < s.angular; ++c) {
      pullback(s, w.q, c, density + c * s.harmonics, descriptor.data(), dd.data(),
               drho.data() + c * s.harmonics);
    }
    for (int e = rows[i]; e < rows[i + 1]; ++e) {
      if (edge_grad && !grads.angular && s.angular == 7) {
        edge_backward<7>(s, w, edge(e), dd.data(), drho.data(), grads, edge_grad + 3 * e);
      } else {
        edge_backward(s, w, edge(e), dd.data(), drho.data(), grads,
                      edge_grad ? edge_grad + 3 * e : nullptr);
      }
    }
  }
}

extern "C" void probe(int elements, int radial, int angular, int nr, int na, int degree,
                      int hidden, int n, float cutoff, float angular_cutoff, float avg,
                      bool q222, bool q1111, bool typewise, const int64_t* rows,
                      const int64_t* neighbors, const float* diff, const int64_t* types,
                      const float** p, const float** u, float** g, float* energy,
                      float* features, float* edge_grad) {
  Shape s{elements, radial, angular, nr, na, degree, degree * (degree + 2),
          radial + angular * (degree + q222 + q1111), hidden, cutoff, angular_cutoff,
          1.0f / avg, q222, q1111, typewise};
  Weights w{p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7]};
  Gradients grads{g[0], g[1], g[2], g[3], g[4], g[5], g[6]};
  Upstream up{u[0], u[1], u[2], u[3]};
  if (up.edges || up.forces) {
    run<Dual>(s, n, rows, neighbors, diff, types, w, up, grads, energy, features, edge_grad);
  } else {
    run<float>(s, n, rows, neighbors, diff, types, w, up, grads, energy, features, edge_grad);
  }
}
