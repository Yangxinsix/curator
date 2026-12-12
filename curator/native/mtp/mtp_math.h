// Shared by the CUDA evaluator and the CPU numerical tests. Each scalar
// carries one optional directional derivative, never a dense Jacobian.
#pragma once
#include <cmath>
#include <cstdint>

#include "../dual.h"

namespace mtp {
using namespace curator::dual;
constexpr int kMomentSize = 13;
constexpr int kMaxRadial = 32;

struct Basis {
  const float* weights;
  int n_max;
  float cutoff, prefactor, cutoff_power, inverse_average;
  bool cosine_cutoff;
};

template <typename T>
CURATOR_INLINE void envelope(const Basis& basis, T r, T& value, T& derivative) {
  if (basis.cosine_cutoff) {
    const float freq = 3.14159265358979323846f / basis.cutoff;
    value = 0.5f * (cosine(freq * r) + 1.0f);
    derivative = -0.5f * freq * sine(freq * r);
  } else {
    const float p = basis.cutoff_power;
    const T x = r / basis.cutoff;
    const T y = 1.0f - x;
    // Factor the derivative to avoid cancellation as r approaches cutoff.
    const float c = 0.5f * p * (p + 1.0f);
    const T xp = power(x, p - 1.0f);
    if (p == 6.0f) {
      value = y * y * y * (1.0f + x * (3.0f + x * (6.0f
          + x * (10.0f + x * (15.0f + x * 21.0f)))));
    } else {
      value = 1.0f - xp * x * (1.0f + y * (p + c * y));
    }
    derivative = -c * (p + 2.0f) * xp * y * y / basis.cutoff;
  }
}

template <typename T>
CURATOR_INLINE void radial(const Basis& basis, int n, T r, T env, T denv,
                       T& value, T& derivative) {
  const float w = basis.weights[n];
  const float scale = basis.prefactor * w;
  const T angle = w * r;
  T raw, grad;
  if (primal(angle) < 0.05f) {
    // Keep the first two derivatives finite and accurate near zero.
    const T x2 = angle * angle;
    raw = scale * (1.0f + x2 * (-1.0f / 6.0f + x2 * (1.0f / 120.0f - x2 / 5040.0f)));
    grad = scale * w * angle * (-1.0f / 3.0f + x2 * (1.0f / 30.0f - x2 / 840.0f));
  } else {
    raw = basis.prefactor * sine(angle) / r;
    grad = (scale * cosine(angle) - raw) / r;
  }
  value = raw * env;
  derivative = grad * env + raw * denv;
}

// Only the block-per-center float specialization has multiple writers.
// Serial CUDA and host math retain the ordinary (including Dual) addition.
template <bool Shared, typename T>
CURATOR_INLINE void accumulate(T* target, T value) {
#ifdef __CUDACC__
  if constexpr (Shared) {
    atomicAdd(target, value);
    return;
  }
#endif
  *target += value;
}

// In the backward pass d is dL/dF_i - dL/dF_j + dL/d(edge_gradient).
// Differentiate moments M_0, M_1 and M_2 once in that direction.
template <bool Shared = false, typename T>
CURATOR_INLINE void add_edge(const Basis& basis, const T* v, int species, T* moments) {
  const T r2 = v[0] * v[0] + v[1] * v[1] + v[2] * v[2];
  if (primal(r2) <= 0.0f) return;
  const T r = root(r2);
  if (primal(r) >= basis.cutoff) return;
  T env, denv;
  envelope(basis, r, env, denv);
  for (int n = 0; n < basis.n_max; ++n) {
    T value, derivative;
    radial(basis, n, r, env, denv, value, derivative);
    const T w = value * basis.inverse_average;
    T* m = moments + (species * basis.n_max + n) * kMomentSize;
    accumulate<Shared>(m, w);
    for (int i = 0; i < 3; ++i) {
      accumulate<Shared>(m + 1 + i, w * v[i]);
      for (int j = 0; j < 3; ++j) {
        accumulate<Shared>(m + 4 + 3 * i + j, w * v[i] * v[j]);
      }
    }
  }
}

template <typename T>
CURATOR_INLINE T m0(const T* moments, int channel) {
  return moments[channel * kMomentSize];
}

template <typename T>
CURATOR_INLINE T m1(
    const T* moments, int channel, int i) {
  return moments[channel * kMomentSize + 1 + i];
}

template <typename T>
CURATOR_INLINE T m2(
    const T* moments, int channel, int i, int j) {
  return moments[channel * kMomentSize + 4 + 3 * i + j];
}

template <typename T>
CURATOR_INLINE T trace2(
    const T* moments, int channel) {
  return m2(moments, channel, 0, 0) + m2(moments, channel, 1, 1)
      + m2(moments, channel, 2, 2);
}

template <bool Shared = false, typename T>
CURATOR_INLINE void add_m0(
    T* adjoint, int channel, T value) {
  if (adjoint) accumulate<Shared>(adjoint + channel * kMomentSize, value);
}

template <bool Shared = false, typename T>
CURATOR_INLINE void add_m1(
    T* adjoint, int channel, int i, T value) {
  if (adjoint) accumulate<Shared>(adjoint + channel * kMomentSize + 1 + i, value);
}

template <bool Shared = false, typename T>
CURATOR_INLINE void add_m2(
    T* adjoint, int channel, int i, int j, T value) {
  if (adjoint) accumulate<Shared>(adjoint + channel * kMomentSize + 4 + 3 * i + j, value);
}

template <bool Shared = false, typename T>
CURATOR_INLINE void add_trace(
    T* adjoint, int channel, T value) {
  add_m2<Shared>(adjoint, channel, 0, 0, value);
  add_m2<Shared>(adjoint, channel, 1, 1, value);
  add_m2<Shared>(adjoint, channel, 2, 2, value);
}


// One implementation for inference, parameter gradients and edge Hessian
// products. Family indices follow the order in model.mtp._FAMILIES.
template <bool Shared = false, typename T>
CURATOR_INLINE T invariant(const T* atom_moments, T* atom_adjoint,
                       int family, const int64_t* index, T weight) {
  const int a = index[0];
  const int b = index[1];
  const int c = index[2];
  T value = 0.0f;
  if (family == 0) {
    value = m0(atom_moments, a);
    add_m0<Shared>(atom_adjoint, a, weight);
  } else if (family == 1) {
    value = trace2(atom_moments, a);
    add_trace<Shared>(atom_adjoint, a, weight);
  } else if (family == 2) {
    const T x = m0(atom_moments, a);
    const T y = m0(atom_moments, b);
    value = x * y;
    add_m0<Shared>(atom_adjoint, a, weight * y);
    add_m0<Shared>(atom_adjoint, b, weight * x);
  } else if (family == 3) {
    const T x = m0(atom_moments, a);
    const T y = trace2(atom_moments, b);
    value = x * y;
    add_m0<Shared>(atom_adjoint, a, weight * y);
    add_trace<Shared>(atom_adjoint, b, weight * x);
  } else if (family == 4) {
    const T x = trace2(atom_moments, a);
    const T y = trace2(atom_moments, b);
    value = x * y;
    add_trace<Shared>(atom_adjoint, a, weight * y);
    add_trace<Shared>(atom_adjoint, b, weight * x);
  } else if (family == 5) {
    for (int i = 0; i < 3; ++i) {
      const T x = m1(atom_moments, a, i);
      const T y = m1(atom_moments, b, i);
      value += x * y;
      add_m1<Shared>(atom_adjoint, a, i, weight * y);
      add_m1<Shared>(atom_adjoint, b, i, weight * x);
    }
  } else if (family == 6) {
    for (int i = 0; i < 3; ++i) {
      for (int j = 0; j < 3; ++j) {
        const T x = m2(atom_moments, a, i, j);
        const T y = m2(atom_moments, b, i, j);
        value += x * y;
        add_m2<Shared>(atom_adjoint, a, i, j, weight * y);
        add_m2<Shared>(atom_adjoint, b, i, j, weight * x);
      }
    }
  } else if (family == 7) {
    const T x = m0(atom_moments, a);
    const T y = m0(atom_moments, b);
    const T z = m0(atom_moments, c);
    value = x * y * z;
    add_m0<Shared>(atom_adjoint, a, weight * y * z);
    add_m0<Shared>(atom_adjoint, b, weight * x * z);
    add_m0<Shared>(atom_adjoint, c, weight * x * y);
  } else if (family == 8) {
    const T x = m0(atom_moments, a);
    const T y = m0(atom_moments, b);
    const T z = trace2(atom_moments, c);
    value = x * y * z;
    add_m0<Shared>(atom_adjoint, a, weight * y * z);
    add_m0<Shared>(atom_adjoint, b, weight * x * z);
    add_trace<Shared>(atom_adjoint, c, weight * x * y);
  } else if (family == 9) {
    const T x = m0(atom_moments, a);
    const T y = trace2(atom_moments, b);
    const T z = trace2(atom_moments, c);
    value = x * y * z;
    add_m0<Shared>(atom_adjoint, a, weight * y * z);
    add_trace<Shared>(atom_adjoint, b, weight * x * z);
    add_trace<Shared>(atom_adjoint, c, weight * x * y);
  } else if (family == 10) {
    const T x = trace2(atom_moments, a);
    const T y = trace2(atom_moments, b);
    const T z = trace2(atom_moments, c);
    value = x * y * z;
    add_trace<Shared>(atom_adjoint, a, weight * y * z);
    add_trace<Shared>(atom_adjoint, b, weight * x * z);
    add_trace<Shared>(atom_adjoint, c, weight * x * y);
  } else if (family == 11 || family == 12) {
    T dot = 0.0f;
    for (int i = 0; i < 3; ++i) {
      dot += m1(atom_moments, b, i) * m1(atom_moments, c, i);
    }
    const T scalar = family == 11 ? m0(atom_moments, a)
                                      : trace2(atom_moments, a);
    value = scalar * dot;
    if (family == 11) add_m0<Shared>(atom_adjoint, a, weight * dot);
    else add_trace<Shared>(atom_adjoint, a, weight * dot);
    for (int i = 0; i < 3; ++i) {
      add_m1<Shared>(atom_adjoint, b, i,
             weight * scalar * m1(atom_moments, c, i));
      add_m1<Shared>(atom_adjoint, c, i,
             weight * scalar * m1(atom_moments, b, i));
    }
  } else if (family == 13 || family == 14) {
    T frobenius = 0.0f;
    for (int i = 0; i < 3; ++i) {
      for (int j = 0; j < 3; ++j) {
        frobenius += m2(atom_moments, b, i, j)
            * m2(atom_moments, c, i, j);
      }
    }
    const T scalar = family == 13 ? m0(atom_moments, a)
                                      : trace2(atom_moments, a);
    value = scalar * frobenius;
    if (family == 13) add_m0<Shared>(atom_adjoint, a, weight * frobenius);
    else add_trace<Shared>(atom_adjoint, a, weight * frobenius);
    for (int i = 0; i < 3; ++i) {
      for (int j = 0; j < 3; ++j) {
        add_m2<Shared>(atom_adjoint, b, i, j,
               weight * scalar * m2(atom_moments, c, i, j));
        add_m2<Shared>(atom_adjoint, c, i, j,
               weight * scalar * m2(atom_moments, b, i, j));
      }
    }
  } else if (family == 15) {
    for (int i = 0; i < 3; ++i) {
      for (int j = 0; j < 3; ++j) {
        const T left = m1(atom_moments, a, i);
        const T tensor = m2(atom_moments, b, i, j);
        const T right = m1(atom_moments, c, j);
        value += left * tensor * right;
        add_m1<Shared>(atom_adjoint, a, i, weight * tensor * right);
        add_m2<Shared>(atom_adjoint, b, i, j, weight * left * right);
        add_m1<Shared>(atom_adjoint, c, j, weight * left * tensor);
      }
    }
  } else if (family == 16) {
    for (int i = 0; i < 3; ++i) {
      for (int j = 0; j < 3; ++j) {
        for (int l = 0; l < 3; ++l) {
          const T x = m2(atom_moments, a, i, j);
          const T y = m2(atom_moments, b, j, l);
          const T z = m2(atom_moments, c, l, i);
          value += x * y * z;
          add_m2<Shared>(atom_adjoint, a, i, j, weight * y * z);
          add_m2<Shared>(atom_adjoint, b, j, l, weight * x * z);
          add_m2<Shared>(atom_adjoint, c, l, i, weight * x * y);
        }
      }
    }
  }
  return value;
}

// Pull the moment adjoint back to a single directed edge. With Dual inputs
// the tangent is the edge gradient of the complete energy and force loss.
template <typename T>
CURATOR_INLINE void edge_adjoint(const Basis& basis, const T* position, int species,
                             const T* atom_adjoint, T* gradient) {
  const T r2 = position[0] * position[0] + position[1] * position[1]
      + position[2] * position[2];
  gradient[0] = gradient[1] = gradient[2] = 0.0f;
  if (primal(r2) <= 0.0f) return;
  const T distance = root(r2);
  if (primal(distance) >= basis.cutoff) return;
  T env, denv;
  envelope(basis, distance, env, denv);
  for (int n = 0; n < basis.n_max; ++n) {
    T value, derivative;
    radial(basis, n, distance, env, denv, value, derivative);
    const T* adjoint = atom_adjoint + (species * basis.n_max + n) * kMomentSize;
    T radial_factor = adjoint[0];
    for (int i = 0; i < 3; ++i) {
      radial_factor += adjoint[1 + i] * position[i];
      for (int j = 0; j < 3; ++j) {
        radial_factor += adjoint[4 + 3 * i + j] * position[i] * position[j];
      }
    }
    for (int p = 0; p < 3; ++p) {
      T geometric = adjoint[1 + p];
      for (int j = 0; j < 3; ++j) {
        geometric += adjoint[4 + 3 * p + j] * position[j]
            + adjoint[4 + 3 * j + p] * position[j];
      }
      gradient[p] += basis.inverse_average *
          (derivative * (position[p] / distance) * radial_factor + value * geometric);
    }
  }
}

}  // namespace mtp
