// Pure CPU/CUDA row math. With T=Dual we differentiate the analytic energy
// gradient once along dL/d(edge_gradient) + dL/dF_center - dL/dF_neighbor.
#pragma once
#include "../dual.h"

namespace nep {
using namespace curator::dual;
constexpr int kMaxBasis = 16;
constexpr int kMaxHidden = 128;
constexpr int kMaxHarmonics = 24;  // l = 1, ..., 4

struct Shape {
  int elements, radial, angular, radial_basis, angular_basis;
  int degree, harmonics, features, hidden;
  float cutoff, angular_cutoff, inverse_average;
  bool q222, q1111, typewise;
};

struct Weights {
  const float *radial, *angular, *hidden, *bias, *type_bias, *output, *offset, *q;
};

struct Gradients {
  float *radial, *angular, *hidden, *bias, *type_bias, *output, *offset;
};

struct Upstream {
  const float *atomic, *edges, *forces, *hidden;
};

CURATOR_INLINE void accumulate(float* p, float value) {
#ifdef __CUDACC__
  atomicAdd(p, value);
#else
  *p += value;
#endif
}

CURATOR_INLINE float activation(float x) { return tanhf(x); }
CURATOR_INLINE Dual activation(Dual x) {
  const float h = tanhf(x.value);
  return {h, x.tangent * (1.0f - h * h)};
}

// For an ordinary backward only the supplied cotangents are needed. For a
// mixed backward seed E with (1, dL/dE) and h with (0, dL/dh). The tangent of
// each pulled-back gradient then contains both first and mixed derivatives.
template <class T>
CURATOR_INLINE T seed(float value, float direction) {
  return T(value, direction);
}
template <>
CURATOR_INLINE float seed<float>(float value, float) { return value; }

template <class T>
CURATOR_INLINE T adjoint(float base, float upstream) { return T(base, upstream); }
template <>
CURATOR_INLINE float adjoint<float>(float, float upstream) { return upstream; }
CURATOR_INLINE float gradient(float x) { return x; }
CURATOR_INLINE float gradient(Dual x) { return x.tangent; }

template <class T>
struct Geometry {
  T r, x, y, z;
  int pair;
};

template <class T>
CURATOR_INLINE Geometry<T> geometry(const float* diff, int edge, int center,
                                    int neighbor, int pair, Upstream up) {
  T v[3];
  for (int axis = 0; axis < 3; ++axis) {
    float direction = up.edges ? up.edges[3 * edge + axis] : 0.0f;
    if (up.forces) {
      direction += up.forces[3 * center + axis] - up.forces[3 * neighbor + axis];
    }
    v[axis] = seed<T>(diff[3 * edge + axis], direction);
  }
  const T r2 = v[0] * v[0] + v[1] * v[1] + v[2] * v[2];
  if (primal(r2) == 0.0f) return {};
  const T r = root(r2);
  return {r, v[0] / r, v[1] / r, v[2] / r, pair};
}

// Cartesian partials of a harmonic at the unit vector. T can itself carry
// one tangent, allowing an edge Hessian-vector product without a dense Hessian.
template <class T>
struct Cartesian {
  T v, x, y, z;
  CURATOR_INLINE Cartesian operator+(Cartesian b) const {
    return {v + b.v, x + b.x, y + b.y, z + b.z};
  }
  CURATOR_INLINE Cartesian operator-(Cartesian b) const {
    return {v - b.v, x - b.x, y - b.y, z - b.z};
  }
  CURATOR_INLINE Cartesian operator*(Cartesian b) const {
    return {v * b.v, x * b.v + v * b.x, y * b.v + v * b.y, z * b.v + v * b.z};
  }
};
template <class T>
CURATOR_INLINE Cartesian<T> operator*(float a, Cartesian<T> b) {
  return {a * b.v, a * b.x, a * b.y, a * b.z};
}

// Real spherical harmonics in e3nn 0.4.4 order and norm normalization.
// The adapted recurrence is covered by the accompanying e3nn_LICENSE.txt.
template <class T>
CURATOR_INLINE void spherical_harmonics(T x, T y, T z, int l_max, T* output) {
  output[0] = x;
  output[1] = y;
  output[2] = z;
  if (l_max == 1) return;

  const T x2 = x * x;
  const T y2 = y * y;
  const T z2 = z * z;
  const float sqrt3 = 1.7320508075688772f;
  output[3] = sqrt3 * x * z;
  output[4] = sqrt3 * x * y;
  output[5] = y2 - 0.5f * (x2 + z2);
  output[6] = sqrt3 * y * z;
  output[7] = 0.5f * sqrt3 * (z2 - x2);
  if (l_max == 2) return;

  const T h20 = output[3];
  const T h24 = output[7];
  const T common = 4.0f * y2 - x2 - z2;
  output[8] = 0.9128709291752769f * (h20 * z + h24 * x);
  output[9] = 2.2360679774997898f * h20 * y;
  output[10] = 0.6123724356957945f * common * x;
  output[11] = 0.5f * y * (2.0f * y2 - 3.0f * (x2 + z2));
  output[12] = 0.6123724356957945f * z * common;
  output[13] = 2.2360679774997898f * h24 * y;
  output[14] = 0.9128709291752769f * (h24 * z - h20 * x);
  if (l_max == 3) return;

  const T h30 = output[8];
  const T h31 = output[9];
  const T h32 = output[10];
  const T h33 = output[11];
  const T h34 = output[12];
  const T h35 = output[13];
  const T h36 = output[14];
  output[15] = 0.935414346693485f * (h30 * z + h36 * x);
  output[16] = 0.661437827766148f * h30 * y
      + 0.810092587300982f * h31 * z
      + 0.810092587300983f * h35 * x;
  output[17] = -0.176776695296637f * h30 * z
      + 0.866025403784439f * h31 * y
      + 0.684653196881458f * h32 * z
      + 0.684653196881457f * h34 * x
      + 0.176776695296637f * h36 * x;
  output[18] = -0.306186217847897f * h31 * z
      + 0.968245836551855f * h32 * y
      + 0.790569415042095f * h33 * x
      + 0.306186217847897f * h35 * x;
  output[19] = -0.612372435695795f * h32 * x + h33 * y
      - 0.612372435695795f * h34 * z;
  output[20] = -0.306186217847897f * h31 * x
      + 0.790569415042096f * h33 * z
      + 0.968245836551854f * h34 * y
      - 0.306186217847897f * h35 * z;
  output[21] = -0.176776695296637f * h30 * x
      - 0.684653196881457f * h32 * x
      + 0.684653196881457f * h34 * z
      + 0.866025403784439f * h35 * y
      - 0.176776695296637f * h36 * z;
  output[22] = -0.810092587300982f * h31 * x
      + 0.810092587300982f * h35 * z
      + 0.661437827766148f * h36 * y;
  output[23] = -0.935414346693485f * h30 * x
      + 0.935414346693486f * h36 * z;
}

template <class T>
CURATOR_INLINE void basis(T r, float cutoff, int count, T* values, T* derivative = nullptr) {
  if (primal(r) == 0.0f || primal(r) >= cutoff) {
    for (int i = 0; i < count; ++i) {
      values[i] = 0.0f;
      if (derivative) derivative[i] = 0.0f;
    }
    return;
  }
  const float frequency = 3.14159265358979323846f / cutoff;
  const T envelope = 0.5f * (cosine(frequency * r) + 1.0f);
  const T d_envelope = -0.5f * frequency * sine(frequency * r);
  const T s = r / cutoff - 1.0f;
  const T x = 2.0f * s * s - 1.0f;
  const T dx = 4.0f * s / cutoff;
  T prev = 1.0f, current = x, d_prev = 0.0f, d_current = dx;
  values[0] = envelope;
  if (derivative) derivative[0] = d_envelope;
  for (int i = 1; i < count; ++i) {
    values[i] = 0.5f * (current + 1.0f) * envelope;
    if (derivative) {
      derivative[i] = 0.5f * (d_current * envelope + (current + 1.0f) * d_envelope);
    }
    const T next = 2.0f * x * current - prev;
    const T d_next = 2.0f * (dx * current + x * d_current) - d_prev;
    prev = current;
    current = next;
    d_prev = d_current;
    d_current = d_next;
  }
}

CURATOR_INLINE void reduce(float* sum, float value) {
#ifdef __CUDACC__
  for (int offset = 16; offset > 0; offset /= 2) {
    value += __shfl_down_sync(0xffffffff, value, offset);
  }
  if ((threadIdx.x & 31) == 0) atomicAdd(sum, value);
#else
  *sum += value;
#endif
}

CURATOR_INLINE void reduce(Dual* sum, Dual value) {
  reduce(&sum->value, value.value);
  reduce(&sum->tangent, value.tangent);
}

// reduce() shuffles a full warp. Only a warp-uniform decision may skip it;
// inactive and padded lanes in a mixed warp must still contribute zeros.
CURATOR_INLINE bool any_lane(bool active) {
#ifdef __CUDACC__
  return __any_sync(0xffffffffu, active);
#else
  return active;
#endif
}

template <class T>
CURATOR_INLINE T project(const float* coeff, const T* b, int count) {
  T value = 0.0f;
  for (int k = 0; k < count; ++k) value += coeff[k] * b[k];
  return value;
}

// Equal cutoffs give identical active lanes and a shared Chebyshev prefix.
// Evaluate the longer series once, including its derivative in edge_backward.
CURATOR_INLINE int radial_basis_count(const Shape& s) {
  return s.cutoff == s.angular_cutoff && s.angular_basis > s.radial_basis
      ? s.angular_basis : s.radial_basis;
}

template <class T>
CURATOR_INLINE void add_neighbor(const Shape& s, Weights w, Geometry<T> e, T* sums) {
  const float r = primal(e.r);
  const bool radial = r > 0.0f && r < s.cutoff;
  const bool angular = r > 0.0f && r < s.angular_cutoff;
  T b[kMaxBasis];
  if (any_lane(radial)) {
    if (radial) basis(e.r, s.cutoff, radial_basis_count(s), b);
    for (int c = 0; c < s.radial; ++c) {
      const float* coeff = w.radial + (e.pair * s.radial + c) * s.radial_basis;
      reduce(sums + c, radial ? project(coeff, b, s.radial_basis) : T(0.0f));
    }
  }
  if (!any_lane(angular)) return;
  T h[kMaxHarmonics];
  if (angular) {
    if (s.angular_cutoff != s.cutoff) basis(e.r, s.angular_cutoff, s.angular_basis, b);
    spherical_harmonics(e.x, e.y, e.z, s.degree, h);
  }
  for (int c = 0; c < s.angular; ++c) {
    const float* coeff = w.angular + (e.pair * s.angular + c) * s.angular_basis;
    const T value = angular ? project(coeff, b, s.angular_basis) : T(0.0f);
    for (int m = 0; m < s.harmonics; ++m) {
      reduce(sums + s.radial + c * s.harmonics + m, angular ? value * h[m] : T(0.0f));
    }
  }
}

template <class T>
CURATOR_INLINE void invariants(const Shape& s, const float* q, int channel,
                               const T* rho, T* descriptor) {
  int offset = s.radial + channel;
  for (int l = 1; l <= s.degree; ++l) {
    T power = 0.0f;
    for (int m = l * l - 1; m < l * (l + 2); ++m) power += rho[m] * rho[m];
    descriptor[offset] = power;
    offset += s.angular;
  }
  if (s.q222) {
    const T x0 = rho[3], x1 = rho[4], x2 = rho[5], x3 = rho[6], x4 = rho[7];
    descriptor[offset] = 3.0f * q[0] * x2 * (x0 * x0 + x4 * x4)
        + 6.0f * q[1] * x0 * x1 * x3 + 3.0f * q[1] * (x3 * x3 - x1 * x1) * x4
        + 3.0f * q[2] * x2 * (x1 * x1 + x3 * x3) + q[3] * x2 * x2 * x2;
    offset += s.angular;
  }
  if (s.q1111) {
    const T power = descriptor[s.radial + channel];
    descriptor[offset] = power * power;
  }
}

template <class T>
CURATOR_INLINE void pullback(const Shape& s, const float* q, int channel, const T* rho,
                            const T* descriptor, const T* dd, T* drho) {
  int offset = s.radial + channel;
  for (int l = 1; l <= s.degree; ++l) {
    const T scale = 2.0f * dd[offset];
    for (int m = l * l - 1; m < l * (l + 2); ++m) drho[m] = scale * rho[m];
    offset += s.angular;
  }
  if (s.q222) {
    const T x0 = rho[3], x1 = rho[4], x2 = rho[5], x3 = rho[6], x4 = rho[7];
    const T scale = 3.0f * dd[offset];
    drho[3] += scale * (2.0f * q[0] * x2 * x0 + 2.0f * q[1] * x1 * x3);
    drho[4] += scale * (2.0f * q[1] * (x0 * x3 - x1 * x4) + 2.0f * q[2] * x2 * x1);
    drho[5] += scale * (q[0] * (x0 * x0 + x4 * x4)
                       + q[2] * (x1 * x1 + x3 * x3) + q[3] * x2 * x2);
    drho[6] += scale * (2.0f * q[1] * (x0 * x1 + x3 * x4) + 2.0f * q[2] * x2 * x3);
    drho[7] += scale * (2.0f * q[0] * x2 * x4 + q[1] * (x3 * x3 - x1 * x1));
    offset += s.angular;
  }
  if (s.q1111) {
    const T scale = 4.0f * dd[offset] * descriptor[s.radial + channel];
    for (int m = 0; m < 3; ++m) drho[m] += scale * rho[m];
  }
}

template <class T>
CURATOR_INLINE T hidden_value(const Shape& s, Weights w, int row, int out,
                              const T* descriptor) {
  T value = w.bias[row];
  if (!s.typewise) value += w.type_bias[out];
  for (int d = 0; d < s.features; ++d) {
    value += w.hidden[row * s.features + d] * descriptor[d];
  }
  return activation(value);
}

template <class T>
CURATOR_INLINE T feature_gradient(const Shape& s, Weights w, int base, int d,
                                  const T* delta) {
  T result = 0.0f;
  for (int i = 0; i < s.hidden; ++i) {
    result += delta[i] * w.hidden[(base + i) * s.features + d];
  }
  return result;
}

// Evaluate the tanh readout and optionally pull it back to parameters and
// descriptors. Parameter gradients are shared across atoms of the same type.
template <class T>
CURATOR_INLINE void readout(const Shape& s, Weights w, int atom, int type,
                            const T* descriptor, Upstream up, Gradients grads,
                            float* energy, float* hidden, T* dd) {
  const float de = up.atomic ? up.atomic[atom] : 0.0f;
  const T factor = grads.output ? adjoint<T>(1.0f, de) : T(1.0f);
  float atomic = w.offset[0];
  T delta[kMaxHidden];
  const int base = s.typewise ? type * s.hidden : 0;
  for (int i = 0; i < s.hidden; ++i) {
    const int out = type * s.hidden + i;
    const int id = atom * s.hidden + i;
    const int row = base + i;
    const T h = hidden_value(s, w, row, out, descriptor);
    atomic += primal(h) * w.output[out];
    if (hidden) hidden[id] = primal(h);
    const T dh = up.hidden ? adjoint<T>(0.0f, up.hidden[id]) : T(0.0f);
    delta[i] = (factor * w.output[out] + dh) * (1.0f - h * h);
    if (grads.output) {
      accumulate(grads.output + out, gradient(factor * h));
      accumulate(grads.bias + row, gradient(delta[i]));
      if (!s.typewise) accumulate(grads.type_bias + out, gradient(delta[i]));
      for (int d = 0; d < s.features; ++d) {
        accumulate(grads.hidden + row * s.features + d, gradient(delta[i] * descriptor[d]));
      }
    }
  }
  if (energy) energy[atom] = atomic;
  if (grads.offset) accumulate(grads.offset, de);
  if (dd) {
    for (int d = 0; d < s.features; ++d) dd[d] = feature_gradient(s, w, base, d, delta);
  }
}

// Each harmonic and its tangential projection are shared by Width channels.
// Homogeneity of Y_l gives dY_l(u)/dv = (grad Y_l(u) - l Y_l(u) u) / |v|.
template <int Width, class T>
CURATOR_INLINE void project_harmonics(const Shape& s, Geometry<T> e, const Cartesian<T>* h,
                                      const T* drho, int start, bool need_cartesian,
                                      Cartesian<T>* projected) {
  for (int l = 1; l <= s.degree; ++l) {
    for (int m = l * l - 1; m < l * (l + 2); ++m) {
      auto p = h[m];
      if (need_cartesian) {
        const T lv = l * p.v;
        p.x = p.x - lv * e.x;
        p.y = p.y - lv * e.y;
        p.z = p.z - lv * e.z;
      }
      for (int d = 0; d < Width; ++d) {
        const T a = s.inverse_average * drho[(start + d) * s.harmonics + m];
        projected[d].v += a * p.v;
        if (need_cartesian) {
          projected[d].x += a * p.x;
          projected[d].y += a * p.y;
          projected[d].z += a * p.z;
        }
      }
    }
  }
}

// Pull back one edge to the pair coefficients and its Cartesian displacement.
// Width divides s.angular. Only the CDESC edge-gradient path batches channels.
template <int Width = 1, class T>
CURATOR_INLINE void edge_backward(const Shape& s, Weights w, Geometry<T> e,
                                  const T* dd, const T* drho, Gradients grads,
                                  float* edge_grad) {
  T gx = 0.0f, gy = 0.0f, gz = 0.0f;
  T b[kMaxBasis], db[kMaxBasis];
  if (primal(e.r) > 0.0f && primal(e.r) < s.cutoff) {
    basis(e.r, s.cutoff, radial_basis_count(s), b, db);
    T radial = 0.0f;
    for (int c = 0; c < s.radial; ++c) {
      const int offset = (e.pair * s.radial + c) * s.radial_basis;
      const T scale = s.inverse_average * dd[c];
      for (int k = 0; k < s.radial_basis; ++k) {
        if (grads.radial) accumulate(grads.radial + offset + k, gradient(scale * b[k]));
        if (edge_grad) radial += scale * w.radial[offset + k] * db[k];
      }
    }
    gx = radial * e.x;
    gy = radial * e.y;
    gz = radial * e.z;
  }
  if (primal(e.r) > 0.0f && primal(e.r) < s.angular_cutoff) {
    if (s.angular_cutoff != s.cutoff) basis(e.r, s.angular_cutoff, s.angular_basis, b, db);
    Cartesian<T> h[kMaxHarmonics];
    spherical_harmonics<Cartesian<T>>(
        {e.x, 1.0f, 0.0f, 0.0f}, {e.y, 0.0f, 1.0f, 0.0f},
        {e.z, 0.0f, 0.0f, 1.0f}, s.degree, h);
    for (int start = 0; start < s.angular; start += Width) {
      Cartesian<T> projected[Width] = {};
      project_harmonics<Width>(s, e, h, drho, start, Width > 1 || edge_grad, projected);
      for (int d = 0; d < Width; ++d) {
        const int c = start + d;
        const auto p = projected[d];
        T value = 0.0f, derivative = 0.0f;
        const int offset = (e.pair * s.angular + c) * s.angular_basis;
        for (int k = 0; k < s.angular_basis; ++k) {
          if (grads.angular) accumulate(grads.angular + offset + k, gradient(p.v * b[k]));
          if (edge_grad) {
            value += w.angular[offset + k] * b[k];
            derivative += w.angular[offset + k] * db[k];
          }
        }
        if (edge_grad) {
          gx += p.v * derivative * e.x + p.x * (value / e.r);
          gy += p.v * derivative * e.y + p.y * (value / e.r);
          gz += p.v * derivative * e.z + p.z * (value / e.r);
        }
      }
    }
  }
  if (edge_grad) {
    edge_grad[0] = gradient(gx);
    edge_grad[1] = gradient(gy);
    edge_grad[2] = gradient(gz);
  }
}

}  // namespace nep
