// Shared radial basis and analytic derivatives for MTP, ACE and CACE.
#pragma once
#include "dual.h"

namespace curator::radial_basis {
using namespace curator::dual;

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
  if (fabsf(primal(angle)) < 0.05f) {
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

CURATOR_INLINE void evaluate(
    float distance, float cutoff, float prefactor, float cutoff_power,
    bool cosine_cutoff, const float* weights, int count,
    float* values, float* derivatives) {
  if (distance <= 0.0f || distance >= cutoff) {
    for (int n = 0; n < count; ++n) {
      values[n] = 0.0f;
      if (derivatives) derivatives[n] = 0.0f;
    }
    return;
  }
  const Basis basis{weights, count, cutoff, prefactor, cutoff_power, 1.0f, cosine_cutoff};
  float env, denv;
  envelope(basis, distance, env, denv);
  for (int n = 0; n < count; ++n) {
    float derivative;
    radial(basis, n, distance, env, denv, values[n], derivative);
    if (derivatives) derivatives[n] = derivative;
  }
}
}  // namespace curator::radial_basis
