// Shared by the CUDA evaluator and the CPU numerical tests. Each scalar
// carries one optional directional derivative, never a dense Jacobian.
#pragma once
#include <cmath>
#include <cstdint>

#ifdef __CUDACC__
#define CURATOR_INLINE __device__ __forceinline__
#else
#define CURATOR_INLINE inline
#endif

namespace curator::dual {
struct Dual {
  float value, tangent;
  CURATOR_INLINE Dual() = default;
  CURATOR_INLINE Dual(float v, float d = 0.0f) : value(v), tangent(d) {}
  CURATOR_INLINE Dual& operator+=(Dual b) {
    value += b.value;
    tangent += b.tangent;
    return *this;
  }
};
static_assert(sizeof(Dual) == 2 * sizeof(float));

CURATOR_INLINE Dual operator+(Dual a, Dual b) {
  return {a.value + b.value, a.tangent + b.tangent};
}
CURATOR_INLINE Dual operator-(Dual a, Dual b) {
  return {a.value - b.value, a.tangent - b.tangent};
}
CURATOR_INLINE Dual operator*(Dual a, Dual b) {
  return {a.value * b.value, a.tangent * b.value + a.value * b.tangent};
}
CURATOR_INLINE Dual operator/(Dual a, Dual b) {
  const float ratio = a.value / b.value;
  return {ratio, (a.tangent - ratio * b.tangent) / b.value};
}

CURATOR_INLINE float primal(float x) { return x; }
CURATOR_INLINE float primal(Dual x) { return x.value; }
CURATOR_INLINE float root(float x) { return sqrtf(x); }
CURATOR_INLINE Dual root(Dual x) {
  const float s = sqrtf(x.value);
  return {s, 0.5f * x.tangent / s};
}
CURATOR_INLINE float sine(float x) { return sinf(x); }
CURATOR_INLINE Dual sine(Dual x) {
  return {sinf(x.value), cosf(x.value) * x.tangent};
}
CURATOR_INLINE float cosine(float x) { return cosf(x); }
CURATOR_INLINE Dual cosine(Dual x) {
  return {cosf(x.value), -sinf(x.value) * x.tangent};
}
CURATOR_INLINE float power(float x, float p) { return powf(x, p); }
CURATOR_INLINE Dual power(Dual x, float p) {
  return {powf(x.value, p), p * powf(x.value, p - 1.0f) * x.tangent};
}
}  // namespace curator::dual
