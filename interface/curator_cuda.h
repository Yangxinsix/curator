#ifndef LMP_CURATOR_CUDA_H
#define LMP_CURATOR_CUDA_H

#include <ATen/Context.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <cstdlib>
#include <stdexcept>

namespace curator {
// The CUDA runtime may already be active via Kokkos when LibTorch first
// touches its allocator. Initialize the allocator before setting its limit.
inline void set_cuda_allocator_limit(int device)
{
  const char *bound = std::getenv("CURATOR_CUDA_MEMORY_FRACTION");
  if (!bound) return;
  char *end = nullptr;
  const double fraction = std::strtod(bound, &end);
  if (end == bound || *end || !(fraction > 0.0 && fraction <= 1.0))
    throw std::invalid_argument("CURATOR_CUDA_MEMORY_FRACTION must be in (0, 1]");
  at::globalContext().lazyInitDevice(at::kCUDA);
  c10::cuda::CUDACachingAllocator::setMemoryFraction(fraction, device);
}
}  // namespace curator
#endif
