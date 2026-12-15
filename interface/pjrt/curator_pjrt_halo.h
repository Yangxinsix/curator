#pragma once

namespace curator {

// src and dst are dense, row-major host arrays, valid for this call only.
// The exchange must fill all rows of dst, including padding.
struct HaloExchange {
  virtual ~HaloExchange() = default;
  virtual void exchange(bool reverse, const void *src, void *dst,
                        int capacity, int width, bool fp64) = 0;
};

}  // namespace curator

#ifdef CURATOR_PJRT_HALO
#include <xla/ffi/api/ffi.h>

#include <limits>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>

#ifdef CURATOR_PJRT_CUDA
#include "curator_pjrt_api.h"
#include "pjrt_c_api_gpu_extension.h"
#include <cuda_runtime_api.h>

#include <cstring>
#include <vector>
#endif

namespace curator {

// FFI dispatch may occur on an XLA worker. Bind exactly one exchange per
// process from before Execute until its completion event has been awaited.
// Enable workers only for a thread-safe callback or a main-thread dispatcher.
class HaloScope {
 public:
  explicit HaloScope(HaloExchange &exchange, bool allow_worker_threads = false)
      : exchange_(exchange), owner_(std::this_thread::get_id()), workers_(allow_worker_threads) {
    std::unique_lock<std::mutex> lock(mutex_, std::try_to_lock);
    if (!lock || active_) throw std::runtime_error("Another Curator halo exchange is active");
    active_ = this;
  }
  ~HaloScope() {
    std::lock_guard<std::mutex> lock(mutex_);
    active_ = nullptr;
  }
  HaloScope(const HaloScope &) = delete;
  HaloScope &operator=(const HaloScope &) = delete;

  static void invoke(bool reverse, const void *src, void *dst, int n, int width, bool fp64) {
    // Hold the lock through the callback so teardown cannot invalidate it.
    std::lock_guard<std::mutex> lock(mutex_);
    if (!active_) throw std::runtime_error("Missing Curator halo exchange");
    if (!active_->workers_ && active_->owner_ != std::this_thread::get_id())
      throw std::runtime_error("Curator halo exchange on an unauthorized worker thread");
    active_->exchange_.exchange(reverse, src, dst, n, width, fp64);
  }

 private:
  inline static std::mutex mutex_;
  inline static HaloScope *active_ = nullptr;
  HaloExchange &exchange_;
  std::thread::id owner_;
  bool workers_;
};

namespace halo_detail {
namespace ffi = xla::ffi;

#ifdef CURATOR_PJRT_CUDA
inline void check_cuda(cudaError_t status) {
  if (status != cudaSuccess)
    throw std::runtime_error(std::string("Curator halo: ") + cudaGetErrorString(status));
}

inline void transfer(cudaStream_t stream, void *dst, const void *src, std::size_t bytes,
                     cudaMemcpyKind kind) {
  const auto copy = cudaMemcpyAsync(dst, src, bytes, kind, stream);
  // Keep staging memory alive even when a prior async error surfaces here.
  const auto sync = cudaStreamSynchronize(stream);
  check_cuda(copy);
  check_cuda(sync);
}

template <class T>
void stage(cudaStream_t stream, bool reverse, const void *src, void *dst, int n, int width) {
  cudaStreamCaptureStatus capture;
  check_cuda(cudaStreamIsCapturing(stream, &capture));
  if (capture != cudaStreamCaptureStatusNone)
    throw std::runtime_error("Curator halo exchange cannot run in a captured CUDA graph");
  const std::size_t count = static_cast<std::size_t>(n) * width;
  std::vector<T> input(count), output(count);
  transfer(stream, input.data(), src, count * sizeof(T), cudaMemcpyDeviceToHost);
  HaloScope::invoke(reverse, input.data(), output.data(), n, width, sizeof(T) == sizeof(double));
  transfer(stream, dst, output.data(), count * sizeof(T), cudaMemcpyHostToDevice);
}
#endif

template <bool Reverse>
ffi::Error run(
#ifdef CURATOR_PJRT_CUDA
    cudaStream_t stream,
#endif
    ffi::AnyBuffer src, ffi::Result<ffi::AnyBuffer> dst) {
  const auto in = src.dimensions(), out = dst->dimensions();
  constexpr auto max = std::numeric_limits<int>::max();
  const auto dtype = src.element_type();
  if (!src.untyped_data() || !dst->untyped_data() || in.size() != 2 || out.size() != 2 ||
      in[0] != out[0] || in[1] != out[1] ||
      in[0] <= 0 || in[0] > max || in[1] <= 0 || in[1] > max ||
      (dtype != ffi::DataType::F32 && dtype != ffi::DataType::F64) || dst->element_type() != dtype)
    return ffi::Error::InvalidArgument("Curator halo requires matching [capacity, width] f32 or f64 buffers");
  const int n = static_cast<int>(in[0]), width = static_cast<int>(in[1]);
  const bool fp64 = dtype == ffi::DataType::F64;
  try {
#ifdef CURATOR_PJRT_CUDA
    auto copy = fp64 ? stage<double> : stage<float>;
    copy(stream, Reverse, src.untyped_data(), dst->untyped_data(), n, width);
#else
    HaloScope::invoke(Reverse, src.untyped_data(), dst->untyped_data(), n, width, fp64);
#endif
    return ffi::Error::Success();
  } catch (const std::exception &error) {
    return ffi::Error::Internal(error.what());
  } catch (...) {
    return ffi::Error::Internal("Unknown Curator halo exchange failure");
  }
}

template <bool Reverse>
XLA_FFI_Error *call(XLA_FFI_CallFrame *frame) {
  static const auto handler = ffi::Ffi::Bind()
#ifdef CURATOR_PJRT_CUDA
                                  .Ctx<ffi::PlatformStream<cudaStream_t>>()
#endif
                                  .Arg<ffi::AnyBuffer>()
                                  .Ret<ffi::AnyBuffer>()
                                  .To(run<Reverse>);
  return handler->Call(frame);
}
}  // namespace halo_detail

inline XLA_FFI_Error *halo_forward_ffi(XLA_FFI_CallFrame *frame) {
  return halo_detail::call<false>(frame);
}
inline XLA_FFI_Error *halo_reverse_ffi(XLA_FFI_CallFrame *frame) {
  return halo_detail::call<true>(frame);
}

#ifdef CURATOR_PJRT_CUDA
inline void register_halo_ffi(const PJRT_Api *api) {
  auto *ext = api->extension_start;
  while (ext && ext->type != PJRT_Extension_Type_Gpu_Custom_Call) ext = ext->next;
  auto *gpu = reinterpret_cast<const PJRT_Gpu_Custom_Call *>(ext);
  if (!ext || ext->struct_size < PJRT_STRUCT_SIZE(PJRT_Gpu_Custom_Call, custom_call) ||
      !gpu->custom_call)
    throw std::runtime_error("Missing PJRT GPU custom call extension for Curator halo");
  auto add = [&](const char *name, XLA_FFI_Handler *handler) {
    auto args = PJRT_ARGS(PJRT_Gpu_Register_Custom_Call_Args);
    args.function_name = name;
    args.function_name_size = std::strlen(name);
    args.api_version = 1;  // Typed FFI. No command-buffer compatibility trait.
    args.handler_execute = reinterpret_cast<void *>(handler);
    pjrt::check(api, gpu->custom_call(&args), name);
  };
  static std::once_flag forward, reverse;
  std::call_once(forward, add, "curator_halo_forward", halo_forward_ffi);
  std::call_once(reverse, add, "curator_halo_reverse", halo_reverse_ffi);
}
#endif
}  // namespace curator
#endif  // CURATOR_PJRT_HALO
