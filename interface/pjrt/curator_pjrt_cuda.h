#pragma once

#include "curator_pjrt_api.h"
#include "pjrt_c_api_stream_extension.h"

#include <cuda_runtime_api.h>
#include <cstdint>
#include <unordered_set>

namespace curator::pjrt {

// PJRT owns the external-ready stream. Reusing it for both directions keeps
// all copies ordered without synchronizing unrelated streams on the device.
class CudaTransfers {
 public:
  CudaTransfers(const PJRT_Api *api, PJRT_Client *client, PJRT_Device *device,
                std::size_t graph_bytes, std::size_t vector_bytes, int ordinal)
      : api_(api), client_(client), device_(device), sizes_{graph_bytes, vector_bytes} {
    if (api_->struct_size < PJRT_STRUCT_SIZE(PJRT_Api, PJRT_Client_CreateViewOfDeviceBuffer) ||
        !api_->PJRT_Client_CreateViewOfDeviceBuffer ||
        !api_->PJRT_Buffer_IncreaseExternalReferenceCount ||
        !api_->PJRT_Buffer_DecreaseExternalReferenceCount ||
        !api_->PJRT_Buffer_OpaqueDeviceMemoryDataPointer)
      throw std::runtime_error("Incomplete PJRT CUDA buffer API");

    std::unordered_set<const PJRT_Extension_Base *> seen;
    auto *ext = api_->extension_start;
    while (ext) {
      if (ext->struct_size < PJRT_Extension_Base_STRUCT_SIZE)
        throw std::runtime_error("Truncated PJRT extension header");
      if (!seen.insert(ext).second)
        throw std::runtime_error("Cyclic PJRT extension chain");
      if (ext->type == PJRT_Extension_Type_Stream) break;
      ext = ext->next;
    }
    streams_ = reinterpret_cast<const PJRT_Stream_Extension *>(ext);
    if (!ext || ext->struct_size < PJRT_Stream_Extension_STRUCT_SIZE ||
        !streams_->get_stream || !streams_->wait_stream)
      throw std::runtime_error("The PJRT CUDA build requires the PJRT stream extension");

    int current = -1;
    cuda_check(cudaGetDevice(&current), "cudaGetDevice");
    if (current != ordinal)
      throw std::runtime_error(ordinal ? "Curator PJRT CUDA device differs from the rank mapping"
                                      : "Curator PJRT requires CUDA device zero");
    auto get = PJRT_ARGS(PJRT_Get_Stream_For_External_Ready_Events_Args);
    get.device = device;
    check(api_, streams_->get_stream(&get), "PJRT_Get_Stream_For_External_Ready_Events");
    if (!get.stream) throw std::runtime_error("Missing PJRT CUDA stream");
    stream_ = reinterpret_cast<cudaStream_t>(get.stream);
    for (int i = 0; i < 2; ++i) {
      void *ptr = nullptr;
      cuda_check(cudaMalloc(&ptr, sizes_[i]), "cudaMalloc");
      storage_[i].reset(ptr);
    }
  }

  // A new view records readiness for this frame. Storage remains owned by
  // the runner across calls, and Execute must never donate either input.
  Handle<PJRT_Buffer> upload(const void *host, PJRT_Buffer_Type type, const std::int64_t *dims,
                             std::size_t rank) const {
    const int slot = rank == 1 ? 0 : 1;
    void *ptr = storage_[slot].get();
    cuda_check(cudaMemcpyAsync(ptr, host, sizes_[slot], cudaMemcpyHostToDevice, stream_),
               "cudaMemcpyAsync H2D");
    constexpr std::int64_t axes[] = {1, 0};
    auto layout = PJRT_ARGS(PJRT_Buffer_MemoryLayout);
    layout.type = PJRT_Buffer_MemoryLayout_Type_Tiled;
    layout.tiled = PJRT_ARGS(PJRT_Buffer_MemoryLayout_Tiled);
    layout.tiled.minor_to_major = axes + 2 - rank;
    layout.tiled.minor_to_major_size = rank;
    auto view = PJRT_ARGS(PJRT_Client_CreateViewOfDeviceBuffer_Args);
    view.client = client_;
    view.device = device_;
    view.device_buffer_ptr = ptr;
    view.dims = dims;
    view.num_dims = rank;
    view.element_type = type;
    view.layout = &layout;
    view.stream = reinterpret_cast<std::intptr_t>(stream_);
    // Some PJRT versions unconditionally invoke this optional callback.
    view.on_delete_callback = [](void *, void *) {};
    check(api_, api_->PJRT_Client_CreateViewOfDeviceBuffer(&view),
          "PJRT_Client_CreateViewOfDeviceBuffer");
    if (!view.buffer) throw std::runtime_error("PJRT returned an empty CUDA view");
    return Handle<PJRT_Buffer>(view.buffer, Release{api_});
  }

  void download(PJRT_Buffer *output, void *host, std::size_t bytes) const {
    auto add = PJRT_ARGS(PJRT_Buffer_IncreaseExternalReferenceCount_Args);
    add.buffer = output;
    check(api_, api_->PJRT_Buffer_IncreaseExternalReferenceCount(&add),
          "PJRT_Buffer_IncreaseExternalReferenceCount");
    auto drop = [this](PJRT_Buffer *buffer) {
      auto args = PJRT_ARGS(PJRT_Buffer_DecreaseExternalReferenceCount_Args);
      args.buffer = buffer;
      discard(api_, api_->PJRT_Buffer_DecreaseExternalReferenceCount(&args));
    };
    std::unique_ptr<PJRT_Buffer, decltype(drop)> pinned(output, drop);

    auto ptr = PJRT_ARGS(PJRT_Buffer_OpaqueDeviceMemoryDataPointer_Args);
    ptr.buffer = output;
    check(api_, api_->PJRT_Buffer_OpaqueDeviceMemoryDataPointer(&ptr),
          "PJRT_Buffer_OpaqueDeviceMemoryDataPointer");
    if (!ptr.device_memory_ptr) throw std::runtime_error("Missing PJRT CUDA output pointer");
    auto ready = PJRT_ARGS(PJRT_Wait_Until_Buffer_Ready_On_Stream_Args);
    ready.stream = reinterpret_cast<std::intptr_t>(stream_);
    ready.buffer = output;
    check(api_, streams_->wait_stream(&ready), "PJRT_Wait_Until_Buffer_Ready_On_Stream");
    const auto copy = cudaMemcpyAsync(host, ptr.device_memory_ptr, bytes, cudaMemcpyDeviceToHost, stream_);
    // Drain even on a reported asynchronous error before dropping the reference.
    const auto sync = cudaStreamSynchronize(stream_);
    cuda_check(copy, "cudaMemcpyAsync D2H");
    cuda_check(sync, "cudaStreamSynchronize");
  }

  // The normal path waits for both the D2H and the executable status. Drain
  // any work already submitted if an upload, view or execute call fails.
  class Frame {
   public:
    explicit Frame(const CudaTransfers &owner) : owner_(owner) {}
    Frame(const Frame &) = delete;
    Frame &operator=(const Frame &) = delete;

    ~Frame() {
      if (!finished_) {
        cudaStreamSynchronize(owner_.stream_);
        if (done) discard(owner_.api_, wait());
      }
      if (done) Release{owner_.api_}(done);
    }

    void finish() {
      if (!done) throw std::runtime_error("Missing PJRT device completion event");
      auto *status = wait();
      finished_ = true;
      check(owner_.api_, status, "PJRT_Event_Await");
    }

    PJRT_Event *done = nullptr;

   private:
    PJRT_Error *wait() const {
      auto args = PJRT_ARGS(PJRT_Event_Await_Args);
      args.event = done;
      return owner_.api_->PJRT_Event_Await(&args);
    }

    const CudaTransfers &owner_;
    bool finished_ = false;
  };

 private:
  static void cuda_check(cudaError_t error, const char *operation) {
    if (error != cudaSuccess)
      throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(error));
  }

  struct Free {
    void operator()(void *ptr) const noexcept { cudaFree(ptr); }
  };

  const PJRT_Api *api_;
  PJRT_Client *client_;
  PJRT_Device *device_;
  const std::size_t sizes_[2];
  std::unique_ptr<void, Free> storage_[2];
  const PJRT_Stream_Extension *streams_;
  cudaStream_t stream_;
};

}  // namespace curator::pjrt
