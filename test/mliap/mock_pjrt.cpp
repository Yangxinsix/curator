// Host-only PJRT C API test double. A frame has N=2, M=2; the output is
// [z[0], z[1], dr[0:6]]. Defer output copies until the appropriate wait.
#include "pjrt_c_api.h"
#ifdef CURATOR_PJRT_CUDA
#include "pjrt_c_api_stream_extension.h"
#include <cuda_runtime_api.h>
#endif

#include <cassert>
#include <cstdlib>
#include <cstring>
#include <string_view>

namespace {
const char *const test_case = std::getenv("PJRT_TEST_CASE");
const std::string_view scenario = test_case ? test_case : "fp32";
const bool fp64 = scenario == "fp64";
const size_t width = fp64 ? sizeof(double) : sizeof(float);
int live = 0, initializations = 0;

struct Resource {
  Resource() { ++live; }
  ~Resource() { --live; }
};
struct Error : PJRT_Error, Resource {};

PJRT_Error *fail() { return new Error; }

void check_options(const PJRT_Client_Create_Args *args) {
  assert(args->num_options == 5);
  const auto *v = args->create_options;
  auto named = [&](size_t i, const char *key, PJRT_NamedValue_Type type) {
    assert(v[i].struct_size == PJRT_NamedValue_STRUCT_SIZE);
    assert(std::string_view(v[i].name, v[i].name_size) == key && v[i].type == type);
  };
  named(0, "allocator", PJRT_NamedValue_kString);
  assert(std::string_view(v[0].string_value, v[0].value_size) == "bfc");
  named(1, "preallocate", PJRT_NamedValue_kBool);
  assert(!v[1].bool_value);
  named(2, "memory_fraction", PJRT_NamedValue_kFloat);
  assert(v[2].float_value == (fp64 ? 0.05f : 0.1f));
  named(3, "collective_memory_size", PJRT_NamedValue_kInt64);
  assert(v[3].int64_value == (1 << 20));
  named(4, "visible_devices", PJRT_NamedValue_kInt64List);
  assert(v[4].value_size == 1 && v[4].int64_array_value[0] == 0);
}
}  // namespace

struct PJRT_Client : Resource {};
struct PJRT_LoadedExecutable : Resource {};
struct PJRT_Executable : Resource {};
struct PJRT_Device {};
struct PJRT_Buffer : Resource {
  char storage[8 * sizeof(double)];
  char *data = storage;
  void (*on_delete)(void *, void *) = nullptr;
  void *arg = nullptr;
};
struct PJRT_Event : Resource {
  PJRT_Buffer *src = nullptr;
  void *dst = nullptr;
};

#ifdef CURATOR_PJRT_CUDA
// Both the mock runtime and PJRT live in this library. Keep their ordering
// observable: a view consumes a queued H2D, and only a stream sync writes D2H.
struct Allocation {
  char *data = nullptr;
  size_t bytes = 0;
  bool uploaded = false, viewed = false;
};
struct MockStream {
  Allocation inputs[2];
  int allocations = 0, syncs = 0;
  bool busy = false, executing = false, ready = false;
  PJRT_Buffer *external = nullptr;
  void *dst = nullptr;
} stream;

static Allocation &allocation(void *ptr) {
  for (auto &block : stream.inputs)
    if (ptr && ptr == block.data) return block;
  std::abort();  // Unknown or already freed pointer.
}

cudaError_t cudaGetDevice(int *device) {
  *device = scenario == "device" ? 1 : 0;
  return cudaSuccess;
}

const char *cudaGetErrorString(cudaError_t) { return "mock CUDA error"; }

cudaError_t cudaMalloc(void **ptr, size_t bytes) {
  assert(stream.allocations < 2);
  if (scenario == "malloc" && stream.allocations == 1) return 1;
  auto &block = stream.inputs[stream.allocations++];
  block.bytes = bytes;
  *ptr = block.data = new char[bytes];
  ++live;
  return cudaSuccess;
}

cudaError_t cudaFree(void *ptr) {
  if (!ptr) return cudaSuccess;
  auto &block = allocation(ptr);
  assert(!block.viewed && !stream.busy && !stream.executing);
  delete[] block.data;
  block.data = nullptr;
  --live;
  return cudaSuccess;
}

cudaError_t cudaMemcpyAsync(void *dst, const void *src, size_t bytes, cudaMemcpyKind kind, cudaStream_t s) {
  assert(s == &stream);
  if (kind == cudaMemcpyHostToDevice) {
    auto &block = allocation(dst);
    assert(block.bytes == bytes && !block.viewed && !stream.executing);
    if (scenario == "upload" && bytes == 6 * width) return 1;  // Second H2D.
    std::memcpy(dst, src, bytes);
    block.uploaded = true;
    stream.busy = true;
  } else {
    assert(kind == cudaMemcpyDeviceToHost && bytes == 8 * width);
    assert(stream.ready && stream.external && stream.external->data == src);
    // A previous async error can surface while the copy is still pending.
    stream.dst = dst;
    stream.busy = true;
    if (scenario == "download") return 1;
  }
  return cudaSuccess;
}

cudaError_t cudaStreamSynchronize(cudaStream_t s) {
  assert(s == &stream);
  if (stream.dst) {
    assert(stream.external);
    std::memcpy(stream.dst, stream.external->data, 8 * width);
    stream.dst = nullptr;
  }
  stream.busy = false;
  ++stream.syncs;
  return scenario == "sync" && stream.syncs == 1 ? 1 : cudaSuccess;
}

static void add_cuda_api(PJRT_Api &api) {
  static PJRT_Stream_Extension ext{};
  ext.base = {PJRT_Stream_Extension_STRUCT_SIZE, PJRT_Extension_Type_Stream, nullptr};
  ext.get_stream = [](PJRT_Get_Stream_For_External_Ready_Events_Args *a) -> PJRT_Error * {
    assert(a->device && a->struct_size == PJRT_Get_Stream_For_External_Ready_Events_Args_STRUCT_SIZE);
    if (scenario == "get_stream") return fail();
    a->stream = scenario == "empty_stream" ? 0 : reinterpret_cast<intptr_t>(&stream);
    return nullptr;
  };
  ext.wait_stream = [](PJRT_Wait_Until_Buffer_Ready_On_Stream_Args *a) -> PJRT_Error * {
    assert(a->stream == reinterpret_cast<intptr_t>(&stream) && a->buffer == stream.external);
    if (scenario == "wait_stream") return fail();
    stream.ready = true;
    return nullptr;
  };
  if (scenario == "short_extension") ext.base.struct_size = PJRT_Extension_Base_STRUCT_SIZE;
  static PJRT_Extension_Base first{PJRT_Extension_Base_STRUCT_SIZE,
                                   PJRT_Extension_Type_Gpu_Custom_Call, &ext.base};
  if (scenario == "short_header") first.struct_size = sizeof(size_t);
  if (scenario == "extension_cycle") {
    static PJRT_Extension_Base second{PJRT_Extension_Base_STRUCT_SIZE,
                                      PJRT_Extension_Type_Profiler, &first};
    first.next = &second;
  }
  api.extension_start = scenario == "no_extension" ? nullptr : &first;
  api.PJRT_Client_CreateViewOfDeviceBuffer =
      [](PJRT_Client_CreateViewOfDeviceBuffer_Args *a) -> PJRT_Error * {
    assert(a->client && a->device && a->stream == reinterpret_cast<intptr_t>(&stream));
    auto &block = allocation(a->device_buffer_ptr);
    assert(block.uploaded && !block.viewed);
    assert(a->layout && a->layout->type == PJRT_Buffer_MemoryLayout_Type_Tiled);
    auto &layout = a->layout->tiled;
    assert(layout.minor_to_major_size == a->num_dims && !layout.num_tiles);
    for (size_t i = 0; i < a->num_dims; ++i)
      assert(layout.minor_to_major[i] == static_cast<int64_t>(a->num_dims - 1 - i));
    if (a->element_type == PJRT_Buffer_Type_S32) {
      assert(block.bytes == 8 * sizeof(int32_t) && a->num_dims == 1 && a->dims[0] == 8);
    } else {
      assert(a->element_type == (fp64 ? PJRT_Buffer_Type_F64 : PJRT_Buffer_Type_F32));
      assert(block.bytes == 6 * width && a->num_dims == 2 && a->dims[0] == 2 && a->dims[1] == 3);
      if (scenario == "view") return fail();
    }
    block.uploaded = false;
    block.viewed = true;
    a->buffer = new PJRT_Buffer;
    a->buffer->data = block.data;
    a->buffer->on_delete = a->on_delete_callback;
    a->buffer->arg = a->on_delete_callback_arg;
    return nullptr;
  };
  api.PJRT_Buffer_IncreaseExternalReferenceCount =
      [](PJRT_Buffer_IncreaseExternalReferenceCount_Args *a) -> PJRT_Error * {
    assert(stream.executing && !stream.external);
    if (scenario == "acquire") return fail();
    stream.external = a->buffer;
    return nullptr;
  };
  api.PJRT_Buffer_OpaqueDeviceMemoryDataPointer =
      [](PJRT_Buffer_OpaqueDeviceMemoryDataPointer_Args *a) -> PJRT_Error * {
    assert(stream.external == a->buffer);
    if (scenario == "pointer") return fail();
    a->device_memory_ptr = scenario == "empty_pointer" ? nullptr : a->buffer->data;
    return nullptr;
  };
  api.PJRT_Buffer_DecreaseExternalReferenceCount =
      [](PJRT_Buffer_DecreaseExternalReferenceCount_Args *a) -> PJRT_Error * {
    assert(stream.external == a->buffer && !stream.dst);
    stream.external = nullptr;
    stream.ready = false;
    return scenario == "cleanup" ? fail() : nullptr;
  };
}
#endif

extern "C" const PJRT_Api *GetPjrtApi() {
  using namespace std::string_view_literals;
  static PJRT_Api api{};
  api.struct_size = scenario == "truncated" ? 8 : PJRT_Api_STRUCT_SIZE;
  api.pjrt_api_version = {PJRT_Api_Version_STRUCT_SIZE, nullptr, PJRT_API_MAJOR,
                          PJRT_API_MINOR - (scenario == "old")};
#ifdef CURATOR_PJRT_CUDA
  add_cuda_api(api);
#endif
  std::atexit([] { assert(live == 0); });
  api.PJRT_Error_Destroy = [](PJRT_Error_Destroy_Args *a) { delete static_cast<Error *>(a->error); };
  api.PJRT_Error_Message = [](PJRT_Error_Message_Args *a) {
    a->message = "injected failure";
    a->message_size = 8;  // Deliberately not null terminated.
  };
  api.PJRT_Plugin_Initialize = [](PJRT_Plugin_Initialize_Args *) -> PJRT_Error * {
    ++initializations;
    assert(initializations == 1);
    return nullptr;
  };
  api.PJRT_Client_Create = [](PJRT_Client_Create_Args *a) -> PJRT_Error * {
    check_options(a);
    assert(live == 0 && initializations == 1);
#ifdef CURATOR_PJRT_CUDA
    stream = {};
#endif
    a->client = new PJRT_Client;
    return nullptr;
  };
  api.PJRT_Client_PlatformName = [](PJRT_Client_PlatformName_Args *a) -> PJRT_Error * {
    assert(a->client);
    a->platform_name = scenario == "platform" ? "rocm" : fp64 ? "CUDA" : "cuda";
    a->platform_name_size = 4;
    return nullptr;
  };
  api.PJRT_Client_Compile = [](PJRT_Client_Compile_Args *a) -> PJRT_Error * {
    assert(std::string_view(a->program->format, a->program->format_size) == "mlir");
    assert(std::string_view(a->program->code, a->program->code_size) == "ML\xefR\0test"sv);
    // A single replica and partition are required. An empty proto aborts XLA.
    assert(std::string_view(a->compile_options, a->compile_options_size) == "\x1a\x04\x20\x01\x28\x01");
    if (scenario == "compile") return fail();
    a->executable = new PJRT_LoadedExecutable;
    return nullptr;
  };
  api.PJRT_LoadedExecutable_AddressableDevices =
      [](PJRT_LoadedExecutable_AddressableDevices_Args *a) -> PJRT_Error * {
    static PJRT_Device device;
    static PJRT_Device *ptr = &device;
    a->addressable_devices = &ptr;
    a->num_addressable_devices = scenario == "devices" ? 2 : 1;
    return nullptr;
  };
  api.PJRT_LoadedExecutable_GetExecutable =
      [](PJRT_LoadedExecutable_GetExecutable_Args *a) -> PJRT_Error * {
    a->executable = new PJRT_Executable;
    return nullptr;
  };
  api.PJRT_Executable_OutputElementTypes = [](PJRT_Executable_OutputElementTypes_Args *a) -> PJRT_Error * {
    static auto type = fp64 || scenario == "dtype" ? PJRT_Buffer_Type_F64 : PJRT_Buffer_Type_F32;
    a->output_types = &type;
    a->num_output_types = scenario == "outputs" ? 2 : 1;
    return nullptr;
  };
  api.PJRT_Executable_OutputDimensions = [](PJRT_Executable_OutputDimensions_Args *a) -> PJRT_Error * {
    static const int64_t size = scenario == "shape" ? 9 : 8;
    static const size_t rank = 1;
    a->num_outputs = 1;
    a->dim_sizes = &rank;
    a->dims = &size;
    return nullptr;
  };
  api.PJRT_Client_BufferFromHostBuffer = [](PJRT_Client_BufferFromHostBuffer_Args *a) -> PJRT_Error * {
    const bool graph = a->type == PJRT_Buffer_Type_S32;
    assert(a->client && a->device && !a->num_byte_strides);
    assert(a->host_buffer_semantics == PJRT_HostBufferSemantics_kImmutableOnlyDuringCall);
    if (graph) {
      assert(live == 2 && a->num_dims == 1 && a->dims[0] == 8);
    } else {
      assert(a->type == (fp64 ? PJRT_Buffer_Type_F64 : PJRT_Buffer_Type_F32));
      assert(a->num_dims == 2 && a->dims[0] == 2 && a->dims[1] == 3);
      if (scenario == "upload") return fail();
    }
    a->buffer = new PJRT_Buffer;
    std::memcpy(a->buffer->data, a->data, graph ? 8 * sizeof(int32_t) : 6 * width);
    a->done_with_host_buffer = new PJRT_Event;
    return nullptr;
  };
  api.PJRT_LoadedExecutable_Execute = [](PJRT_LoadedExecutable_Execute_Args *a) -> PJRT_Error * {
    assert(a->num_devices == 1 && a->num_args == 2 && a->options);
    if (scenario == "execute") return fail();
#ifdef CURATOR_PJRT_CUDA
    assert(stream.inputs[0].viewed && stream.inputs[1].viewed && !stream.executing);
    assert(a->options->num_non_donatable_input_indices == 2);
    const auto *keep = a->options->non_donatable_input_indices;
    assert(keep && keep[0] == 0 && keep[1] == 1 && a->device_complete_events);
    a->device_complete_events[0] = new PJRT_Event;
    stream.executing = true;
#endif
    auto *out = new PJRT_Buffer;
    auto inputs = a->argument_lists[0];
    int32_t graph[8];
    std::memcpy(graph, inputs[0]->data, sizeof(graph));
    for (int i = 0; i < 2; ++i) {
      double z = graph[2 + i];
      float f = static_cast<float>(z);
      if (fp64) std::memcpy(out->data + i * width, &z, width);
      else std::memcpy(out->data + i * width, &f, width);
    }
    std::memcpy(out->data + 2 * width, inputs[1]->data, 6 * width);
    a->output_lists[0][0] = out;
    return nullptr;
  };
  api.PJRT_Buffer_ToHostBuffer = [](PJRT_Buffer_ToHostBuffer_Args *a) -> PJRT_Error * {
    assert(a->dst && a->dst_size == 8 * width);
    if (scenario == "download") return fail();
    a->event = new PJRT_Event;
    a->event->src = a->src;
    a->event->dst = a->dst;
    return nullptr;
  };
  api.PJRT_Event_Await = [](PJRT_Event_Await_Args *a) -> PJRT_Error * {
#ifdef CURATOR_PJRT_CUDA
    assert(a->event && stream.executing && !stream.busy);
    stream.executing = false;
    return scenario == "wait" ? fail() : nullptr;
#else
    auto *event = a->event;
    assert(event->src && event->dst);
    if (scenario == "wait") return fail();
    std::memcpy(event->dst, event->src->data, 8 * width);
    event->dst = nullptr;
    return nullptr;
#endif
  };
  api.PJRT_Event_Destroy = [](PJRT_Event_Destroy_Args *a) -> PJRT_Error * {
    delete a->event;
    return scenario == "cleanup" ? fail() : nullptr;
  };
  api.PJRT_Buffer_Destroy = [](PJRT_Buffer_Destroy_Args *a) -> PJRT_Error * {
#ifdef CURATOR_PJRT_CUDA
    assert(stream.external != a->buffer);
    if (a->buffer->data != a->buffer->storage)
      allocation(a->buffer->data).viewed = false;
    if (a->buffer->on_delete) a->buffer->on_delete(a->buffer->data, a->buffer->arg);
#endif
    delete a->buffer;
    return nullptr;
  };
  api.PJRT_Client_Destroy = [](PJRT_Client_Destroy_Args *a) -> PJRT_Error * {
#ifdef CURATOR_PJRT_CUDA
    if (scenario == "fp32" || fp64 || scenario == "cleanup")
      assert(stream.allocations == 2 && stream.syncs == 3);
#endif
    delete a->client;
    return nullptr;
  };
  api.PJRT_Executable_Destroy = [](PJRT_Executable_Destroy_Args *a) -> PJRT_Error * {
    delete a->executable;
    return nullptr;
  };
  api.PJRT_LoadedExecutable_Destroy = [](PJRT_LoadedExecutable_Destroy_Args *a) -> PJRT_Error * {
    delete a->executable;
    return nullptr;
  };
  if (scenario == "missing") api.PJRT_Event_Await = nullptr;
  if (scenario == "missing_view") api.PJRT_Client_CreateViewOfDeviceBuffer = nullptr;
  return &api;
}
