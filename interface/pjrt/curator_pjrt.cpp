#include "curator_pjrt.h"

#include "curator_pjrt_api.h"
#ifdef CURATOR_PJRT_CUDA
#include "curator_pjrt_cuda.h"
#endif
#ifdef CURATOR_PJRT_HALO
#include "curator_pjrt_halo.h"
#endif

#include <dlfcn.h>

#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <limits>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace curator {
namespace {

using namespace pjrt;

struct CloseLibrary {
  void operator()(void *library) const noexcept { dlclose(library); }
};

// XLA installs process-wide services. Initialize once and keep their code
// mapped even when a simulation releases its last executable.
struct Plugin {
  std::string path;
  std::unique_ptr<void, CloseLibrary> library;
  const PJRT_Api *api;

  explicit Plugin(const char *filename) : path(filename) {
    int flags = RTLD_NOW | RTLD_LOCAL;
#ifdef RTLD_NODELETE
    flags |= RTLD_NODELETE;
#endif
    library.reset(dlopen(filename, flags));
    if (!library) throw std::runtime_error("Cannot load PJRT plugin " + path + ": " + dlerror());
    auto get_api = reinterpret_cast<const PJRT_Api *(*)()>(dlsym(library.get(), "GetPjrtApi"));
    if (!get_api) throw std::runtime_error("Missing GetPjrtApi in " + path);
    api = get_api();
    if (!api || api->struct_size < PJRT_STRUCT_SIZE(PJRT_Api, PJRT_Executable_OutputDimensions) ||
        api->pjrt_api_version.struct_size < PJRT_Api_Version_STRUCT_SIZE ||
        api->pjrt_api_version.major_version != PJRT_API_MAJOR ||
        api->pjrt_api_version.minor_version < PJRT_API_MINOR)
      throw std::runtime_error("Incompatible PJRT plugin ABI in " + path +
                               ", expected " + std::to_string(PJRT_API_MAJOR) + "." +
                               std::to_string(PJRT_API_MINOR) + " or a compatible newer minor");
    if (!api->PJRT_Error_Destroy || !api->PJRT_Error_Message || !api->PJRT_Plugin_Initialize ||
        !api->PJRT_Client_Create || !api->PJRT_Client_Destroy || !api->PJRT_Client_PlatformName ||
        !api->PJRT_Client_Compile ||
        !api->PJRT_LoadedExecutable_GetExecutable || !api->PJRT_LoadedExecutable_AddressableDevices ||
        !api->PJRT_LoadedExecutable_Destroy || !api->PJRT_Executable_Destroy ||
        !api->PJRT_Executable_OutputElementTypes || !api->PJRT_Executable_OutputDimensions ||
        !api->PJRT_Client_BufferFromHostBuffer || !api->PJRT_LoadedExecutable_Execute ||
        !api->PJRT_Buffer_Destroy || !api->PJRT_Buffer_ToHostBuffer ||
        !api->PJRT_Event_Await || !api->PJRT_Event_Destroy)
      throw std::runtime_error("Incomplete PJRT plugin API in " + path);
    auto init = PJRT_ARGS(PJRT_Plugin_Initialize_Args);
    check(api, api->PJRT_Plugin_Initialize(&init), "PJRT_Plugin_Initialize");
  }
};

const PJRT_Api *load_plugin() {
  const char *path = std::getenv("CURATOR_PJRT_PLUGIN");
  if (!path || *path != '/')
    throw std::runtime_error("CURATOR_PJRT_PLUGIN must be an absolute path to the PJRT plugin");
  static const Plugin plugin(path);
  if (plugin.path != path)
    throw std::runtime_error("Cannot change CURATOR_PJRT_PLUGIN after initialization");
  return plugin.api;
}

float memory_fraction() {
  const char *text = std::getenv("XLA_CLIENT_MEM_FRACTION");
  if (!text) return 0.1f;
  char *end = nullptr;
  errno = 0;
  const float fraction = std::strtof(text, &end);
  if (errno || *end || !(fraction > 0 && fraction <= 1))
    throw std::runtime_error("XLA_CLIENT_MEM_FRACTION must be in (0,1]");
  return fraction;
}

PJRT_NamedValue option(const char *name, PJRT_NamedValue_Type type) {
  auto value = PJRT_ARGS(PJRT_NamedValue);
  value.name = name;
  value.name_size = std::strlen(name);
  value.type = type;
  value.value_size = 1;
  return value;
}

Handle<PJRT_Client> create_client(const PJRT_Api *api, int mpi_device) {
  if (mpi_device >= 0) {
#ifdef CURATOR_PJRT_HALO
    halo_detail::check_cuda(cudaSetDevice(mpi_device));
    register_halo_ffi(api);
#else
    throw std::runtime_error("Multi-rank Curator PJRT requires CURATOR_PJRT_HALO");
#endif
  }
  PJRT_NamedValue options[] = {option("allocator", PJRT_NamedValue_kString),
                               option("preallocate", PJRT_NamedValue_kBool),
                               option("memory_fraction", PJRT_NamedValue_kFloat),
                               option("collective_memory_size", PJRT_NamedValue_kInt64),
                               option("visible_devices", PJRT_NamedValue_kInt64List)};
  options[0].string_value = "bfc";
  options[0].value_size = 3;
  options[1].bool_value = false;
  options[2].float_value = memory_fraction();
  // No cross-device collectives. The default can reserve all remaining memory.
  options[3].int64_value = 1 << 20;
  // Each rank compiles a single-device executable in its own visibility mask.
  const std::int64_t device = mpi_device < 0 ? 0 : mpi_device;
  options[4].int64_array_value = &device;
  auto args = PJRT_ARGS(PJRT_Client_Create_Args);
  args.create_options = options;
  args.num_options = std::size(options);
  check(api, api->PJRT_Client_Create(&args), "PJRT_Client_Create");
  if (!args.client) throw std::runtime_error("PJRT returned an empty client");
  Handle<PJRT_Client> client(args.client, Release{api});
  auto platform = PJRT_ARGS(PJRT_Client_PlatformName_Args);
  platform.client = client.get();
  check(api, api->PJRT_Client_PlatformName(&platform), "PJRT_Client_PlatformName");
  const std::string_view name(platform.platform_name ? platform.platform_name : "",
                              platform.platform_name ? platform.platform_name_size : 0);
  if (name != "cuda" && name != "CUDA")
    throw std::runtime_error("Curator requires a CUDA PJRT plugin");
  return client;
}

std::vector<char> read_program(const std::string &path) {
  std::ifstream input(path, std::ios::binary | std::ios::ate);
  const std::streamoff length = input.tellg();
  if (length < 4) throw std::runtime_error("Cannot read StableHLO bytecode from " + path);
  std::vector<char> code(static_cast<std::size_t>(length));
  input.seekg(0);
  if (!input.read(code.data(), length) || std::memcmp(code.data(), "ML\xefR", 4))
    throw std::runtime_error("Invalid MLIR bytecode in " + path);
  return code;
}

}  // namespace

struct PjrtRunner::Impl {
  const PJRT_Api *api;
  Handle<PJRT_Client> client;
  Handle<PJRT_LoadedExecutable> executable;
  PJRT_Device *device;
  const std::int64_t atoms;
  const std::int64_t edges;
  const PJRT_Buffer_Type precision;
  const std::int64_t result_size;
  const std::size_t width;
#ifdef CURATOR_PJRT_HALO
  int ordinal = -1;
#endif
#ifdef CURATOR_PJRT_CUDA
  std::unique_ptr<CudaTransfers> transfers;
#endif

  Impl(std::vector<char> code, int n, int m, bool fp64, int mpi_device)
      : api(load_plugin()), client(create_client(api, mpi_device)), executable(nullptr, Release{api}),
        atoms(n), edges(m), precision(fp64 ? PJRT_Buffer_Type_F64 : PJRT_Buffer_Type_F32),
        result_size(atoms + 3 * edges), width(fp64 ? sizeof(double) : sizeof(float)) {
    auto program = PJRT_ARGS(PJRT_Program);
    program.code = code.data();
    program.code_size = code.size();
    program.format = "mlir";
    program.format_size = 4;
    auto compile = PJRT_ARGS(PJRT_Client_Compile_Args);
    compile.client = client.get();
    compile.program = &program;
    // xla/pjrt/proto/compile_options.proto: CompileOptionsProto field 3
    // contains ExecutableBuildOptionsProto { num_replicas: 1 (field 4),
    // num_partitions: 1 (field 5) }. Empty options decode both as zero.
    // The omitted parameter_is_tupled_arguments flag defaults to false.
    static constexpr char options[] = {0x1a, 0x04, 0x20, 0x01, 0x28, 0x01};
    compile.compile_options = options;
    compile.compile_options_size = sizeof(options);
    check(api, api->PJRT_Client_Compile(&compile), "PJRT_Client_Compile");
    executable.reset(compile.executable);
    if (!executable) throw std::runtime_error("PJRT returned an empty executable");

    auto devices = PJRT_ARGS(PJRT_LoadedExecutable_AddressableDevices_Args);
    devices.executable = executable.get();
    check(api, api->PJRT_LoadedExecutable_AddressableDevices(&devices),
          "PJRT_LoadedExecutable_AddressableDevices");
    if (devices.num_addressable_devices != 1 || !devices.addressable_devices ||
        !devices.addressable_devices[0])
      throw std::runtime_error("Curator requires a single-device PJRT executable");
    device = devices.addressable_devices[0];
    check_signature();
#ifdef CURATOR_PJRT_CUDA
#ifdef CURATOR_PJRT_HALO
    ordinal = mpi_device;
    if (ordinal >= 0) halo_detail::check_cuda(cudaSetDevice(ordinal));
#endif
    transfers = std::make_unique<CudaTransfers>(api, client.get(), device,
        (2 + atoms + 2 * edges) * sizeof(std::int32_t), 3 * edges * width,
        mpi_device < 0 ? 0 : mpi_device);
#endif
  }

  // Execute writes one pointer per output into caller-owned storage. Check the
  // arity, type and shape before making that storage available to the plugin.
  void check_signature() const {
    auto get = PJRT_ARGS(PJRT_LoadedExecutable_GetExecutable_Args);
    get.loaded_executable = executable.get();
    check(api, api->PJRT_LoadedExecutable_GetExecutable(&get), "PJRT_LoadedExecutable_GetExecutable");
    Handle<PJRT_Executable> metadata(get.executable, Release{api});
    if (!metadata) throw std::runtime_error("Missing PJRT executable metadata");
    auto types = PJRT_ARGS(PJRT_Executable_OutputElementTypes_Args);
    types.executable = metadata.get();
    check(api, api->PJRT_Executable_OutputElementTypes(&types), "PJRT_Executable_OutputElementTypes");
    if (types.num_output_types != 1 || !types.output_types || types.output_types[0] != precision)
      throw std::runtime_error("Expected one PJRT output matching the model precision");
    auto dims = PJRT_ARGS(PJRT_Executable_OutputDimensions_Args);
    dims.executable = metadata.get();
    check(api, api->PJRT_Executable_OutputDimensions(&dims), "PJRT_Executable_OutputDimensions");
    if (dims.num_outputs != 1 || !dims.dim_sizes || dims.dim_sizes[0] != 1 ||
        !dims.dims || dims.dims[0] != result_size)
      throw std::runtime_error("PJRT output shape must be [max_atoms + 3 * max_edges]");
  }

  Handle<PJRT_Buffer> upload(const void *data, PJRT_Buffer_Type type,
                             const std::int64_t *dims, std::size_t rank) const {
#ifdef CURATOR_PJRT_CUDA
    return transfers->upload(data, type, dims, rank);
#else
    auto args = PJRT_ARGS(PJRT_Client_BufferFromHostBuffer_Args);
    args.client = client.get();
    args.device = device;
    args.data = data;
    args.type = type;
    args.dims = dims;
    args.num_dims = rank;
    // PJRT may enqueue a staged copy. It must release the caller's host
    // memory before returning, even if a later enqueue fails.
    args.host_buffer_semantics = PJRT_HostBufferSemantics_kImmutableOnlyDuringCall;
    check(api, api->PJRT_Client_BufferFromHostBuffer(&args), "PJRT_Client_BufferFromHostBuffer");
    Handle<PJRT_Event> done(args.done_with_host_buffer, Release{api});
    if (!args.buffer) throw std::runtime_error("PJRT returned an empty input buffer");
    return Handle<PJRT_Buffer>(args.buffer, Release{api});
#endif
  }

  void run(const std::int32_t *graph, const void *dr, void *result) const {
#ifdef CURATOR_PJRT_HALO
    // The evaluation worker has its own thread-local CUDA device.
    if (ordinal >= 0) halo_detail::check_cuda(cudaSetDevice(ordinal));
#endif
    if (!graph || !dr || !result) throw std::invalid_argument("Null PJRT host buffer");
    if (graph[0] < 0 || graph[0] > atoms || graph[1] < 0 || graph[1] > edges)
      throw std::invalid_argument("PJRT graph counts exceed the compiled capacities");
    const std::int64_t graph_shape[] = {2 + atoms + 2 * edges};
    const std::int64_t dr_shape[] = {edges, 3};
#ifdef CURATOR_PJRT_CUDA
    CudaTransfers::Frame frame(*transfers);
#endif
    auto indices = upload(graph, PJRT_Buffer_Type_S32, graph_shape, 1);
    auto vectors = upload(dr, precision, dr_shape, 2);
    PJRT_Buffer *inputs[] = {indices.get(), vectors.get()};
    PJRT_Buffer *outputs[] = {nullptr};
    PJRT_Buffer **input_lists[] = {inputs};
    PJRT_Buffer **output_lists[] = {outputs};
    auto options = PJRT_ARGS(PJRT_ExecuteOptions);
    auto execute = PJRT_ARGS(PJRT_LoadedExecutable_Execute_Args);
#ifdef CURATOR_PJRT_CUDA
    constexpr std::int64_t keep[] = {0, 1};
    options.non_donatable_input_indices = keep;
    options.num_non_donatable_input_indices = std::size(keep);
    execute.device_complete_events = &frame.done;
#endif
    execute.executable = executable.get();
    execute.options = &options;
    execute.argument_lists = input_lists;
    execute.num_args = 2;
    execute.num_devices = 1;
    execute.output_lists = output_lists;
    check(api, api->PJRT_LoadedExecutable_Execute(&execute), "PJRT_LoadedExecutable_Execute");
    Handle<PJRT_Buffer> output(outputs[0], Release{api});
    if (!output) throw std::runtime_error("PJRT returned an empty result buffer");

#ifdef CURATOR_PJRT_CUDA
    transfers->download(output.get(), result, result_size * width);
    frame.finish();
#else
    auto copy = PJRT_ARGS(PJRT_Buffer_ToHostBuffer_Args);
    copy.src = output.get();
    copy.dst = result;
    copy.dst_size = result_size * width;
    check(api, api->PJRT_Buffer_ToHostBuffer(&copy), "PJRT_Buffer_ToHostBuffer");
    Handle<PJRT_Event> event(copy.event, Release{api});
    if (!event) throw std::runtime_error("Missing PJRT copy completion event");
    auto wait = PJRT_ARGS(PJRT_Event_Await_Args);
    wait.event = event.get();
    check(api, api->PJRT_Event_Await(&wait), "PJRT_Event_Await");
#endif
  }
};

#undef PJRT_ARGS

PjrtRunner::PjrtRunner(const std::string &path, int max_atoms, int max_edges, bool fp64,
                       int mpi_device) {
  constexpr auto limit = std::numeric_limits<std::int32_t>::max();
  if (max_atoms < 1 || max_edges < 1 || 2LL + max_atoms + 2LL * max_edges > limit ||
      max_atoms + 3LL * max_edges > limit)
    throw std::invalid_argument("Invalid PJRT graph capacities");
  impl_ = std::make_unique<Impl>(read_program(path), max_atoms, max_edges, fp64, mpi_device);
}

PjrtRunner::~PjrtRunner() = default;

const char *PjrtRunner::transfer_mode() {
#ifdef CURATOR_PJRT_CUDA
  return "cuda_stream";
#else
  return "pjrt_host";
#endif
}

void PjrtRunner::run(const std::int32_t *graph, const void *dr, void *result) {
  impl_->run(graph, dr, result);
}

}  // namespace curator
