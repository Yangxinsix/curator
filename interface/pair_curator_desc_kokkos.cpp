/* ----------------------------------------------------------------------
   CURATOR descriptor-model fast path for LAMMPS/Kokkos.

   The LAMMPS-facing code owns only topology/geometry/scatter.  Descriptor
   mathematics is compiled from CURATOR's existing native CUDA source.
------------------------------------------------------------------------- */

#include "pair_curator_desc_kokkos.h"

#include "atom_kokkos.h"
#include "atom_masks.h"
#include "comm.h"
#include "error.h"
#include "force.h"
#include "kokkos.h"
#include "memory.h"
#include "memory_kokkos.h"
#include "neigh_list_kokkos.h"
#include "neigh_request.h"
#include "neighbor.h"
#include "update.h"
#include "utils.h"

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime.h>

#include "curator_cdesc.h"
#include "mtp/mtp_cuda.h"
#include "nep/nep_cuda.h"

#include <torch/types.h>
#include "curator_cuda.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <type_traits>
#include <unordered_map>

using namespace LAMMPS_NS;
namespace {

// CommKokkos copies these flags after pair initialization. The classic
// reverse path explicitly syncs forces to the host before the MPI send.
bool host_staging(const KokkosLMP &kk)
{
  return !kk.gpu_aware_flag && kk.exchange_comm_classic && kk.forward_comm_classic &&
      kk.reverse_comm_classic;
}

constexpr const char *host_staging_error =
    "Native Curator MPI requires Kokkos host staging (-pk kokkos neigh half newton on gpu/aware off comm no)";

template <class View>
torch::Tensor tensor_from_view(const View &view, at::IntArrayRef shape,
                               const torch::TensorOptions &options)
{
#if __has_include(<ATen/ops/from_blob.h>)
  // Kokkos owns these views on the device checked in compute(). Supply it
  // explicitly so LibTorch need not query each borrowed pointer's attributes.
  return at::for_blob(view.data(), shape).options(options).target_device(options.device()).make_tensor();
#else
  return torch::from_blob(view.data(), shape, options);
#endif
}

size_t tensor_bytes(const torch::Tensor &tensor)
{
  return tensor.defined() ? tensor.numel() * tensor.element_size() : 0;
}

// All lanes vote, including inactive lanes in the last chunk. Prefixes
// count only lower-numbered live lanes so compaction preserves CSR order.
struct ExactRowVote {
  int count;
  int prefix;
};

KOKKOS_INLINE_FUNCTION ExactRowVote exact_row_vote(bool active, unsigned lane)
{
#ifdef __CUDA_ARCH__
  const unsigned mask = __ballot_sync(0xffffffffu, active);
  return {__popc(mask), __popc(mask & ((1u << lane) - 1u))};
#else
  (void) active;
  (void) lane;
  Kokkos::abort("curator/kk exact row voting requires CUDA");
  return {};
#endif
}

struct CalibratedEnergy {
  const float *values;
  const int64_t *types;
  const float *shifts;
  float scale;

  KOKKOS_INLINE_FUNCTION float operator()(int i) const
  {
    return scale * values[i] + shifts[types[i]];
  }
};

// CDESC has already checked shape, bounds, dtype and digest on the host.
torch::Tensor model_tensor(const curator::cdesc::Fields &fields, uint32_t id,
                           const torch::Device &device)
{
  const auto &field = curator::cdesc::required_field(fields, id);
  const std::vector<int64_t> shape(field.shape.begin(), field.shape.end());
  const auto dtype = field.dtype == 1 ? torch::kFloat32 : torch::kInt32;
  auto host = torch::empty(shape, torch::TensorOptions().dtype(dtype));
  if (!field.data.empty()) std::memcpy(host.data_ptr(), field.data.data(), field.data.size());
  return host.to(device, dtype == torch::kInt32 ? torch::kInt64 : dtype);
}

}  // namespace

template <class DeviceType>
struct PairCuratorDescKokkos<DeviceType>::Parameters {
  std::vector<torch::Tensor> tensors;
};

template <class DeviceType>
PairCuratorDescKokkos<DeviceType>::PairCuratorDescKokkos(LAMMPS *lmp) : Pair(lmp)
{
  if (!lmp->kokkos)
    throw std::runtime_error("Native Curator requires Kokkos enabled with -k on");
  const DeviceType exec;
  gpu_ = exec.cuda_device();
  if (comm->nprocs > 1) validate_mpi_devices();
  const c10::cuda::CUDAGuard device_guard(gpu_);
  restartinfo = 0;
  respa_enable = 0;
  manybody_flag = 1;
  one_coeff = 1;
  no_virial_fdotr_compute = 1;
  kokkosable = 1;
  reverse_comm_device = 1;
  execution_space = ExecutionSpaceFromDevice<DeviceType>::space;
  datamask_read = X_MASK | F_MASK | TYPE_MASK;
  datamask_modify = F_MASK | ENERGY_MASK | VIRIAL_MASK;
  centroidstressflag = CENTROID_NOTAVAIL;
  const auto enabled = [lmp](const char *name) {
    const auto *value = std::getenv(name);
    return value && *value && utils::logical(FLERR, value, true, lmp);
  };
  if (const char *mode = std::getenv("CURATOR_DESC_NEIGHBORS"); mode && *mode) {
    if (std::strcmp(mode, "full") == 0) neighbor_mode_ = NeighborMode::Full;
    else if (std::strcmp(mode, "auto") == 0) neighbor_mode_ = NeighborMode::Auto;
    else if (std::strcmp(mode, "exact") != 0)
      throw std::runtime_error("CURATOR_DESC_NEIGHBORS must be exact, full or auto");
  }
  report_memory_ = enabled("CURATOR_DESC_REPORT_MEMORY");
  report_neighbor_stats_ = enabled("CURATOR_DESC_REPORT_NEIGHBOR_STATS") && comm->me == 0;
  if (report_neighbor_stats_)
    d_exact_sizes_ = Kokkos::View<int32_t *, DeviceType>("curator_desc:exact_sizes", 3);
  profile_stages_ = enabled("CURATOR_DESC_PROFILE_STAGES");
  benchmark_device_virial_ = enabled("CURATOR_DESC_BENCHMARK_DEVICE_VIRIAL");
  single_enable = 0;
  if (benchmark_device_virial_)
    d_benchmark_virial_ = Kokkos::View<EV_FLOAT, DeviceType>("curator_desc:benchmark_virial");
  if (profile_stages_) {
    for (auto &event : profile_events_) {
      const cudaError_t status = cudaEventCreateWithFlags(&event, cudaEventDefault);
      if (status != cudaSuccess)
        throw std::runtime_error(fmt::format("Could not create curator/kk profiling event: {}",
                                             cudaGetErrorString(status)));
    }
  }
}

template <class DeviceType>
void PairCuratorDescKokkos<DeviceType>::validate_mpi_devices() const
{
#if defined(MPI_VERSION) && MPI_VERSION >= 3
  MPI_Comm node = MPI_COMM_NULL;
  if (MPI_Comm_split_type(world, MPI_COMM_TYPE_SHARED, comm->me, MPI_INFO_NULL, &node) != MPI_SUCCESS ||
      node == MPI_COMM_NULL)
    throw std::runtime_error("Could not determine the native Curator MPI shared-memory domain");
  int ranks = 0;
  const int status = MPI_Comm_size(node, &ranks);
  if (MPI_Comm_free(&node) != MPI_SUCCESS || status != MPI_SUCCESS)
    throw std::runtime_error("Could not check the native Curator MPI node size");
  if (ranks != comm->nprocs)
    throw std::runtime_error("Native Curator MPI requires all ranks on a single node");

  // CUDA_VISIBLE_DEVICES can map a different physical GPU to ordinal 0 on
  // each rank. Reject sharing a physical GPU, including separate MIG slices.
  struct Binding {
    int ordinal;
    char pci[32];
    int staging;
  };
  // Report local configuration failures after the collective on every rank.
  Binding local{gpu_, {}, host_staging(*lmp->kokkos)};
  if (cudaDeviceGetPCIBusId(local.pci, sizeof(local.pci), gpu_) != cudaSuccess)
    local.pci[0] = '\0';
  std::vector<Binding> bindings(ranks);
  if (MPI_Allgather(&local, sizeof(local), MPI_BYTE, bindings.data(), sizeof(local), MPI_BYTE, world)
      != MPI_SUCCESS)
    throw std::runtime_error("Could not gather native Curator MPI device mappings");

  for (int i = 0; i < ranks; ++i) {
    if (!bindings[i].staging)
      throw std::runtime_error(fmt::format("{} on rank {}", host_staging_error, i));
    if (!bindings[i].pci[0])
      throw std::runtime_error(fmt::format(
          "Could not read PCI bus ID for Kokkos device {} on rank {}", bindings[i].ordinal, i));
    for (int j = 0; j < i; ++j)
      if (std::strcmp(bindings[i].pci, bindings[j].pci) == 0)
        throw std::runtime_error(fmt::format(
            "Native Curator MPI requires one GPU per rank. Ranks {} and {} share PCI device {}",
            j, i, bindings[i].pci));
  }
  if (comm->me == 0)
    for (int i = 0; i < ranks; ++i)
      utils::logmesg(lmp, "Curator native_cuda MPI rank {}/{} Kokkos device {} PCI {} (gpu/aware off)\n",
                     i, ranks, bindings[i].ordinal, bindings[i].pci);
#else
  throw std::runtime_error("Native Curator multi-rank execution requires MPI 3 or newer");
#endif
}

template <class DeviceType>
PairCuratorDescKokkos<DeviceType>::~PairCuratorDescKokkos()
{
  if (report_neighbor_stats_ && comm->me == 0) {
    const char *mode = neighbor_mode_ == NeighborMode::Exact ? "exact" :
        neighbor_mode_ == NeighborMode::Full ? "full" : "auto";
    const char *path = !global_rebuilds_ ? "unused" :
        geometry_path_ == GeometryPath::ZeroSkin ? "zero_skin" :
        geometry_path_ == GeometryPath::Full ? "full" : "exact";
    // Uncompacted paths measure submitted candidates, not active edges.
    // Only exact steps contribute to the exact min/max across multiple runs.
    const bool exact = exact_compactions_ && geometry_path_ == GeometryPath::Exact;
    const auto sizes = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), d_exact_sizes_);
    std::printf(
        "CURATOR_DESC_NEIGHBOR_STATS {\"mode\":\"%s\",\"path\":\"%s\","
        "\"full_edges\":%d,\"processed_edges\":%d,\"exact_edges\":%s,"
        "\"min_exact_edges\":%s,\"max_exact_edges\":%s,"
        "\"global_rebuilds\":%llu,\"exact_compactions\":%llu,"
        "\"skin_zero_fast_path_steps\":%llu,\"full_skin_steps\":%llu}\n",
        mode, path, num_full_edges_, exact ? sizes(0) : num_full_edges_,
        exact ? std::to_string(sizes(0)).c_str() : "null",
        exact_compactions_ ? std::to_string(sizes(1)).c_str() : "null",
        exact_compactions_ ? std::to_string(sizes(2)).c_str() : "null",
        static_cast<unsigned long long>(global_rebuilds_),
        static_cast<unsigned long long>(exact_compactions_),
        static_cast<unsigned long long>(skin_zero_fast_path_steps_),
        static_cast<unsigned long long>(full_skin_steps_));
    std::fflush(stdout);
  }
  if (profile_stages_ && comm->me == 0) {
    const double rebuild_average = profile_rebuild_steps_
        ? profile_topology_ms_ / profile_rebuild_steps_
        : 0.0;
    const double fast_average = profile_fast_steps_
        ? profile_fast_geometry_ms_ / profile_fast_steps_
        : 0.0;
    const double full_average = profile_full_steps_
        ? profile_full_geometry_ms_ / profile_full_steps_
        : 0.0;
    const double compact_average = profile_compact_steps_
        ? profile_compact_geometry_ms_ / profile_compact_steps_
        : 0.0;
    const double model_average = profile_steps_ ? profile_model_ms_ / profile_steps_ : 0.0;
    const double output_average = profile_steps_ ? profile_output_ms_ / profile_steps_ : 0.0;
    std::printf(
        "CURATOR_DESC_STAGE_PROFILE {\"steps\":%llu,\"rebuild_steps\":%llu,"
        "\"skin_zero_fast_path_steps\":%llu,\"exact_compact_steps\":%llu,"
        "\"full_skin_steps\":%llu,\"topology_ingest_ms_per_rebuild\":%.9f,"
        "\"full_skin_geometry_ms_per_step\":%.9f,"
        "\"skin_zero_geometry_ms_per_step\":%.9f,"
        "\"exact_compact_geometry_ms_per_step\":%.9f,"
        "\"model_ms_per_step\":%.9f,\"output_ms_per_step\":%.9f}\n",
        static_cast<unsigned long long>(profile_steps_),
        static_cast<unsigned long long>(profile_rebuild_steps_),
        static_cast<unsigned long long>(profile_fast_steps_),
        static_cast<unsigned long long>(profile_compact_steps_),
        static_cast<unsigned long long>(profile_full_steps_), rebuild_average,
        full_average, fast_average, compact_average, model_average, output_average);
    std::fflush(stdout);
  }
  for (auto &event : profile_events_) {
    if (event) cudaEventDestroy(event);
    event = nullptr;
  }
  if (allocated) {
    memory->destroy(setflag);
    memory->destroy(cutsq);
    memory->destroy(type_to_model_);
  }
  memoryKK->destroy_kokkos(k_eatom_, eatom);
  memoryKK->destroy_kokkos(k_vatom_, vatom);
}

template <class DeviceType>
auto PairCuratorDescKokkos<DeviceType>::choose_geometry_path() const -> GeometryPath
{
  const double exact_cutoff = std::max(cutoff_, angular_cutoff_);
  const double tolerance =
      32.0 * std::numeric_limits<double>::epsilon() * std::max(1.0, exact_cutoff);
  if (std::abs(neighbor->skin) <= tolerance &&
      neighbor->cutneighmax <= exact_cutoff + tolerance)
    return GeometryPath::ZeroSkin;
  // The larger cutoff of a hybrid style can inflate the candidate list.
  // Stay conservative until the measured crossover justifies more padding.
  constexpr double auto_radius_ratio = 1.05;
  if (neighbor_mode_ == NeighborMode::Full ||
      (neighbor_mode_ == NeighborMode::Auto &&
       neighbor->cutneighmax <= auto_radius_ratio * exact_cutoff))
    return GeometryPath::Full;
  return GeometryPath::Exact;
}

template <class DeviceType>
void PairCuratorDescKokkos<DeviceType>::settings(int narg, char **)
{
  if (narg != 0) throw std::runtime_error("Illegal pair_style curator/kk command");
}

template <class DeviceType>
void PairCuratorDescKokkos<DeviceType>::allocate()
{
  allocated = 1;
  const int n = atom->ntypes;
  memory->create(setflag, n + 1, n + 1, "pair:setflag");
  memory->create(cutsq, n + 1, n + 1, "pair:cutsq");
  memory->create(type_to_model_, n + 1, "curator_desc:type_to_model");
}

template <class DeviceType>
void PairCuratorDescKokkos<DeviceType>::load_model(const std::string &path)
{
  const torch::Device device(torch::kCUDA, gpu_);
  curator::set_cuda_allocator_limit(gpu_);

  try {
    using curator::cdesc::read_cdesc;
    using curator::cdesc::required_field;
    using curator::cdesc::scalar_field;
    const auto file = read_cdesc(path);
    const auto &fields = file.fields;
    model_kind_ = file.model_kind == 1 ? ModelKind::NEP : ModelKind::MTP;
    species_ = file.species;
    parameter_sha256_hex_ = file.parameter_sha256;
    cutoff_ = scalar_field<float>(fields, 1, 1);
    average_neighbors_ = scalar_field<float>(fields, 3, 1);
    energy_scale_ = scalar_field<float>(fields, 8, 1);
    const auto &shifts = required_field(fields, 9);
    species_shift_.resize(species_.size());
    std::memcpy(species_shift_.data(), shifts.data.data(), shifts.data.size());

    params_ = std::make_unique<Parameters>();
    auto &weights = params_->tensors;
    if (model_kind_ == ModelKind::NEP) {
      angular_cutoff_ = scalar_field<float>(fields, 2, 1);
      l_max_ = scalar_field<int32_t>(fields, 4, 2);
      include_q_222_ = scalar_field<uint8_t>(fields, 5, 3);
      include_q_1111_ = scalar_field<uint8_t>(fields, 6, 3);
      typewise_network_ = scalar_field<uint8_t>(fields, 7, 3);
      for (uint32_t id = 100; id <= 107; ++id)
        weights.push_back(model_tensor(fields, id, device));
      weights[6] = weights[6].reshape({1});
    } else {
      angular_cutoff_ = cutoff_;
      n_max_ = scalar_field<int32_t>(fields, 405, 2);
      radial_prefactor_ = scalar_field<float>(fields, 406, 1);
      cutoff_power_ = scalar_field<float>(fields, 407, 1);
      cosine_cutoff_ = scalar_field<uint8_t>(fields, 408, 3);
      for (uint32_t id = 400; id <= 404; ++id)
        weights.push_back(model_tensor(fields, id, device));
    }
    model_bytes_ = species_shift_.size() * sizeof(float);
    for (const auto &tensor : weights) model_bytes_ += tensor_bytes(tensor);
    model_loaded_ = true;
  } catch (const std::exception &e) {
    throw std::runtime_error(fmt::format("Could not load native Curator model: {}", e.what()));
  }
}

template <class DeviceType>
void PairCuratorDescKokkos<DeviceType>::validate_payload(
    const std::vector<std::string> &elements, const std::string &digest) const
{
  if (elements != species_ || digest != parameter_sha256_hex_)
    throw std::runtime_error("Native Curator parameters or species order disagree with the manifest");
}

template <class DeviceType>
void PairCuratorDescKokkos<DeviceType>::coeff(int narg, char **arg)
{
  if (!allocated) allocate();
  if (narg != atom->ntypes + 3 || std::strcmp(arg[0], "*") != 0 ||
      std::strcmp(arg[1], "*") != 0)
    throw std::runtime_error("Incorrect args for pair coefficients");

  const DeviceType exec;
  if (exec.cuda_device() != gpu_)
    throw std::runtime_error("Kokkos CUDA device changed before loading native Curator");
  // CUDAStreamGuard selects both the stream and its device for the weights
  // and subsequent Kokkos type/shift allocations.
  const c10::cuda::CUDAStreamGuard guard(at::cuda::getStreamFromExternal(exec.cuda_stream(), gpu_));
  load_model(arg[2]);
  topology_list_ = nullptr;

  std::unordered_map<std::string, int> species_index;
  for (int i = 0; i < static_cast<int>(species_.size()); ++i)
    species_index[species_[i]] = i;
  type_to_model_[0] = -1;
  for (int type = 1; type <= atom->ntypes; ++type) {
    const auto found = species_index.find(arg[type + 2]);
    if (found == species_index.end())
      throw std::runtime_error(fmt::format("Element {} is not present in curator/kk model", arg[type + 2]));
    type_to_model_[type] = found->second;
  }

  for (int i = 1; i <= atom->ntypes; ++i)
    for (int j = i; j <= atom->ntypes; ++j) {
      setflag[i][j] = 1;
      cutsq[i][j] = std::max(cutoff_, angular_cutoff_) *
          std::max(cutoff_, angular_cutoff_);
    }

  d_type_to_model_ =
      Kokkos::View<int64_t *, DeviceType>("curator_desc:type_map", atom->ntypes + 1);
  auto h_map = Kokkos::create_mirror_view(d_type_to_model_);
  for (int type = 0; type <= atom->ntypes; ++type) h_map(type) = type_to_model_[type];
  Kokkos::deep_copy(d_type_to_model_, h_map);
  d_species_shift_ =
      Kokkos::View<float *, DeviceType>("curator_desc:species_shift", species_shift_.size());
  auto h_shift = Kokkos::create_mirror_view(d_species_shift_);
  for (int type = 0; type < static_cast<int>(species_shift_.size()); ++type)
    h_shift(type) = species_shift_[type];
  Kokkos::deep_copy(d_species_shift_, h_shift);
}

template <class DeviceType>
double PairCuratorDescKokkos<DeviceType>::init_one(int, int)
{
  return std::max(cutoff_, angular_cutoff_);
}

template <class DeviceType>
void PairCuratorDescKokkos<DeviceType>::init_style()
{
  if (!model_loaded_) error->one(FLERR, "Pair style curator/kk model is not loaded");
  if (comm->nprocs > 1 && !host_staging(*lmp->kokkos))
    error->one(FLERR, host_staging_error);
  if (!std::is_same_v<DeviceType, LMPDeviceType>)
    error->one(FLERR, "Pair style curator/kk has no host implementation");
  if (!force->newton_pair)
    error->one(FLERR, "Pair style curator/kk requires newton pair on");
  if (lmp->kokkos->neighflag == FULL)
    error->one(FLERR,
               "Pair style curator/kk requires Kokkos half neighbor storage "
               "from which it requests a full list");

  topology_list_ = nullptr;
  auto request = neighbor->add_request(this, NeighConst::REQ_FULL);
  request->set_kokkos_device(true);
  request->set_kokkos_host(false);
}

// Native CUDA kernels address each edge component as 3 * edge + component
// with signed int indexing. An exact-mode candidate CSR only needs int32
// offsets until the geometry is compacted and submitted to the kernels.
static constexpr int64_t max_descriptor_edges = std::numeric_limits<int>::max() / 3;

template <class DeviceType>
void PairCuratorDescKokkos<DeviceType>::rebuild_topology()
{
  const int nlocal = atom->nlocal;
  const int nall = atom->nlocal + atom->nghost;
  auto *k_list = static_cast<NeighListKokkos<DeviceType> *>(list);
  if (list->inum != nlocal)
    error->one(FLERR, "curator/kk full list must contain every owned atom");

  geometry_path_ = choose_geometry_path();
  const bool keep_full = geometry_path_ != GeometryPath::Exact;
  const bool build_int64_csr = model_kind_ != ModelKind::NEP;
  DeviceType exec;
  auto d_numneigh = k_list->d_numneigh;
  auto d_lammps_neighbors = k_list->d_neighbors;

  if (nlocal > row_capacity_ || !d_full_row_ptr_.data()) {
    row_capacity_ = std::max<int64_t>(row_capacity_, nlocal);
    d_row_offsets_ = Kokkos::View<int32_t *, DeviceType>(
        Kokkos::view_alloc(Kokkos::WithoutInitializing, "curator_desc:row_offsets"),
        row_capacity_ + 1);
    d_row_centers_ = Kokkos::View<int32_t *, DeviceType>(
        Kokkos::view_alloc(Kokkos::WithoutInitializing, "curator_desc:row_centers"),
        row_capacity_);
    d_full_row_ptr_ = Kokkos::View<int32_t *, DeviceType>(
        Kokkos::view_alloc(Kokkos::WithoutInitializing, "curator_desc:full_row_ptr"),
        row_capacity_ + 1);
  }
  if (!keep_full && d_exact_counts_.extent(0) < static_cast<size_t>(row_capacity_))
    d_exact_counts_ = Kokkos::View<int32_t *, DeviceType>(
        Kokkos::view_alloc(Kokkos::WithoutInitializing, "curator_desc:exact_counts"),
        row_capacity_);
  if (build_int64_csr &&
      d_row_ptr64_.extent(0) < static_cast<size_t>(row_capacity_ + 1))
    d_row_ptr64_ = Kokkos::View<int64_t *, DeviceType>(
        Kokkos::view_alloc(Kokkos::WithoutInitializing, "curator_desc:row_ptr64"),
        row_capacity_ + 1);

  int64_t total_edges = 0;
  auto full_row_ptr = d_full_row_ptr_;
  Kokkos::parallel_scan(
      "curator_desc:scan_neighbors", Kokkos::RangePolicy<DeviceType>(exec, 0, nlocal),
      KOKKOS_LAMBDA(const int row, int64_t &update, const bool final) {
        const int center = row;
        if (final) full_row_ptr(row) = static_cast<int32_t>(update);
        update += d_numneigh(center);
      },
      total_edges);

  if (total_edges < 0 || total_edges > std::numeric_limits<int32_t>::max())
    error->one(FLERR, "curator/kk neighbor list exceeds int32 capacity");
  if (keep_full && total_edges > max_descriptor_edges)
    error->one(FLERR, "curator/kk full list exceeds native CUDA edge indexing capacity");
  num_full_edges_ = static_cast<int>(total_edges);
  if (report_neighbor_stats_) ++global_rebuilds_;
  if (num_full_edges_ > edge_capacity_ || !d_neighbors_.data()) {
    edge_capacity_ = std::max<int64_t>(1, num_full_edges_);
    d_centers_ = Kokkos::View<int32_t *, DeviceType>(
        Kokkos::view_alloc(Kokkos::WithoutInitializing, "curator_desc:centers"),
        edge_capacity_);
    d_neighbors_ = Kokkos::View<int32_t *, DeviceType>(
        Kokkos::view_alloc(Kokkos::WithoutInitializing, "curator_desc:neighbors"),
        edge_capacity_);
    d_edge_diff_ = Kokkos::View<float **, Kokkos::LayoutRight, DeviceType>(
        Kokkos::view_alloc(Kokkos::WithoutInitializing, "curator_desc:edge_diff"),
        edge_capacity_, 3);
  }
  if (!keep_full && d_full_neighbors_.extent(0) < static_cast<size_t>(edge_capacity_)) {
    d_full_neighbors_ = Kokkos::View<int32_t *, DeviceType>(
        Kokkos::view_alloc(Kokkos::WithoutInitializing, "curator_desc:full_neighbors"),
        edge_capacity_);
    d_full_active_ = Kokkos::View<uint8_t *, DeviceType>(
        Kokkos::view_alloc(Kokkos::WithoutInitializing, "curator_desc:full_active"),
        edge_capacity_);
  }
  if (build_int64_csr) {
    if (d_centers64_.extent(0) < static_cast<size_t>(edge_capacity_)) {
      d_centers64_ = Kokkos::View<int64_t *, DeviceType>(
          Kokkos::view_alloc(Kokkos::WithoutInitializing, "curator_desc:centers64"),
          edge_capacity_);
      d_neighbors64_ = Kokkos::View<int64_t *, DeviceType>(
          Kokkos::view_alloc(Kokkos::WithoutInitializing, "curator_desc:neighbors64"),
          edge_capacity_);
    }
  }
  if (nall > atom_capacity_) {
    atom_capacity_ = nall;
    d_atom_types_ = Kokkos::View<int64_t *, DeviceType>(
        Kokkos::view_alloc(Kokkos::WithoutInitializing, "curator_desc:atom_types"),
        atom_capacity_);
  }

  // Keep the original ghost indices for LAMMPS force and virial scatter.
  // With no compaction the native CSR remains valid until the next rebuild.
  auto full_neighbors = keep_full ? d_neighbors_ : d_full_neighbors_;
  auto row_offsets = d_row_offsets_;
  auto row_centers = d_row_centers_;
  auto centers = d_centers_;
  auto row_ptr64 = d_row_ptr64_;
  auto centers64 = d_centers64_;
  auto neighbors64 = d_neighbors64_;
  const int final_edge_count = num_full_edges_;
  Kokkos::parallel_for(
      "curator_desc:flatten_neighbors",
      Kokkos::RangePolicy<DeviceType>(exec, 0, nlocal),
      KOKKOS_LAMBDA(const int row) {
        const int center = row;
        const int begin = full_row_ptr(row);
        const int count = d_numneigh(center);
        if (keep_full) {
          row_offsets(row) = begin;
          row_centers(row) = center;
          if (build_int64_csr) row_ptr64(row) = begin;
        }
        for (int jj = 0; jj < count; ++jj) {
          const int edge = begin + jj;
          const int neighbor = d_lammps_neighbors(center, jj) & NEIGHMASK;
          full_neighbors(edge) = neighbor;
          if (keep_full) {
            centers(edge) = center;
            if (build_int64_csr) {
              centers64(edge) = center;
              neighbors64(edge) = neighbor;
            }
          }
        }
      });
  Kokkos::parallel_for(
      "curator_desc:finish_full_row_ptr", Kokkos::RangePolicy<DeviceType>(exec, 0, 1),
      KOKKOS_LAMBDA(const int) {
        full_row_ptr(nlocal) = final_edge_count;
        if (keep_full && build_int64_csr) row_ptr64(nlocal) = final_edge_count;
      });

  cached_nlocal_ = nlocal;
  cached_nall_ = nall;
  topology_ncalls_ = neighbor->ncalls;
  topology_lastcall_ = neighbor->lastcall;
  topology_nextsort_ = atom->nextsort;
  topology_list_ = list;
  neighbor_bytes_ =
      (d_row_offsets_.size() + d_row_centers_.size() + d_exact_counts_.size() + d_exact_sizes_.size() +
       d_full_row_ptr_.size() + d_full_neighbors_.size() + d_centers_.size() +
       d_neighbors_.size()) * sizeof(int32_t) +
      d_full_active_.size() * sizeof(uint8_t) + d_edge_diff_.size() * sizeof(float) +
      (d_atom_types_.size() + d_row_ptr64_.size() + d_centers64_.size() +
       d_neighbors64_.size()) * sizeof(int64_t);
}

template <class DeviceType>
void PairCuratorDescKokkos<DeviceType>::update_geometry_and_types()
{
  auto *atom_kk = static_cast<AtomKokkos *>(atom);
  const int nall = atom->nlocal + atom->nghost;
  DeviceType exec;
  auto x = atom_kk->k_x.template view<DeviceType>();
  auto type = atom_kk->k_type.template view<DeviceType>();
  auto full_row_ptr = d_full_row_ptr_;
  auto full_neighbors = d_full_neighbors_;
  auto full_active = d_full_active_;
  auto exact_counts = d_exact_counts_;
  auto row_offsets = d_row_offsets_;
  auto row_centers = d_row_centers_;
  auto centers = d_centers_;
  auto neighbors = d_neighbors_;
  auto edge_diff = d_edge_diff_;
  auto atom_types = d_atom_types_;
  auto type_map = d_type_to_model_;
  auto row_ptr64 = d_row_ptr64_;
  auto centers64 = d_centers64_;
  auto neighbors64 = d_neighbors64_;
  const int nlocal = atom->nlocal;
  const bool build_int64_csr = model_kind_ != ModelKind::NEP;
  const float exact_cutoff =
      static_cast<float>(std::max(cutoff_, angular_cutoff_));

  Kokkos::parallel_for(
      "curator_desc:atom_types", Kokkos::RangePolicy<DeviceType>(exec, 0, nall),
      KOKKOS_LAMBDA(const int atom_index) { atom_types(atom_index) = type_map(type(atom_index)); });

  // Both descriptor kernels independently gate energy and gradients at
  // their own cutoffs. No host-result scan is needed between list rebuilds.
  if (geometry_path_ != GeometryPath::Exact) {
    edge_slots_ = num_full_edges_;
    if (report_neighbor_stats_) {
      if (geometry_path_ == GeometryPath::ZeroSkin) ++skin_zero_fast_path_steps_;
      else ++full_skin_steps_;
    }
    Kokkos::parallel_for(
        "curator_desc:cached_geometry",
        Kokkos::RangePolicy<DeviceType>(exec, 0, edge_slots_),
        KOKKOS_LAMBDA(const int edge) {
          const int i = centers(edge);
          const int j = neighbors(edge);
          edge_diff(edge, 0) = static_cast<float>(x(j, 0) - x(i, 0));
          edge_diff(edge, 1) = static_cast<float>(x(j, 1) - x(i, 1));
          edge_diff(edge, 2) = static_cast<float>(x(j, 2) - x(i, 2));
        });
    return;
  }

  // LAMMPS owns a full skin list which is rebuilt only according to its
  // normal displacement policy.  Exact membership is geometry-dependent,
  // however, so count it on every force evaluation.  Computing distance in
  // float matches the geometry consumed by all current native descriptors.

  // CUDA TeamPolicy with vector length one maps consecutive team ranks
  // to consecutive lanes. Assign complete warps, never partial rows, to a
  // team. Widen candidate offsets before adding lanes near INT32_MAX.
  constexpr int warp_width = 32;
  constexpr int rows_per_team = 4;
  using RowPolicy = Kokkos::TeamPolicy<DeviceType>;
  using RowTeam = typename RowPolicy::member_type;
  const RowPolicy row_policy(exec, (nlocal + rows_per_team - 1) / rows_per_team,
                              rows_per_team * warp_width, 1);
  Kokkos::parallel_for(
      "curator_desc:count_exact_neighbors", row_policy,
      KOKKOS_LAMBDA(const RowTeam &team) {
        const int i = team.league_rank() * rows_per_team + team.team_rank() / warp_width;
        if (i >= nlocal) return;
        const unsigned lane = team.team_rank() % warp_width;
        const int end = full_row_ptr(i + 1);
        int count = 0;
        for (int64_t base = full_row_ptr(i); base < end; base += warp_width) {
          const int64_t edge = base + lane;
          bool active = false;
          if (edge < end) {
            const int j = full_neighbors(edge);
            const float dx = static_cast<float>(x(j, 0) - x(i, 0));
            const float dy = static_cast<float>(x(j, 1) - x(i, 1));
            const float dz = static_cast<float>(x(j, 2) - x(i, 2));
            active = sqrtf(dx * dx + dy * dy + dz * dz) < exact_cutoff;
            full_active(edge) = static_cast<uint8_t>(active);
          }
          count += exact_row_vote(active, lane).count;
        }
        if (lane == 0) exact_counts(i) = count;
      });

  // Scan once more than the row count to write the CSR sentinel. Passing
  // a scalar result to Kokkos would fence this stream and copy it to the CPU.
  auto *sizes = d_exact_sizes_.data();
  const bool first = exact_compactions_ == 0;
  const auto offsets = KOKKOS_LAMBDA(const int row, int64_t &update, const bool final) {
    if (final) {
      row_offsets(row) = static_cast<int32_t>(update);
      if (build_int64_csr) row_ptr64(row) = update;
      if (row < nlocal) row_centers(row) = row;
      else if (sizes) {
        sizes[0] = static_cast<int32_t>(update);
        if (first || update < sizes[1]) sizes[1] = sizes[0];
        if (first || update > sizes[2]) sizes[2] = sizes[0];
      }
    }
    if (row < nlocal) update += exact_counts(row);
  };
  const auto policy = Kokkos::RangePolicy<DeviceType>(exec, 0, nlocal + 1);
  edge_slots_ = num_full_edges_;
  if (num_full_edges_ <= max_descriptor_edges) {
    Kokkos::parallel_scan("curator_desc:scan_exact_neighbors", policy, offsets);
  } else {
    // A very large skin list can still fit after compaction. Only this case
    // needs the exact size on the host to protect 3 * edge CUDA indexing.
    int64_t total = 0;
    Kokkos::parallel_scan("curator_desc:scan_exact_neighbors", policy, offsets, total);
    if (total < 0 || total > max_descriptor_edges)
      error->one(FLERR, "curator/kk exact neighbor list exceeds native CUDA edge indexing capacity");
    edge_slots_ = static_cast<int>(total);
  }
  if (report_neighbor_stats_) ++exact_compactions_;

  Kokkos::parallel_for(
      "curator_desc:compact_exact_geometry", row_policy,
      KOKKOS_LAMBDA(const RowTeam &team) {
        const int i = team.league_rank() * rows_per_team + team.team_rank() / warp_width;
        if (i >= nlocal) return;
        const unsigned lane = team.team_rank() % warp_width;
        const int end = full_row_ptr(i + 1);
        int next = row_offsets(i);
        for (int64_t base = full_row_ptr(i); base < end; base += warp_width) {
          const int64_t edge = base + lane;
          const bool active = edge < end && full_active(edge);
          const auto vote = exact_row_vote(active, lane);
          const int output_edge = next + vote.prefix;
          next += vote.count;
          if (!active) continue;
          const int j = full_neighbors(edge);
          const float dx = static_cast<float>(x(j, 0) - x(i, 0));
          const float dy = static_cast<float>(x(j, 1) - x(i, 1));
          const float dz = static_cast<float>(x(j, 2) - x(i, 2));
          centers(output_edge) = i;
          neighbors(output_edge) = j;
          edge_diff(output_edge, 0) = dx;
          edge_diff(output_edge, 1) = dy;
          edge_diff(output_edge, 2) = dz;
          if (build_int64_csr) {
            centers64(output_edge) = i;
            neighbors64(output_edge) = j;
          }
        }
      });
}

template <class DeviceType>
void PairCuratorDescKokkos<DeviceType>::compute(int eflag, int vflag)
{
  const DeviceType exec;
  if (exec.cuda_device() != gpu_)
    error->one(FLERR, "Curator Kokkos views and model parameters must use the same CUDA device");
  const c10::cuda::CUDAStreamGuard guard(at::cuda::getStreamFromExternal(exec.cuda_stream(), gpu_));
  ev_init(eflag, vflag, 0);
  if (!force->newton_pair)
    error->one(FLERR, "Pair style curator/kk requires newton pair on");

  auto *atom_kk = static_cast<AtomKokkos *>(atom);
  atom_kk->sync(execution_space, X_MASK | F_MASK | TYPE_MASK);
  const int nlocal = atom->nlocal;
  const int nall = atom->nlocal + atom->nghost;
  const bool profile = profile_stages_;
  if (profile) cudaEventRecord(profile_events_[0], exec.cuda_stream());
  // Neighbor::ncalls is monotonic within one run, but Neighbor::init resets it
  // before a new setup.  A same-timestep `run 0` can therefore rebuild the
  // LAMMPS list with the same (ncalls,lastcall) pair and new ghost indices.
  // Invalidate on setup, migration and sorting even when the shape is unchanged.
  const bool topology_rebuilt = update->setupflag || topology_ncalls_ != neighbor->ncalls ||
      topology_lastcall_ != neighbor->lastcall || topology_nextsort_ != atom->nextsort ||
      topology_list_ != list || cached_nlocal_ != nlocal || cached_nall_ != nall ||
      geometry_path_ != choose_geometry_path();
  if (topology_rebuilt)
    rebuild_topology();
  if (profile) cudaEventRecord(profile_events_[1], exec.cuda_stream());
  update_geometry_and_types();
  if (profile) cudaEventRecord(profile_events_[2], exec.cuda_stream());

  const auto options = torch::TensorOptions().device(torch::Device(torch::kCUDA, gpu_));
  const auto float_options = options.dtype(torch::kFloat32);

  const bool compact = geometry_path_ == GeometryPath::Exact;
  const int32_t *edge_end = compact ? d_row_offsets_.data() + nlocal : nullptr;
  std::vector<torch::Tensor> output;
  size_t temporary_bytes = 0;
  if (nlocal == 0) {
    // Empty MPI subdomains contribute no descriptor work, but must continue
    // through the zero-length virial/reduction path below so every rank obeys
    // the same pressure and force communication contract.
    output = {torch::empty({0}, float_options),
              torch::empty({0, 3}, float_options)};
  } else {
    const auto &w = params_->tensors;
    const auto long_options = options.dtype(torch::kInt64);
    const auto edge_diff = tensor_from_view(d_edge_diff_, {edge_slots_, 3}, float_options);
    const auto atom_types = tensor_from_view(d_atom_types_, {nall}, long_options);
    if (model_kind_ == ModelKind::NEP) {
      const auto int_options = options.dtype(torch::kInt32);
      const auto row_offsets = tensor_from_view(d_row_offsets_, {nlocal + int(compact)}, int_options);
      const auto row_centers = tensor_from_view(d_row_centers_, {nlocal}, int_options);
      const auto centers = tensor_from_view(d_centers_, {edge_slots_}, int_options);
      const auto neighbors = tensor_from_view(d_neighbors_, {edge_slots_}, int_options);
      output = nep_forward_cuda(
          row_offsets, row_centers, centers, neighbors, edge_diff, atom_types,
          w[0], w[1], w[2], w[3], w[4], w[5], w[6], w[7], nlocal,
          cutoff_, angular_cutoff_, average_neighbors_, l_max_,
          include_q_222_, include_q_1111_, typewise_network_, true);
    } else {
      const auto row_ptr64 = tensor_from_view(d_row_ptr64_, {nlocal + 1}, long_options);
      const auto centers64 = tensor_from_view(d_centers64_, {edge_slots_}, long_options);
      const auto neighbors64 = tensor_from_view(d_neighbors64_, {edge_slots_}, long_options);
      output = mtp_forward_cuda(
          row_ptr64, centers64, neighbors64, edge_diff, atom_types, w[0], w[1],
          w[2], w[3], w[4], nlocal, cutoff_, radial_prefactor_, cutoff_power_,
          average_neighbors_, n_max_, cosine_cutoff_, {}, true, true, &temporary_bytes);
    }
  }
  if (profile) cudaEventRecord(profile_events_[3], exec.cuda_stream());

  const torch::Tensor &atomic_energy = output[0];
  const torch::Tensor &edge_gradient = output[1];
  auto f = atom_kk->k_f.template view<DeviceType>();
  using UnmanagedGradient =
      Kokkos::View<float **, Kokkos::LayoutRight, DeviceType,
                   Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
  UnmanagedGradient gradient(edge_gradient.data_ptr<float>(), edge_slots_, 3);
  auto edge_diff_view = d_edge_diff_;
  auto centers_view = d_centers_;
  auto neighbors_view = d_neighbors_;

  if (vflag_atom) {
    if (k_vatom_.extent(0) < static_cast<size_t>(maxvatom)) {
      memoryKK->destroy_kokkos(k_vatom_, vatom);
      memoryKK->create_kokkos(k_vatom_, vatom, maxvatom, 6, "pair:vatom");
    }
    Kokkos::deep_copy(exec, k_vatom_.template view<DeviceType>(), 0.0);
  }
  auto d_vatom = k_vatom_.template view<DeviceType>();
  const bool tally_atom_virial = vflag_atom;
  const float force_scale = energy_scale_;

  Kokkos::parallel_for(
      "curator_desc:scatter_force_virial",
      Kokkos::RangePolicy<DeviceType>(exec, 0, edge_slots_),
      KOKKOS_LAMBDA(const int edge) {
        if (edge_end && edge >= *edge_end) return;
        const int i = centers_view(edge);
        const int j = neighbors_view(edge);
        const double gx = gradient(edge, 0) * force_scale;
        const double gy = gradient(edge, 1) * force_scale;
        const double gz = gradient(edge, 2) * force_scale;
        Kokkos::atomic_add(&f(i, 0), gx);
        Kokkos::atomic_add(&f(i, 1), gy);
        Kokkos::atomic_add(&f(i, 2), gz);
        Kokkos::atomic_add(&f(j, 0), -gx);
        Kokkos::atomic_add(&f(j, 1), -gy);
        Kokkos::atomic_add(&f(j, 2), -gz);

        if (tally_atom_virial) {
          const double dx = edge_diff_view(edge, 0);
          const double dy = edge_diff_view(edge, 1);
          const double dz = edge_diff_view(edge, 2);
          const double values[6] = {
              -dx * gx, -dy * gy, -dz * gz, -dx * gy, -dx * gz, -dy * gz};
          for (int k = 0; k < 6; ++k) {
            Kokkos::atomic_add(&d_vatom(i, k), 0.5 * values[k]);
            Kokkos::atomic_add(&d_vatom(j, k), 0.5 * values[k]);
          }
        }
      });

  const CalibratedEnergy energy{
      (eflag_global || eflag_atom) ? atomic_energy.data_ptr<float>() : nullptr,
      d_atom_types_.data(), d_species_shift_.data(), energy_scale_};
  // Share one host result for energy and virial without narrowing the double
  // energy accumulator in single-precision LAMMPS builds.
  const bool fuse_energy = eflag_global && vflag_global && std::is_same_v<E_FLOAT, double>;
  const int energy_count = fuse_energy ? nlocal : 0;
  const int edge_count = edge_slots_;
  const auto reduce_ev = KOKKOS_LAMBDA(const int edge, EV_FLOAT &sum) {
    // Index owned atoms and edges independently, including isolated atoms.
    if (edge < energy_count) sum.evdwl += energy(edge);
    if (edge >= edge_count || (edge_end && edge >= *edge_end)) return;
    const double gx = gradient(edge, 0) * force_scale;
    const double gy = gradient(edge, 1) * force_scale;
    const double gz = gradient(edge, 2) * force_scale;
    const double dx = edge_diff_view(edge, 0);
    const double dy = edge_diff_view(edge, 1);
    const double dz = edge_diff_view(edge, 2);
    sum.v[0] -= dx * gx;
    sum.v[1] -= dy * gy;
    sum.v[2] -= dz * gz;
    sum.v[3] -= dx * gy;
    sum.v[4] -= dx * gz;
    sum.v[5] -= dy * gz;
  };
  if (vflag_global) {
    EV_FLOAT ev;
    Kokkos::parallel_reduce(
        fuse_energy ? "curator_desc:global_energy_virial" : "curator_desc:global_virial",
        Kokkos::RangePolicy<DeviceType>(exec, 0, std::max(edge_count, energy_count)),
        reduce_ev, ev);
    if (fuse_energy) eng_vdwl += ev.evdwl;
    for (int k = 0; k < 6; ++k) virial[k] += ev.v[k];
  } else if (benchmark_device_virial_) {
    Kokkos::parallel_reduce(
        "curator_desc:benchmark_device_virial",
        Kokkos::RangePolicy<DeviceType>(exec, 0, edge_slots_), reduce_ev,
        d_benchmark_virial_);
  }

  if (eflag_global && !fuse_energy) {
    double local_energy = 0.0;
    Kokkos::parallel_reduce(
        "curator_desc:global_energy", Kokkos::RangePolicy<DeviceType>(exec, 0, nlocal),
        KOKKOS_LAMBDA(const int i, double &sum) { sum += energy(i); }, local_energy);
    eng_vdwl += local_energy;
  }
  if (eflag_atom) {
    if (k_eatom_.extent(0) < static_cast<size_t>(maxeatom)) {
      memoryKK->destroy_kokkos(k_eatom_, eatom);
      memoryKK->create_kokkos(k_eatom_, eatom, maxeatom, "pair:eatom");
    }
    auto d_eatom = k_eatom_.template view<DeviceType>();
    Kokkos::deep_copy(exec, d_eatom, 0.0);
    Kokkos::parallel_for(
        "curator_desc:atomic_energy", Kokkos::RangePolicy<DeviceType>(exec, 0, nlocal),
        KOKKOS_LAMBDA(const int i) { d_eatom(i) = energy(i); });
    k_eatom_.template modify<DeviceType>();
    k_eatom_.template sync<LMPHostType>();
  }
  if (vflag_atom) {
    k_vatom_.template modify<DeviceType>();
    k_vatom_.template sync<LMPHostType>();
  }

  if (profile) {
    cudaEventRecord(profile_events_[4], exec.cuda_stream());
    const cudaError_t sync_status = cudaEventSynchronize(profile_events_[4]);
    if (sync_status != cudaSuccess)
      error->one(FLERR, fmt::format("Could not synchronize curator/kk profiling "
                                   "event: {}", cudaGetErrorString(sync_status)));
    float topology_ms = 0.0f;
    float geometry_ms = 0.0f;
    float model_ms = 0.0f;
    float output_ms = 0.0f;
    cudaEventElapsedTime(&topology_ms, profile_events_[0], profile_events_[1]);
    cudaEventElapsedTime(&geometry_ms, profile_events_[1], profile_events_[2]);
    cudaEventElapsedTime(&model_ms, profile_events_[2], profile_events_[3]);
    cudaEventElapsedTime(&output_ms, profile_events_[3], profile_events_[4]);
    ++profile_steps_;
    if (topology_rebuilt) {
      ++profile_rebuild_steps_;
      profile_topology_ms_ += topology_ms;
    }
    if (geometry_path_ == GeometryPath::ZeroSkin) {
      ++profile_fast_steps_;
      profile_fast_geometry_ms_ += geometry_ms;
    } else if (geometry_path_ == GeometryPath::Full) {
      ++profile_full_steps_;
      profile_full_geometry_ms_ += geometry_ms;
    } else {
      ++profile_compact_steps_;
      profile_compact_geometry_ms_ += geometry_ms;
    }
    profile_model_ms_ += model_ms;
    profile_output_ms_ += output_ms;
  }

  workspace_bytes_ = temporary_bytes;
  for (const auto &tensor : output) workspace_bytes_ += tensor_bytes(tensor);
  // Include temporary adjoints in the workspace estimate, independently
  // of the live outputs. The CUDA allocator can reserve additional memory.
  if (model_kind_ == ModelKind::NEP && output.size() >= 6) {
    workspace_bytes_ += tensor_bytes(output[4]) + tensor_bytes(output[5]);
  }
  atom_kk->modified(execution_space, F_MASK);
  report_memory_once();
}

template <class DeviceType>
void PairCuratorDescKokkos<DeviceType>::report_memory_once()
{
  persistent_bytes_ = neighbor_bytes_ + d_type_to_model_.size() * sizeof(int64_t) +
      k_eatom_.d_view.size() * sizeof(double) + k_vatom_.d_view.size() * sizeof(double);
  if (benchmark_device_virial_) persistent_bytes_ += sizeof(EV_FLOAT);
  if (!report_memory_ || memory_reported_) return;
  memory_reported_ = true;
  const size_t total = model_bytes_ + workspace_bytes_ + persistent_bytes_;
  std::printf(
      "CURATOR_DESC_MEMORY {\"rank\":%d,\"model_bytes\":%zu,"
      "\"persistent_bytes\":%zu,\"workspace_bytes\":%zu,"
      "\"neighbor_bytes\":%zu,\"total_bytes\":%zu,"
      "\"parameter_sha256\":\"%s\"}\n",
      comm->me, model_bytes_, persistent_bytes_, workspace_bytes_, neighbor_bytes_, total,
      parameter_sha256_hex_.c_str());
  std::fflush(stdout);
}

template <class DeviceType>
double PairCuratorDescKokkos<DeviceType>::memory_usage()
{
  const size_t persistent = neighbor_bytes_ + d_type_to_model_.size() * sizeof(int64_t) +
      k_eatom_.d_view.size() * sizeof(double) + k_vatom_.d_view.size() * sizeof(double);
  return static_cast<double>(model_bytes_ + workspace_bytes_ + persistent +
                             (benchmark_device_virial_ ? sizeof(EV_FLOAT) : 0));
}

template class PairCuratorDescKokkos<LMPDeviceType>;
