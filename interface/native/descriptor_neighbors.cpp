// LAMMPS owns the full neighbor list. Keep a directed CSR on the same
// device and stream, preserving ghost indices for Newton reverse communication.
#include "pair_curator_desc_kokkos.h"

#include "atom_kokkos.h"
#include "error.h"
#include "neigh_list_kokkos.h"
#include "neighbor.h"

#include <algorithm>
#include <cmath>
#include <limits>

using namespace LAMMPS_NS;

namespace {

// Native CUDA kernels address each edge component as 3 * edge + component
// with signed int indexing. An exact-mode candidate CSR only needs int32
// offsets until the geometry is compacted and submitted to the kernels.
constexpr int64_t max_descriptor_edges = std::numeric_limits<int>::max() / 3;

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

}  // namespace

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

template auto PairCuratorDescKokkos<LMPDeviceType>::choose_geometry_path() const -> GeometryPath;
template void PairCuratorDescKokkos<LMPDeviceType>::rebuild_topology();
template void PairCuratorDescKokkos<LMPDeviceType>::update_geometry_and_types();
