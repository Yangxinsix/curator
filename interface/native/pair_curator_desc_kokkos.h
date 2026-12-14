#ifndef LMP_PAIR_CURATOR_DESC_KOKKOS_H
#define LMP_PAIR_CURATOR_DESC_KOKKOS_H

#include "curator_cdesc.h"
#include "kokkos_type.h"
#include "pair.h"

#include <memory>
#include <cuda_runtime_api.h>

#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace curator::cdesc { class DescriptorModel; }

namespace LAMMPS_NS {

template <class DeviceType> class PairCuratorDescKokkos : public Pair {
 public:
  PairCuratorDescKokkos(class LAMMPS *);
  ~PairCuratorDescKokkos() override;

  void compute(int, int) override;
  void settings(int, char **) override;
  void coeff(int, char **) override;
  void init_style() override;
  double init_one(int, int) override;
  double memory_usage() override;

  const std::array<double, 6> &pressure_virial();
  void validate_payload(const std::vector<std::string> &, const std::string &) const;
  // Public because nvcc requires enclosing methods of extended device
  // lambdas to be publicly accessible.
  void rebuild_topology();
  void update_geometry_and_types();

 private:
  using ModelKind = curator::cdesc::ModelKind;
  enum class NeighborMode { Exact, Full, Auto };
  enum class GeometryPath { Exact, Full, ZeroSkin };

  bool device_pressure_only() const;
  void validate_mpi_devices() const;
  void allocate();
  void load_model(const std::string &);
  void report_memory_once();
  GeometryPath choose_geometry_path() const;
  NeighborMode neighbor_mode_ = NeighborMode::Exact;
  GeometryPath geometry_path_ = GeometryPath::Exact;
  ModelKind model_kind_ = ModelKind::NEP;
  bool model_loaded_ = false;
  bool memory_reported_ = false;
  bool report_memory_ = false;
  bool report_neighbor_stats_ = false;
  bool profile_stages_ = false;
  struct PressureState {
    std::array<double, 6> global{};
    bigint step = -1;
    bool enabled = false, pending = false, cached = false;
    bool timing = false;
    long long copies = 0, refreshes = 0;
    double copy_ms = 0, reduce_ms = 0;
  } pressure_;
  // The benchmark switch never replaces a requested virial tally.
  bool benchmark_device_virial_ = false;
  std::unique_ptr<curator::cdesc::DescriptorModel> params_;
  int gpu_ = -1;
  int *type_to_model_ = nullptr;
  double cutoff_ = 0.0;
  double angular_cutoff_ = 0.0;
  float energy_scale_ = 1.0f;
  std::string parameter_sha256_hex_;
  std::vector<std::string> species_;
  std::vector<float> species_shift_;

  Kokkos::View<int32_t *, DeviceType> d_row_offsets_;
  Kokkos::View<int32_t *, DeviceType> d_row_centers_;
  Kokkos::View<int32_t *, DeviceType> d_exact_counts_;
  Kokkos::View<int32_t *, DeviceType> d_full_row_ptr_;
  Kokkos::View<int32_t *, DeviceType> d_full_neighbors_;
  Kokkos::View<uint8_t *, DeviceType> d_full_active_;
  Kokkos::View<int32_t *, DeviceType> d_centers_;
  Kokkos::View<int32_t *, DeviceType> d_neighbors_;
  Kokkos::View<int64_t *, DeviceType> d_row_ptr64_;
  Kokkos::View<int64_t *, DeviceType> d_centers64_;
  Kokkos::View<int64_t *, DeviceType> d_neighbors64_;
  Kokkos::View<float **, Kokkos::LayoutRight, DeviceType> d_edge_diff_;
  Kokkos::View<int64_t *, DeviceType> d_atom_types_;
  Kokkos::View<int64_t *, DeviceType> d_type_to_model_;
  Kokkos::View<float *, DeviceType> d_species_shift_;
  Kokkos::View<EV_FLOAT, DeviceType> d_virial_;
  DAT::tdual_efloat_1d k_eatom_;
  DAT::tdual_virial_array k_vatom_;

  int64_t edge_capacity_ = 0;
  int64_t atom_capacity_ = 0;
  int64_t row_capacity_ = 0;
  int num_full_edges_ = 0;
  // In exact mode the CSR sentinel on the device is the active length.
  int edge_slots_ = 0;
  Kokkos::View<int32_t *, DeviceType> d_exact_sizes_;
  uint64_t global_rebuilds_ = 0;
  uint64_t exact_compactions_ = 0;
  uint64_t full_skin_steps_ = 0;
  uint64_t skin_zero_fast_path_steps_ = 0;
  int cached_nlocal_ = -1;
  int cached_nall_ = -1;
  bigint topology_ncalls_ = -1;
  bigint topology_lastcall_ = -1;
  bigint topology_nextsort_ = -1;
  const NeighList *topology_list_ = nullptr;

  std::array<cudaEvent_t, 5> profile_events_{{nullptr, nullptr, nullptr, nullptr,
                                              nullptr}};
  uint64_t profile_steps_ = 0;
  uint64_t profile_rebuild_steps_ = 0;
  uint64_t profile_fast_steps_ = 0;
  uint64_t profile_full_steps_ = 0;
  uint64_t profile_compact_steps_ = 0;
  double profile_topology_ms_ = 0.0;
  double profile_fast_geometry_ms_ = 0.0;
  double profile_full_geometry_ms_ = 0.0;
  double profile_compact_geometry_ms_ = 0.0;
  double profile_model_ms_ = 0.0;
  double profile_output_ms_ = 0.0;

  size_t model_bytes_ = 0;
  size_t workspace_bytes_ = 0;
  size_t neighbor_bytes_ = 0;
  size_t persistent_bytes_ = 0;
};

}    // namespace LAMMPS_NS

#endif
