#ifdef COMPUTE_CLASS
ComputeStyle(curator/pressure/kk,ComputeCuratorPressureKokkos);
#else

#ifndef LMP_COMPUTE_CURATOR_PRESSURE_KOKKOS_H
#define LMP_COMPUTE_CURATOR_PRESSURE_KOKKOS_H

#include "compute_pressure.h"

namespace LAMMPS_NS {

// Use the standard temperature, pressure flags, units and fix_modify API.
// The native executor supplies the cached, all-reduced pair contribution.
class ComputeCuratorPressureKokkos : public ComputePressure {
 public:
  ComputeCuratorPressureKokkos(class LAMMPS *, int, char **);
  void init() override;
  double compute_scalar() override;
  void compute_vector() override;
};

}  // namespace LAMMPS_NS
#endif
#endif
