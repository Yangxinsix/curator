#ifdef PAIR_CLASS
PairStyle(curator/kk,PairCuratorKokkos);
PairStyle(curator/kk/device,PairCuratorKokkos);
#else
#ifndef LMP_PAIR_CURATOR_KOKKOS_H
#define LMP_PAIR_CURATOR_KOKKOS_H
#include "pair_curator.h"
namespace LAMMPS_NS {
class PairCuratorKokkos : public PairCurator {
 public:
  explicit PairCuratorKokkos(class LAMMPS *lmp) : PairCurator(lmp, true) {}
};
}
#endif
#endif
