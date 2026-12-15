#ifdef PAIR_CLASS
PairStyle(curator/pjrt,PairCuratorPjrt);
#else

#ifndef LMP_PAIR_CURATOR_PJRT_H
#define LMP_PAIR_CURATOR_PJRT_H

#include "pair.h"

#include <memory>

namespace curator {
class PjrtGraph;
class PjrtHalo;
class PjrtRunner;
}

namespace LAMMPS_NS {

// LAMMPS owns the host neighbor list. Only the fixed-size graph and model
// results cross the PJRT boundary, with one compiled program per pair style.
class PairCuratorPjrt final : public Pair {
 public:
  explicit PairCuratorPjrt(class LAMMPS *);
  ~PairCuratorPjrt() override;
  void settings(int, char **) override;
  void coeff(int, char **) override;
  void init_style() override;
  double init_one(int, int) override { return cutoff_; }
  void compute(int, int) override;
  double memory_usage() override;
  int pack_forward_comm(int, int *, double *, int, int *) override;
  void unpack_forward_comm(int, int, double *) override;
  int pack_reverse_comm(int, int, double *) override;
  void unpack_reverse_comm(int, int *, double *) override;

 private:
  void validate_context() const;

  std::unique_ptr<curator::PjrtRunner> runner_;
  std::unique_ptr<curator::PjrtGraph> graph_;
  std::unique_ptr<curator::PjrtHalo> halo_;
  double cutoff_ = 0.0;
  int previous_local_ = -1, previous_ghost_ = -1;
  bool production_md_ = false;
  bool atomic_energy_ = false, global_virial_ = false, atomic_virial_ = false;
};

}  // namespace LAMMPS_NS

#endif
#endif
