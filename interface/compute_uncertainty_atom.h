#ifdef COMPUTE_CLASS
ComputeStyle(uncertainty/atom,ComputeUncertaintyAtom);
#else

#ifndef LMP_COMPUTE_UNCERTAINTY_ATOM_H
#define LMP_COMPUTE_UNCERTAINTY_ATOM_H

#include "compute.h"

#include <string>

namespace LAMMPS_NS {

class Pair;

class ComputeUncertaintyAtom : public Compute {
public:
  ComputeUncertaintyAtom(class LAMMPS *, int, char **);
  ~ComputeUncertaintyAtom();
  void init();
  void compute_peratom();
  double memory_usage();

private:
  std::string uncertainty_name;
  int debug_mode;
  int nmax;
  class Pair *pair_ptr;
  double *uncertainty_array;
};

}

#endif
#endif
