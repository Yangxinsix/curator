#include "compute_uncertainty_atom.h"

#include "atom.h"
#include "error.h"
#include "force.h"
#include "memory.h"
#include "pair_curator.h"
#include "pair_curator_torch.h"
#ifdef CURATOR_HAS_MLIAP
#include "pair_mliap.h"
#endif
#include "update.h"

#include <cstdlib>
#include <iostream>

using namespace LAMMPS_NS;

ComputeUncertaintyAtom::ComputeUncertaintyAtom(LAMMPS *lmp, int narg, char **arg)
  : Compute(lmp, narg, arg)
{
  if (narg != 4)
    error->all(FLERR, "Illegal compute uncertainty/atom command");

  uncertainty_name = std::string(arg[3]);
  peratom_flag = 1;
  size_peratom_cols = 0;

  debug_mode = 0;
  nmax = 0;
  pair_ptr = nullptr;
  uncertainty_array = nullptr;

  if (const char *env_p = std::getenv("CURATOR_DEBUG")) {
    debug_mode = 1;
  }
}

ComputeUncertaintyAtom::~ComputeUncertaintyAtom()
{
  memory->destroy(uncertainty_array);
}

void ComputeUncertaintyAtom::init()
{
  pair_ptr = force->pair;
  if (pair_ptr == nullptr)
    error->all(FLERR, "Compute uncertainty/atom requires a pair style to be defined");

  bool supported = dynamic_cast<PairCurator *>(pair_ptr) != nullptr ||
      dynamic_cast<PairCuratorTorch *>(pair_ptr) != nullptr;
#ifdef CURATOR_HAS_MLIAP
  supported = supported || dynamic_cast<PairMLIAP *>(pair_ptr) != nullptr;
#endif
  if (!supported) {
    error->all(
      FLERR,
      "Compute uncertainty/atom currently requires pair_style mliap or curator with the CURATOR bridge"
    );
  }
}

void ComputeUncertaintyAtom::compute_peratom()
{
  invoked_peratom = update->ntimestep;

  if (atom->nmax > nmax) {
    memory->destroy(uncertainty_array);
    nmax = atom->nmax;
    memory->create(uncertainty_array, nmax, "compute/uncertainty/atom:uncertainty_array");
    vector_atom = uncertainty_array;
  }

  int *mask = atom->mask;
  int nlocal = atom->nlocal;
  int columns = 0;
  double *values = static_cast<double *>(pair_ptr->extract_peratom(uncertainty_name.c_str(), columns));

  if (values != nullptr && columns != 0) {
    error->all(
      FLERR,
      "Compute uncertainty/atom expects a per-atom vector, not a per-atom array"
    );
  }

  if (!values && nlocal > 0)
    error->all(FLERR, "Missing Curator per-atom uncertainty '{}'", uncertainty_name);

  for (int i = 0; i < nlocal; i++) {
    uncertainty_array[i] = (mask[i] & groupbit) ? values[i] : 0.0;
  }

  if (debug_mode) {
    std::cout << "Key: " << uncertainty_name << ", Nlocal: " << nlocal << std::endl;
  }
}

double ComputeUncertaintyAtom::memory_usage()
{
  return static_cast<double>(nmax) * sizeof(double);
}
