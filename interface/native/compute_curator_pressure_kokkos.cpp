// Pressure for native CDESC models. Defer the GPU synchronization until a
// pressure consumer needs the result, keeping normal host tallies available
// whenever a standard LAMMPS pressure compute is also scheduled.
#include "compute_curator_pressure_kokkos.h"

#include "atom.h"
#include "comm.h"
#include "domain.h"
#include "error.h"
#include "fix.h"
#include "force.h"
#include "modify.h"
#include "pair_curator.h"
#include "pair_curator_desc_kokkos.h"
#include "update.h"

#include <chrono>
#include <cstring>

using namespace LAMMPS_NS;

namespace {
using Native = PairCuratorDescKokkos<LMPDeviceType>;
using Clock = std::chrono::steady_clock;

Native &executor(Force *force, Error *error)
{
  // Re-resolve between runs. A new pair_style may have freed the old executor.
  auto *pair = dynamic_cast<PairCurator *>(force->pair);
  auto *native = pair ? dynamic_cast<Native *>(pair->executor()) : nullptr;
  if (!native) error->all(FLERR, "compute curator/pressure/kk requires a native CUDA Curator pair");
  return *native;
}
}  // namespace

ComputeCuratorPressureKokkos::ComputeCuratorPressureKokkos(LAMMPS *lmp, int narg, char **arg) :
    ComputePressure(lmp, narg, arg)
{
  if (narg != 4 && !(narg == 5 && !std::strcmp(arg[3], "NULL") && !std::strcmp(arg[4], "pair")))
    error->all(FLERR, "compute curator/pressure/kk expects a temperature ID or NULL pair");
  kokkosable = 1;
  execution_space = ExecutionSpaceFromDevice<LMPDeviceType>::space;
}

void ComputeCuratorPressureKokkos::init()
{
  ComputePressure::init();
  executor(force, error);
  if (dimension != 3) error->all(FLERR, "compute curator/pressure/kk requires a 3d simulation");
  if (keflag && (!temperature->tempflag || temperature->size_vector < 6))
    error->all(FLERR, "compute curator/pressure/kk requires a temperature with a kinetic tensor");
  if (atom->molecular != Atom::ATOMIC || force->bond || force->angle || force->dihedral ||
      force->improper || force->kspace || force->pair->tail_flag)
    error->all(FLERR, "compute curator/pressure/kk only supports atomic systems without "
                      "bonded, kspace or tail virial contributions");
  for (const auto *fix : modify->get_fix_list())
    if (fix->thermo_virial && fix->virial_global_flag)
      error->all(FLERR, "compute curator/pressure/kk does not include additional fix virials");
}

double ComputeCuratorPressureKokkos::compute_scalar()
{
  invoked_scalar = update->ntimestep;
  const auto &v = executor(force, error).pressure_virial();
  double trace = v[0] + v[1] + v[2];
  if (keflag) {
    if (temperature->invoked_scalar != invoked_scalar) temperature->compute_scalar();
    trace += temperature->dof * boltz * temperature->scalar;
  }
  inv_volume = 1.0 / (domain->xprd * domain->yprd * domain->zprd);
  scalar = trace / 3.0 * inv_volume * nktv2p;
  return scalar;
}

void ComputeCuratorPressureKokkos::compute_vector()
{
  invoked_vector = update->ntimestep;
  const auto &v = executor(force, error).pressure_virial();
  if (keflag && temperature->invoked_vector != invoked_vector) temperature->compute_vector();
  inv_volume = 1.0 / (domain->xprd * domain->yprd * domain->zprd);
  for (int k = 0; k < 6; ++k)
    vector[k] = (v[k] + (keflag ? temperature->vector[k] : 0.0)) * inv_volume * nktv2p;
}

template <class DeviceType>
bool PairCuratorDescKokkos<DeviceType>::device_pressure_only() const
{
  // Match Integrate::ev_set. A matching entry remains in the compute's list
  // until the next timestep. All computes are scheduled during setup.
  if (update->setupflag || eflag_global || !pressure_.enabled) return false;
  bool requested = false;
  for (int i = 0; i < modify->ncompute; ++i) {
    auto *item = modify->compute[i];
    if (!item->pressflag || !item->matchstep(update->ntimestep)) continue;
    if (!dynamic_cast<ComputeCuratorPressureKokkos *>(item)) return false;
    requested = true;
  }
  return requested;
}

template <class DeviceType>
const std::array<double, 6> &PairCuratorDescKokkos<DeviceType>::pressure_virial()
{
  // FixNH's first half-step reuses the preceding force evaluation after
  // updating the kinetic energy. A new evaluation, even at the same step,
  // always invalidates the cache in compute().
  auto &p = pressure_;
  if (update->vflag_global != update->ntimestep || p.step < 0 ||
      (p.step != update->ntimestep && p.step != update->ntimestep - 1))
    error->all(FLERR, "Virial was not tallied on the required curator/pressure/kk timestep");
  if (p.cached) return p.global;

  if (p.pending) {
    const auto start = p.timing ? Clock::now() : Clock::time_point{};
    EV_FLOAT result;
    const DeviceType exec;
    Kokkos::deep_copy(exec, result, d_virial_);
    exec.fence("curator_pressure:local_virial_ready");
    for (int k = 0; k < 6; ++k) force->pair->virial[k] = virial[k] = result.v[k];
    p.pending = false;
    if (p.timing) {
      ++p.copies;
      p.copy_ms += std::chrono::duration<double, std::milli>(Clock::now() - start).count();
    }
  }

  // The native MPI path requires host staging, including empty ranks. Never
  // send a device pointer to MPI when the Kokkos gpu/aware setting is off.
  if (comm->nprocs == 1) {
    for (int k = 0; k < 6; ++k) p.global[k] = virial[k];
  } else {
    const auto start = p.timing ? Clock::now() : Clock::time_point{};
    if (MPI_Allreduce(virial, p.global.data(), 6, MPI_DOUBLE, MPI_SUM, world) != MPI_SUCCESS)
      error->one(FLERR, "Could not reduce the curator/pressure/kk virial");
    if (p.timing)
      p.reduce_ms += std::chrono::duration<double, std::milli>(Clock::now() - start).count();
  }
  p.cached = true;
  if (p.timing) ++p.refreshes;
  return p.global;
}

template bool Native::device_pressure_only() const;
template const std::array<double, 6> &Native::pressure_virial();
