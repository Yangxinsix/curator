#include "pair_curator_pjrt.h"

#include "atom.h"
#include "comm.h"
#include "CURATOR/distributed/curator_halo.h"
#include "curator_model_manifest.h"
#include "curator_pjrt.h"
#include "curator_pjrt_graph.h"
#include "error.h"
#include "force.h"
#include "memory.h"
#include "neigh_list.h"
#include "neighbor.h"
#include "pair_hybrid.h"
#include "update.h"
#include "utils.h"

#ifdef CURATOR_PJRT_HALO
#include "CURATOR/distributed/curator_devices.h"
#include "curator_pjrt_mpi.h"
#else
namespace curator { class PjrtHalo {}; }
#endif

#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

using namespace LAMMPS_NS;

PairCuratorPjrt::PairCuratorPjrt(LAMMPS *lmp) : Pair(lmp)
{
  restartinfo = 0;
  single_enable = 0;
  manybody_flag = 1;
  one_coeff = 1;
  // Folding ghost forces onto their owners loses the image part of r.f.
  // Always sum the actual directed edge virials, including self images.
  no_virial_fdotr_compute = 1;
  centroidstressflag = CENTROID_NOTAVAIL;
}

PairCuratorPjrt::~PairCuratorPjrt()
{
  if (allocated) {
    memory->destroy(setflag);
    memory->destroy(cutsq);
  }
}

void PairCuratorPjrt::settings(int narg, char **)
{
  if (narg) error->all(FLERR, "pair_style curator/pjrt takes no arguments");
}

void PairCuratorPjrt::validate_context() const
{
  if (comm->nprocs > 1) {
#ifdef CURATOR_PJRT_HALO
    if (comm->style != Comm::BRICK)
      error->all(FLERR, "Curator PJRT MPI requires comm_style brick");
#else
    error->all(FLERR, "Curator PJRT requires one MPI rank unless built with CURATOR_PJRT_HALO");
#endif
  }
  if (lmp->kokkos) error->all(FLERR, "pair_style curator/pjrt does not support Kokkos");
  if (std::strcmp(update->unit_style, "metal")) error->all(FLERR, "Curator PJRT requires units metal");
  if (!force->newton_pair) error->all(FLERR, "Curator PJRT requires newton pair on");
  if (!atom->tag_enable) error->all(FLERR, "Curator PJRT requires atom IDs");
  if (atom->molecular != Atom::ATOMIC || std::strcmp(atom->atom_style, "atomic"))
    error->all(FLERR, "Curator PJRT requires atom_style atomic without bonded interactions");
  if (neighbor->includegroup || neighbor->nex_type || neighbor->nex_group || neighbor->nex_mol)
    error->all(FLERR, "Curator PJRT requires a full neighbor list without exclusions");
}

void PairCuratorPjrt::coeff(int narg, char **arg)
{
  const int ntypes = atom->ntypes;
  if (narg != ntypes + 3 || std::strcmp(arg[0], "*") || std::strcmp(arg[1], "*"))
    error->all(FLERR, "Expected pair_coeff * * model.json followed by one element per atom type");
  if (runner_) error->all(FLERR, "Curator PJRT model coefficients may only be set once");
  validate_context();

  const std::string path = arg[2];
  if (path.size() < 5 || path.compare(path.size() - 5, 5, ".json"))
    error->all(FLERR, "pair_style curator/pjrt requires a model.json package");

  curator::Deployment model;
  const bool distributed = comm->nprocs > 1;
  try {
    model = curator::read_manifest(path, false, false, true);
    if (model.species != std::vector<std::string>(arg + 3, arg + narg))
      throw std::runtime_error("LAMMPS type order must match manifest species exactly");
    if (atom->nlocal > model.max_atoms)
      throw std::runtime_error("Curator PJRT atom count exceeds max_atoms");
    const double cutsq_model = model.cutoff * model.cutoff;
    if (!std::isfinite(cutsq_model) || cutsq_model == 0.0)
      throw std::runtime_error("Curator PJRT cutoff cannot be squared in double precision");

    int device = -1;
#ifdef CURATOR_PJRT_HALO
    if (distributed) {
      if (!model.mpi || model.halo_payload.empty())
        throw std::runtime_error("Curator PJRT MPI requires a package with a halo executable");
      // Every rank must execute the same FFI sequence, including empty ranks.
      std::string root = model.manifest_sha256;
      if (MPI_Bcast(root.data(), root.size(), MPI_CHAR, 0, world) != MPI_SUCCESS ||
          root != model.manifest_sha256)
        throw std::runtime_error("MPI ranks selected different Curator PJRT deployments");
      device = curator::mpi_device(world, comm->me);
      // CommBrick reserves these buffers at initialization. Actual widths
      // can vary by layer and are checked before every exchange.
      comm_forward = comm_reverse = model.max_halo_width;
      if (model.max_halo_width)
        halo_ = std::make_unique<curator::PjrtHalo>(this, comm, atom, model.max_atoms, model.max_halo_width);
    }
#endif

    // Type 0 is unused by LAMMPS. The model consumes atomic numbers in
    // LAMMPS local atom order, regardless of its training species order.
    std::vector<std::int32_t> numbers(ntypes + 1);
    for (int i = 1; i <= ntypes; ++i) numbers[i] = curator::atomic_number(model.species[i-1]);
    const bool fp64 = model.dtype == "float64";
    auto runner = std::make_unique<curator::PjrtRunner>(
        distributed ? model.halo_payload : model.payload, model.max_atoms, model.max_edges, fp64, device);
    auto graph = std::make_unique<curator::PjrtGraph>(
        model.max_atoms, model.max_edges, fp64, model.cutoff, std::move(numbers), distributed);
    runner_ = std::move(runner);
    graph_ = std::move(graph);
  } catch (const std::exception &e) {
    if (distributed) error->one(FLERR, "Could not load Curator PJRT deployment: {}", e.what());
    error->all(FLERR, "Could not load Curator PJRT deployment: {}", e.what());
  }

  cutoff_ = model.cutoff;
  production_md_ = model.production_md;
  atomic_energy_ = model.outputs.count("atomic_energy");
  global_virial_ = model.outputs.count("virial");
  atomic_virial_ = model.outputs.count("atomic_virial");
  memory->create(setflag, ntypes + 1, ntypes + 1, "curator/pjrt:setflag");
  memory->create(cutsq, ntypes + 1, ntypes + 1, "curator/pjrt:cutsq");
  allocated = 1;
  for (int i = 1; i <= ntypes; ++i)
    for (int j = i; j <= ntypes; ++j) setflag[i][j] = 1;

  utils::logmesg(lmp, "Curator selected backend: pjrt ({} cutoff {} max_atoms {} max_edges {} transfers {})\n",
                 model.dtype, cutoff_, model.max_atoms, model.max_edges, runner_->transfer_mode());
}

void PairCuratorPjrt::init_style()
{
  validate_context();
  if (!runner_) error->all(FLERR, "Curator PJRT model has not been loaded");
  // An explicit hybrid pair_coeff I J none can look like implicit mixing
  // when LAMMPS builds the skip list. Check the assignments themselves.
  if (auto *hybrid = dynamic_cast<PairHybrid *>(force->pair)) {
    char *style = force->pair_match_ptr(this);
    for (int i = 1; i <= atom->ntypes; ++i)
      for (int j = i; j <= atom->ntypes; ++j)
        if (!style || !hybrid->check_ijtype(i, j, style))
          error->all(FLERR, "Curator PJRT requires all type pairs without hybrid exclusions");
  }
  neighbor->add_request(this, NeighConst::REQ_FULL);
  previous_local_ = previous_ghost_ = -1;
}

void PairCuratorPjrt::compute(int eflag, int vflag)
{
  if (!list || list->inum != atom->nlocal || list->listskip || list->molskip)
    error->all(FLERR, "Curator PJRT requires a full neighbor list without exclusions");
  if (!production_md_ && update->nsteps > 0)
    error->all(FLERR, "Diagnostic Curator package only supports run 0");
  if (vflag & VIRIAL_CENTROID)
    error->all(FLERR, "Curator PJRT does not support centroid/stress/atom");
  ev_init(eflag, vflag);
  if (eflag_atom && !atomic_energy_)
    error->all(FLERR, "Curator package does not declare atomic energies");
  if (vflag_global && !global_virial_)
    error->all(FLERR, "Curator package does not declare a global virial");
  if (vflag_atom && !atomic_virial_)
    error->all(FLERR, "Curator package does not declare per-atom virials");

  const bool rebuild = update->setupflag || neighbor->ago == 0 ||
      previous_local_ != atom->nlocal || previous_ghost_ != atom->nghost;
  previous_local_ = atom->nlocal;
  previous_ghost_ = atom->nghost;
  if (!atom->nlocal && !halo_) return;
  try {
    // A nonempty system with no edges can still have finite onsite energies.
    graph_->pack(atom, list, rebuild);
    auto evaluate = [this] { runner_->run(graph_->graph(), graph_->dr(), graph_->result()); };
#ifdef CURATOR_PJRT_HALO
    if (halo_) halo_->run(evaluate);
    else
#endif
      evaluate();
    graph_->scatter(atom, eflag_global ? &eng_vdwl : nullptr, eflag_atom ? eatom : nullptr,
                    vflag_global ? virial : nullptr, vflag_atom ? vatom : nullptr);
  } catch (const std::exception &e) {
    // Peers may be inside a halo swap. A rank-local failure cannot wait at
    // the barrier used by error->all().
    if (comm->nprocs > 1) error->one(FLERR, "Curator PJRT evaluation failed: {}", e.what());
    error->all(FLERR, "Curator PJRT evaluation failed: {}", e.what());
  }
}

int PairCuratorPjrt::pack_forward_comm(int n, int *indices, double *buf, int, int *)
{
  return curator::halo::pack_forward(this, n, indices, buf);
}

void PairCuratorPjrt::unpack_forward_comm(int n, int first, double *buf)
{
  curator::halo::unpack_forward(this, n, first, buf);
}

int PairCuratorPjrt::pack_reverse_comm(int n, int first, double *buf)
{
  return curator::halo::pack_reverse(this, n, first, buf);
}

void PairCuratorPjrt::unpack_reverse_comm(int n, int *indices, double *buf)
{
  curator::halo::unpack_reverse(this, n, indices, buf);
}

double PairCuratorPjrt::memory_usage()
{
  // Count the LAMMPS host arrays and reusable graph, excluding plugin memory.
  double bytes = Pair::memory_usage();
  if (allocated) {
    const double width = atom->ntypes + 1;
    bytes += width * width * (sizeof(int) + sizeof(double));
  }
  if (graph_) bytes += graph_->memory_usage();
#ifdef CURATOR_PJRT_HALO
  if (halo_) bytes += halo_->memory_usage();
#endif
  return bytes;
}
