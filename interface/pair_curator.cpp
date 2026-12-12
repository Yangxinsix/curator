#include "pair_curator.h"
#include "pair_curator_torch.h"
#include "curator_model_manifest.h"
#include "atom.h"
#include "comm.h"
#include "error.h"
#include "exceptions.h"
#include "force.h"
#include "memory.h"
#include "neighbor.h"
#include "neigh_list.h"
#include "neigh_request.h"
#include "pair_hybrid.h"
#include "update.h"
#include "utils.h"
#ifdef CURATOR_HAS_MLIAP
#include "pair_mliap.h"
#ifdef CURATOR_HAS_KOKKOS
#include "pair_mliap_kokkos.h"
#endif
#endif
#ifdef CURATOR_NATIVE_CUDA
#include "pair_curator_desc_kokkos.h"
#endif
#include <array>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <stdexcept>
using namespace LAMMPS_NS;
namespace {
// Keep the executor's full/ghost/Kokkos request but expose its enclosing
// PairCurator to hybrid's requestor lookup.
struct CuratorRequest final : NeighRequest {
  CuratorRequest(NeighRequest *original, Pair *owner, int instance) : NeighRequest(original)
  {
    requestor = owner;
    requestor_instance = instance;
  }
};

std::vector<char *> arguments(std::vector<std::string> &values) {
  std::vector<char *> result;
  for (auto &value : values) result.push_back(value.data());
  return result;
}
}
PairCurator::PairCurator(LAMMPS *lmp, bool kokkos) : Pair(lmp), use_kokkos_(kokkos) {
  // PairHybrid::flags() runs before pair_coeff creates the executor.
  no_virial_fdotr_compute = 1;
  centroidstressflag = CENTROID_NOTAVAIL;
  restartinfo = 0; single_enable = 0; manybody_flag = 1; one_coeff = 1;
}
PairCurator::~PairCurator() {
  // Output arrays are borrowed; the Pair base must not release them twice.
  eatom = nullptr; vatom = nullptr; cvatom = nullptr; cutghost = nullptr;
  delete executor_;
  if (allocated) { memory->destroy(setflag); memory->destroy(cutsq); }
}
void PairCurator::settings(int narg, char **arg) {
  settings_.clear();
  for (int i = 0; i < narg; ++i) settings_.emplace_back(arg[i]);
}
void PairCurator::coeff(int narg, char **arg)
{
  if (narg != atom->ntypes + 3 || std::strcmp(arg[0], "*") || std::strcmp(arg[1], "*"))
    error->all(FLERR, "Expected pair_coeff * * MODEL followed by one element per atom type");
  if (executor_) error->all(FLERR, "Curator model coefficients may only be set once");
  if (std::strcmp(update->unit_style, "metal"))
    error->all(FLERR, "Curator requires units metal");

  const std::string path = arg[2];
  const std::vector<std::string> elements(arg+3, arg+narg);
  legacy_ = path.size() < 5 || path.substr(path.size()-5) != ".json";
  if (legacy_ && force->newton_pair)
    error->all(FLERR, "Raw Curator TorchScript requires newton pair off and numeric atomic numbers");
  if (!legacy_ && !force->newton_pair)
    error->all(FLERR, "Curator model packages require newton pair on");

  try {
    if (legacy_) {
      model_.backend = "torchscript";
      model_.payload = path;
      model_.species = elements;
    } else {
#ifdef CURATOR_NATIVE_CUDA
      constexpr bool native_cuda = true;
#else
      constexpr bool native_cuda = false;
#endif
      model_ = curator::read_manifest(path, use_kokkos_, native_cuda);
      if (model_.species != elements)
        throw std::runtime_error("LAMMPS type order must match manifest species exactly");
      if (!settings_.empty())
        throw std::runtime_error("Curator model packages declare uncertainty in model.json");
    }
    if (comm->nprocs > 1) {
      if (!model_.mpi || model_.backend == "torchscript")
        throw std::runtime_error("This Curator deployment supports one MPI rank");
      // Different files on different ranks must not dispatch into different
      // executor collectives. The loader has already verified the 64 hex digits.
      std::array<char, 65> key{};
      key[0] = model_.backend == "native_cuda";
      std::memcpy(key.data() + 1, model_.payload_sha256.data(), 64);
      auto root_key = key;
      MPI_Bcast(root_key.data(), root_key.size(), MPI_CHAR, 0, world);
      if (key != root_key)
        throw std::runtime_error("MPI ranks selected different Curator executors or payloads");
    }
    create_executor();
  } catch (const LAMMPSException &) {
    throw;
  } catch (const std::exception &e) {
    if (comm->nprocs > 1)
      error->one(FLERR, "Could not load Curator deployment: {}", e.what());
    error->all(FLERR, "Could not load Curator deployment: {}", e.what());
  }
  if (comm->me == 0)
    utils::logmesg(lmp, "Curator selected backend: {}{}\n", model_.backend,
                   model_.fallback ? " (packaged reference fallback)" : "");

  memory->create(setflag, atom->ntypes + 1, atom->ntypes + 1, "curator:setflag");
  memory->create(cutsq, atom->ntypes + 1, atom->ntypes + 1, "curator:cutsq");
  allocated = 1;
  for (int i = 1; i <= atom->ntypes; ++i)
    for (int j = i; j <= atom->ntypes; ++j) setflag[i][j] = executor_->setflag[i][j];
  copy_contract();
}

void PairCurator::create_executor()
{
  std::vector<std::string> coefficients = {"*", "*"};
  if (model_.backend == "torchscript") {
    executor_ = new PairCuratorTorch(lmp);
    for (const auto &keys : {model_.scalar_uncertainty, model_.per_atom_uncertainty})
      for (const auto &key : keys) {
        if (settings_.empty()) settings_.push_back("uncertainty");
        settings_.push_back(key);
      }
    coefficients.push_back(model_.payload);
    for (const auto &s : model_.species)
      coefficients.push_back(legacy_ ? s : std::to_string(curator::atomic_number(s)));
  } else if (model_.backend == "mliap") {
#ifdef CURATOR_HAS_MLIAP
#ifdef CURATOR_HAS_KOKKOS
    if (use_kokkos_) executor_ = new PairMLIAPKokkos<LMPDeviceType>(lmp);
    else
#endif
      executor_ = new PairMLIAP(lmp);
    settings_ = {"unified", model_.payload, "0"};
    coefficients.insert(coefficients.end(), model_.species.begin(), model_.species.end());
#else
    throw std::runtime_error("Curator ML-IAP requires a build with ML-IAP Python support");
#endif
  } else if (model_.backend == "native_cuda") {
#ifdef CURATOR_NATIVE_CUDA
    executor_ = new PairCuratorDescKokkos<LMPDeviceType>(lmp);
    const char *serial = std::getenv("CURATOR_DESC_SYNC_SWAPS");
    ordered_self_reverse_ = !std::strcmp(atom->atom_style, "atomic/kk") &&
        !(serial && !std::strcmp(serial, "1"));
    coefficients.push_back(model_.payload);
    coefficients.insert(coefficients.end(), model_.species.begin(), model_.species.end());
#else
    throw std::runtime_error("Curator native CUDA requires a Kokkos CUDA build");
#endif
  } else throw std::runtime_error("Unsupported Curator executor");

  auto options = arguments(settings_);
  executor_->settings(options.size(), options.data());
  auto values = arguments(coefficients);
  executor_->coeff(values.size(), values.data());
#ifdef CURATOR_NATIVE_CUDA
  if (auto *native = dynamic_cast<PairCuratorDescKokkos<LMPDeviceType> *>(executor_))
    native->validate_payload(model_.model_species, model_.parameter_sha256);
#endif
}


void PairCurator::copy_contract() {
  kokkosable = executor_->kokkosable; execution_space = executor_->execution_space;
  datamask_read = executor_->datamask_read; datamask_modify = executor_->datamask_modify;
  no_virial_fdotr_compute = executor_->no_virial_fdotr_compute;
  reverse_comm_device = executor_->reverse_comm_device;
  fuse_force_clear_flag = executor_->fuse_force_clear_flag;
  atomic_energy_enable = executor_->atomic_energy_enable;
  // Directed edge gradients support the equal-split pair convention only.
  centroidstressflag = CENTROID_NOTAVAIL;
  ghostneigh = executor_->ghostneigh; cutghost = executor_->cutghost;
  comm_forward = executor_->comm_forward; comm_reverse = executor_->comm_reverse;
}
void PairCurator::init_style() {
  if (!executor_) error->all(FLERR, "Curator model has not been loaded");
  if (static_cast<bool>(force->newton_pair) == legacy_)
    error->all(FLERR, "Incompatible newton setting for Curator deployment");
  if (neighbor->includegroup || neighbor->nex_type || neighbor->nex_group || neighbor->nex_mol)
    error->all(FLERR, "Curator requires all atoms and a full neighbor list without exclusions");
  if (atom->nbonds)
    for (int i = 1; i <= 3; ++i)
      if (force->special_lj[i] != 1.0 || force->special_coul[i] != 1.0)
        error->all(FLERR, "Curator requires special_bonds lj/coul 1 1 1 for bonded systems");
  // An explicit pair_coeff I J none may look like implicit mixing to the
  // hybrid neighbor skip logic. Check actual assignments before that happens.
  if (auto *hybrid = dynamic_cast<PairHybrid *>(force->pair)) {
    char *style = force->pair_match_ptr(this);
    for (int i = 1; i <= atom->ntypes; ++i)
      for (int j = i; j <= atom->ntypes; ++j)
        if (!style || !hybrid->check_ijtype(i, j, style))
          error->all(FLERR, "Curator requires all type pairs without hybrid exclusions");
  }
  // Forward callbacks for requests created by the inner Pair. Hybrid matches
  // by pointer and would silently filter out all edges of an unknown style.
  const int first = neighbor->nrequest;
  executor_->init();
  copy_contract();
  for (int i = first; i < neighbor->nrequest; ++i) {
    auto *&request = neighbor->requests[i];
    if (request->get_requestor() != executor_) continue;
    auto *replacement = new CuratorRequest(request, this, instance_me);
    delete request;
    request = replacement;
  }
}
void PairCurator::init_list(int id, NeighList *ptr)
{
  Pair::init_list(id, ptr);
  executor_->init_list(id, ptr);
}
double PairCurator::init_one(int i, int j)
{
  const auto cutoff = executor_->init_one(i, j);
  if (!legacy_ && std::abs(cutoff - model_.cutoff) > 1e-6 * model_.cutoff)
    error->all(FLERR, "Curator payload cutoff does not match the manifest");
  return cutoff;
}
void PairCurator::compute(int eflag, int vflag) {
  if (!list || list->listskip || list->molskip)
    error->all(FLERR, "Curator requires all type pairs without hybrid exclusions");
  if (!model_.production_md && update->nsteps > 0)
    error->all(FLERR, "Diagnostic Curator package only supports run 0");
  if (!legacy_ && (vflag & (VIRIAL_PAIR | VIRIAL_FDOTR)) && !model_.outputs.count("virial"))
    error->all(FLERR, "Curator package does not declare a global virial");
  if (vflag & VIRIAL_CENTROID)
    error->all(FLERR, "Curator does not support centroid/stress/atom");
  if (!legacy_ && (vflag & VIRIAL_ATOM) && !model_.outputs.count("atomic_virial"))
    error->all(FLERR, "Curator package does not declare per-atom virials");
  if (!legacy_ && (eflag & ENERGY_ATOM) && !model_.outputs.count("atomic_energy"))
    error->all(FLERR, "Curator package does not declare atomic energies");
  executor_->compute(eflag, vflag);
  eng_vdwl = executor_->eng_vdwl; eng_coul = executor_->eng_coul;
  for (int i = 0; i < 6; ++i) virial[i] = executor_->virial[i];
  eatom = executor_->eatom; vatom = executor_->vatom; cvatom = executor_->cvatom;
  evflag = executor_->evflag;
  eflag_either = executor_->eflag_either; eflag_global = executor_->eflag_global; eflag_atom = executor_->eflag_atom;
  vflag_either = executor_->vflag_either; vflag_global = executor_->vflag_global; vflag_atom = executor_->vflag_atom;
}
void *PairCurator::extract(const char *name, int &dim) {
  if (!executor_) return nullptr;
#ifdef CURATOR_HAS_MLIAP
  if (auto *mliap = dynamic_cast<PairMLIAP *>(executor_)) {
    void *result = mliap->extract(name, dim);
    if (result) return result;
    int columns = 0;
    if (mliap->extract_peratom(name, columns)) return nullptr;
    if (!model_.scalar_uncertainty.count(name)) return nullptr;
    dim = 0; return mliap->ensure_uncertainty_ptr(name);
  }
#endif
  return executor_->extract(name, dim);
}
void *PairCurator::extract_peratom(const char *name, int &columns) {
  if (!executor_) return nullptr;
  if (!legacy_ && !model_.per_atom_uncertainty.count(name)) return nullptr;
  return executor_->extract_peratom(name, columns);
}
double PairCurator::memory_usage() { return executor_ ? executor_->memory_usage() : 0.0; }
