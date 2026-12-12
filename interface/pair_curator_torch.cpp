/* Curator single-rank TorchScript pair style.
   References: https://github.com/mir-group/pair_nequip and LAMMPS. */
#include "pair_curator_torch.h"
#ifdef CURATOR_TORCH_CUDA
#include "curator_cuda.h"
#include <c10/cuda/CUDAFunctions.h>
#endif

#include "atom.h"
#include "comm.h"
#include "domain.h"
#include "error.h"
#include "force.h"
#include "memory.h"
#include "neigh_list.h"
#include "neighbor.h"
#include "update.h"
#include "utils.h"
#include <torch/cuda.h>
#include <torch/script.h>
#include <cmath>
#include <cstdlib>
#include <cstring>

using namespace LAMMPS_NS;

struct PairCuratorTorch::Module {
  torch::jit::Module model;
  torch::Device device = torch::kCPU;
  c10::ScalarType precision = torch::kFloat32;
};

PairCuratorTorch::PairCuratorTorch(LAMMPS *lmp) : Pair(lmp), state(std::make_unique<Module>())
{
  restartinfo = 0;
  manybody_flag = 1;
  single_enable = 0;
  // A ghost has already contributed to its owner. Owner positions alone
  // cannot reconstruct the periodic part of the virial from the folded forces.
  no_virial_fdotr_compute = 1;
#ifdef CURATOR_TORCH_CUDA
  const char *force_cpu = std::getenv("CURATOR_FORCE_CPU");
  if ((!force_cpu || !*force_cpu || !utils::logical(FLERR, force_cpu, false, lmp)) &&
      torch::cuda::is_available()) {
    const int device = c10::cuda::current_device();
    curator::set_cuda_allocator_limit(device);
    state->device = torch::Device(torch::kCUDA, device);
  }
#endif
}

PairCuratorTorch::~PairCuratorTorch()
{
  if (allocated) {
    memory->destroy(setflag);
    memory->destroy(cutsq);
  }
}

void PairCuratorTorch::init_style()
{
  if (comm->nprocs != 1)
    error->all(FLERR, "Curator TorchScript requires one MPI rank");
  if (!atom->tag_enable) error->all(FLERR, "Curator TorchScript requires atom IDs");
  if (strcmp(update->unit_style, "metal") != 0)
    error->all(FLERR, "Curator requires units metal");
  neighbor->add_request(this, NeighConst::REQ_FULL);
}

void PairCuratorTorch::settings(int narg, char **arg)
{
  uncertainties.clear();
  if (narg == 0) return;
  if (strcmp(arg[0], "uncertainty") != 0)
    error->all(FLERR, "Unknown Curator pair_style keyword {}", arg[0]);
  if (narg == 1) uncertainties["force_sd"] = 0.0;
  for (int k = 1; k < narg; ++k) uncertainties[arg[k]] = 0.0;
}

void PairCuratorTorch::coeff(int narg, char **arg)
{
  const int n = atom->ntypes;
  if (narg != n+3 || strcmp(arg[0], "*") || strcmp(arg[1], "*"))
    error->all(FLERR, "Expected pair_coeff * * file.pt followed by one atomic number per type");
  if (!allocated) {
    memory->create(setflag, n+1, n+1, "curator:setflag");
    memory->create(cutsq, n+1, n+1, "curator:cutsq");
    allocated = 1;
  }
  type_mapper.resize(n+1);
  for (int i = 1; i <= n; ++i) {
    int z = utils::inumeric(FLERR, arg[i+2], false, lmp);
    if (z < 1 || z > 118) error->all(FLERR, "Invalid atomic number {}", z);
    type_mapper[i] = z;
    for (int j = i; j <= n; ++j) setflag[i][j] = 1;
  }
  auto &model = state->model;
  auto &precision = state->precision;
  const auto &device = state->device;
  torch::jit::ExtraFilesMap metadata{{"cutoff", ""}};
  try {
    model = torch::jit::load(arg[2], device, metadata);
    model.eval();
    cutoff = std::stod(metadata["cutoff"]);
  } catch (const std::exception &e) {
    error->all(FLERR, "Cannot load Curator TorchScript model and cutoff: {}", e.what());
  }
  if (!std::isfinite(cutoff) || cutoff <= 0.0)
    error->all(FLERR, "Invalid Curator model cutoff");
  for (const auto &p : model.parameters()) {
    if (p.is_floating_point()) {
      precision = p.scalar_type();
      break;
    }
  }
  if (precision != torch::kFloat32 && precision != torch::kFloat64)
    error->all(FLERR, "Curator TorchScript requires FP32 or FP64 parameters");
  if (comm->me == 0) utils::logmesg(lmp, "Curator TorchScript on {} (cutoff {})\n", device.str(), cutoff);
}

auto PairCuratorTorch::graph()
{
  const auto &device = state->device;
  const auto precision = state->precision;
  const int n = atom->nlocal;
  if (list->inum != n) error->all(FLERR, "Curator requires a full neighbor list for all local atoms");
  std::unordered_map<tagint, int> owners;
  owners.reserve(n);
  auto numbers = torch::empty({n}, torch::kInt64);
  auto z = numbers.accessor<int64_t, 1>();
  int64_t capacity = 0;
  for (int i = 0; i < n; ++i) {
    if (atom->tag[i] <= 0 || !owners.emplace(atom->tag[i], i).second)
      error->all(FLERR, "Curator requires unique positive owned atom IDs");
    z[i] = type_mapper[atom->type[i]];
    capacity += list->numneigh[i];
  }
  auto indices = torch::empty({capacity, 2}, torch::kInt64);
  auto vectors = torch::empty({capacity, 3}, torch::kFloat64);
  auto edge = indices.accessor<int64_t, 2>();
  auto diff = vectors.accessor<double, 2>();
  int64_t count = 0;
  for (int ii = 0; ii < list->inum; ++ii) {
    const int i = list->ilist[ii];
    for (int jj = 0; jj < list->numneigh[i]; ++jj) {
      const int j = list->firstneigh[i][jj] & NEIGHMASK;
      double rsq = 0.0;
      for (int k = 0; k < 3; ++k) {
        double dx = atom->x[j][k] - atom->x[i][k];
        diff[count][k] = dx;
        rsq += dx*dx;
      }
      // Keep nonzero self-images in small periodic boxes.
      if (rsq >= cutoff*cutoff || rsq <= 1e-20) continue;
      auto owner = owners.find(atom->tag[j]);
      if (owner == owners.end()) error->all(FLERR, "Missing local owner for Curator periodic image");
      edge[count][0] = i;
      edge[count][1] = owner->second;
      ++count;
    }
  }
  const auto *h = domain->h;
  auto cell = torch::tensor({h[0], 0., 0., h[5], h[1], 0., h[4], h[3], h[2]}, torch::kFloat64);
  auto ids = torch::TensorOptions().dtype(torch::kInt64).device(device);
  c10::Dict<std::string, torch::Tensor> input;
  input.insert("n_atoms", torch::full({1}, n, ids));
  input.insert("_n_pairs", torch::full({1}, count, ids));
  input.insert("_edge_index", indices.narrow(0, 0, count).to(device));
  input.insert("_edge_difference", vectors.narrow(0, 0, count).to(device, precision));
  input.insert("_image_index", torch::zeros({n}, ids));
  input.insert("atomic_numbers", numbers.to(device));
  input.insert("cell", cell.view({1, 3, 3}).to(device, precision));
  return input;
}

void PairCuratorTorch::compute(int eflag, int vflag)
{
  ev_init(eflag, vflag);
  if (vflag_atom || cvflag_atom)
    error->all(FLERR, "Curator TorchScript does not supply per-atom virials");
  atomic_uncertainties.clear();
  for (auto &item : uncertainties) item.second = 0.0;
  const int n = atom->nlocal;
  if (!n) return;
  const auto output = state->model.forward({graph()}).toGenericDict();
  auto read = [&](const std::string &key) {
    auto it = output.find(key);
    if (it == output.end() || !it->value().isTensor())
      error->all(FLERR, "Missing Curator output '{}'. Re-export the model for LAMMPS", key);
    return it->value().toTensor().detach().to(torch::kCPU, torch::kFloat64).contiguous();
  };
  const auto forces = read("forces");
  if (forces.dim() != 2 || forces.size(0) != n || forces.size(1) != 3)
    error->all(FLERR, "Curator forces must have shape (nlocal, 3)");
  if (eflag_global) {
    const auto energy = read("energy");
    if (energy.numel() != 1) error->all(FLERR, "Curator energy must be a scalar");
    eng_vdwl += energy.item<double>();
  }
  if (eflag_atom) {
    const auto values = read("atomic_energy");
    if (values.numel() != n) error->all(FLERR, "Expected one Curator energy per atom");
    for (int i = 0; i < n; ++i) eatom[i] += values.data_ptr<double>()[i];
  }
  if (vflag_global) {
    const auto values = read("virial");
    if (values.numel() != 6 || values.size(-1) != 6)
      error->all(FLERR, "Curator requires a six-component global virial");
    // ASE [xx yy zz yz xz xy] -> LAMMPS [xx yy zz xy xz yz].
    constexpr int order[] = {0, 1, 2, 5, 4, 3};
    for (int k = 0; k < 6; ++k) virial[k] += values.data_ptr<double>()[order[k]];
  }
  for (auto &entry : uncertainties) {
    const auto values = read(entry.first);
    if (values.numel() != 1 && values.numel() != n)
      error->all(FLERR, "Curator uncertainty {} must be scalar or per atom", entry.first);
    if (values.numel() == 1) entry.second = values.item<double>();
    // A legacy one-atom vector has the same size as a scalar. Keep both
    // accessors available for that case, preserving the original scalar API.
    if (values.numel() == n && values.dim() > 0)
      atomic_uncertainties[entry.first].assign(values.data_ptr<double>(), values.data_ptr<double>() + n);
  }
  auto f = forces.accessor<double, 2>();
  for (int i = 0; i < n; ++i)
    for (int k = 0; k < 3; ++k) atom->f[i][k] += f[i][k];
}

void *PairCuratorTorch::extract(const char *name, int &dim)
{
  dim = 0;
  if (atom->nlocal > 1 && atomic_uncertainties.count(name)) return nullptr;
  auto it = uncertainties.find(std::string(name));
  if (it == uncertainties.end()) return nullptr;
  return static_cast<void *>(&it->second);
}

void *PairCuratorTorch::extract_peratom(const char *name, int &columns)
{
  columns = 0;
  auto it = atomic_uncertainties.find(name);
  return it == atomic_uncertainties.end() ? nullptr : it->second.data();
}
