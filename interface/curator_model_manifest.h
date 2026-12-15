#ifndef LMP_CURATOR_MODEL_MANIFEST_H
#define LMP_CURATOR_MODEL_MANIFEST_H

#include <set>
#include <string>
#include <vector>

namespace curator {

// Validated package metadata. Reading this never executes a model.
struct Deployment {
  std::string backend;
  std::string payload;
  std::string halo_payload;
  std::string payload_sha256;
  std::string manifest_sha256;
  std::string parameter_sha256;
  std::vector<std::string> species;
  std::vector<std::string> model_species;
  std::set<std::string> outputs;
  std::set<std::string> scalar_uncertainty;
  std::set<std::string> per_atom_uncertainty;
  std::string dtype;
  int max_atoms = 0, max_edges = 0, max_halo_width = 0;
  double cutoff = 0.0;
  bool mpi = false;
  bool production_md = true;
  bool fallback = false;
};

bool has_npz_suffix(const std::string &path);
void require_raw_torchscript_path(const std::string &path);
int atomic_number(const std::string &symbol);
Deployment read_manifest(const std::string &path, bool kokkos, bool native_cuda, bool pjrt = false);

}  // namespace curator
#endif
