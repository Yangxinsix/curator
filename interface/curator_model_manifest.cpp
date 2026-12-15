#include "curator_model_manifest.h"
#include "json.h"
#include "lmptype.h"
#include <openssl/evp.h>

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <stdexcept>

namespace curator {
using LAMMPS_NS::json;
namespace fs = std::filesystem;

int atomic_number(const std::string &symbol)
{
  static const char *elements[] = {
    "X","H","He","Li","Be","B","C","N","O","F","Ne","Na","Mg","Al","Si","P","S","Cl","Ar",
    "K","Ca","Sc","Ti","V","Cr","Mn","Fe","Co","Ni","Cu","Zn","Ga","Ge","As","Se","Br","Kr",
    "Rb","Sr","Y","Zr","Nb","Mo","Tc","Ru","Rh","Pd","Ag","Cd","In","Sn","Sb","Te","I","Xe",
    "Cs","Ba","La","Ce","Pr","Nd","Pm","Sm","Eu","Gd","Tb","Dy","Ho","Er","Tm","Yb","Lu","Hf",
    "Ta","W","Re","Os","Ir","Pt","Au","Hg","Tl","Pb","Bi","Po","At","Rn","Fr","Ra","Ac","Th",
    "Pa","U","Np","Pu","Am","Cm","Bk","Cf","Es","Fm","Md","No","Lr","Rf","Db","Sg","Bh","Hs",
    "Mt","Ds","Rg","Cn","Nh","Fl","Mc","Lv","Ts","Og"
  };
  for (int i = 1; i <= 118; ++i)
    if (symbol == elements[i]) return i;
  throw std::runtime_error("Unknown Curator model species: " + symbol);
}

namespace {
void require(bool ok, const std::string &message)
{
  if (!ok) throw std::runtime_error(message);
}

bool has_suffix(const std::string &path, const std::string &suffix)
{
  if (path.size() < suffix.size()) return false;
  auto tail = path.substr(path.size() - suffix.size());
  for (char &c : tail) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  return tail == suffix;
}

// A symlink must not change the loader, even for legacy raw TorchScript.
void check_suffix(const std::string &backend, const fs::path &name, const fs::path &path)
{
  if (backend == "jax")
    require(name.extension() == ".npz" && path.extension() == ".npz",
            "Curator JAX payloads require the lowercase .npz suffix");
  else
    require(!has_npz_suffix(name.string()) && !has_npz_suffix(path.string()),
            "Curator JAX requires a model.json package with the jax backend for .npz payloads");
  if (backend == "pjrt")
    require(name.extension() == ".mlirbc" && path.extension() == ".mlirbc",
            "Curator PJRT payloads require the lowercase .mlirbc suffix");
  else
    require(!has_suffix(name.string(), ".mlirbc") && !has_suffix(path.string(), ".mlirbc"),
            "Curator PJRT requires a model.json package and pair_style curator/pjrt for .mlirbc payloads");
}

void validate_digest(const std::string &value)
{
  require(value.size() == 64 && value.find_first_not_of("0123456789abcdef") == std::string::npos,
          "Invalid SHA-256 digest in Curator manifest");
}

constexpr auto manifest_size_error = "Expected a Curator manifest of at most 1 MiB";

std::string sha256(const fs::path &path, std::string *manifest = nullptr)
{
  std::ifstream file(path, std::ios::binary);
  const std::string kind = manifest ? "manifest" : "payload";
  require(file.good(), "Cannot open Curator " + kind + " " + path.string());
  std::unique_ptr<EVP_MD_CTX, decltype(&EVP_MD_CTX_free)> ctx(EVP_MD_CTX_new(), EVP_MD_CTX_free);
  require(ctx && EVP_DigestInit_ex(ctx.get(), EVP_sha256(), nullptr) == 1, "Cannot initialize SHA-256");
  std::array<char, 65536> buffer;
  while (file) {
    file.read(buffer.data(), buffer.size());
    if (manifest) {
      require(manifest->size() + file.gcount() <= 1024 * 1024, manifest_size_error);
      manifest->append(buffer.data(), file.gcount());
    }
    require(EVP_DigestUpdate(ctx.get(), buffer.data(), file.gcount()) == 1, "SHA-256 update failed");
  }
  std::array<unsigned char, 32> digest;
  unsigned int length = 0;
  require(file.eof() && EVP_DigestFinal_ex(ctx.get(), digest.data(), &length) == 1 &&
          length == digest.size(), "Cannot hash Curator " + kind);
  const char *hex = "0123456789abcdef";
  std::string result;
  for (const auto byte : digest) {
    result += hex[byte >> 4];
    result += hex[byte & 15];
  }
  return result;
}

void read_pjrt(const json &runtime, Deployment &model)
{
  const auto &abi = runtime.at("pjrt_abi");
  require(abi.is_number_integer() && abi == 1 && runtime.at("platform") == "cuda",
          "Curator PJRT requires CUDA and pjrt_abi 1");
  for (const auto *key : {"python_required", "libtorch_required", "kokkos_required"})
    require(runtime.at(key) == false, std::string("Curator PJRT requires false for ") + key);
  require(runtime.at("required_lammps_packages") == json::array({"CURATOR"}) &&
          !runtime.value("mpi_requires_kokkos_halo", false) && !runtime.value("mpi_host_only", false),
          "Curator PJRT requires the CURATOR package and its own communication bridge");

  constexpr auto limit = std::numeric_limits<std::int32_t>::max();
  auto capacity = [&](const char *key) {
    const auto &value = runtime.at(key);
    require(value.is_number_integer() && value > 0 && value.get<std::uint64_t>() <= limit,
            std::string("Invalid Curator PJRT capacity: ") + key);
    return value.get<int>();
  };
  model.max_atoms = capacity("max_atoms");
  model.max_edges = capacity("max_edges");
  require(model.max_atoms <= NEIGHMASK, "Curator PJRT max_atoms exceeds the LAMMPS neighbor index limit");
  // Both packed tensors are indexed with int32. Check in wider arithmetic
  // before the pair style allocates graph [n,m,Z,ij] and output [E,dE/dr].
  const std::int64_t n = model.max_atoms, m = model.max_edges;
  require(2 + n + 2 * m <= limit && n + 3 * m <= limit, "Curator PJRT capacity exceeds int32 indexing");
}

struct Entry {
  std::string backend, path, digest;
  bool mpi, kokkos, mpi_kokkos, mpi_host_only;
};

Entry read_entry(const json &entry, const fs::path &root, const char *key = "payload")
{
  const auto backend = entry.at("backend").get<std::string>();
  const auto &runtime = entry.at("runtime");
  const auto &payload = entry.at(key);
  const auto &format = payload.at("format");
  require((backend == "torchscript" && format == "torchscript") ||
          (backend == "mliap" && format == "python") ||
          (backend == "jax" && format == "npz") ||
          (backend == "pjrt" && format == "stablehlo") ||
          (backend == "native_cuda" && format == "cdesc"), "Invalid Curator backend or payload format");
  require(runtime.value("newton", "on") == "on", "Curator packages require newton on");
  if (backend != "pjrt")
    require(!runtime.contains("pjrt_abi") && !runtime.contains("max_atoms") && !runtime.contains("max_edges"),
            "Curator PJRT runtime fields require the pjrt backend");
  const auto name = payload.at("path").get<std::string>();
  const fs::path relative(name);
  require(!name.empty() && !relative.is_absolute() && name.find('\0') == std::string::npos &&
          name.find('\\') == std::string::npos && !(name.size() > 1 && name[1] == ':') &&
          std::find(relative.begin(), relative.end(), "..") == relative.end(),
          "Curator payload must stay inside the package");
  const auto path = fs::canonical(root / relative);
  const auto under_root = path.lexically_relative(root);
  require(!under_root.empty() && *under_root.begin() != ".." && fs::is_regular_file(path),
          "Curator payload resolves outside the package or is not a file");
  check_suffix(backend, relative, path);
  const auto expected = payload.at("sha256").get<std::string>();
  validate_digest(expected);
  require(sha256(path) == expected, "Curator payload checksum mismatch: " + name);
  const bool uncertainty_bridge = runtime.value("uncertainty_bridge_required", false);
  if (backend == "jax" || backend == "pjrt")
    require(!uncertainty_bridge, "Curator JAX and PJRT do not support uncertainty");
  const bool mpi = runtime.at("mpi").get<bool>();
  if (mpi && (backend == "jax" || backend == "pjrt"))
    require(runtime.value("mpi_ghost_semantics", "") == "owned_energy_ghost_reverse" &&
            (backend == "pjrt" || runtime.value("mpi_host_only", false)),
            "Curator JAX MPI requires a compatible halo deployment");
  require(entry.contains("halo_payload") == (mpi && backend == "pjrt"),
          "Only an MPI-capable PJRT package requires a halo payload");
  const bool single_node = runtime.value("mpi_single_node", false);
  require(single_node == (mpi && backend == "native_cuda"),
          "Only single-node MPI is supported for native Curator CUDA models");
  return {backend, path.string(), expected, mpi, runtime.value("kokkos_required", false),
          runtime.value("mpi_requires_kokkos_halo", false), runtime.value("mpi_host_only", false)};
}

json parse(const std::string &path, std::string &digest)
{
  require(fs::is_regular_file(path), manifest_size_error);
  // Hash exactly the bytes we parse, including when the file is replaced.
  std::string contents;
  digest = sha256(path, &contents);
  std::vector<std::set<std::string>> keys;
  auto check = [&](int depth, json::parse_event_t event, json &value) {
    require(depth <= 64, "Curator manifest nesting is too deep");
    if (event == json::parse_event_t::object_start) keys.emplace_back();
    if (event == json::parse_event_t::object_end) keys.pop_back();
    if (event == json::parse_event_t::key)
      require(keys.back().insert(value.get<std::string>()).second, "Duplicate key in Curator manifest");
    return true;
  };
  return json::parse(contents, check);
}
}  // namespace

bool has_npz_suffix(const std::string &path) { return has_suffix(path, ".npz"); }

void require_raw_torchscript_path(const std::string &path)
{
  check_suffix("torchscript", path, fs::weakly_canonical(path));
}

Deployment read_manifest(const std::string &path, bool kokkos, bool native_cuda, bool pjrt)
{
  Deployment model;
  const auto doc = parse(path, model.manifest_sha256);
  require(doc.at("schema") == "curator.lammps.model", "Unknown Curator model schema");
  for (auto name : {"version", "schema_version", "energy_derivative_scaling_version"}) {
    if (std::string(name) != "version" && !doc.contains(name)) continue;
    require(doc.at(name).is_number_integer() && doc.at(name) == 1, "Unsupported Curator model version");
  }
  require(doc.at("units") == "metal", "Curator requires units metal");
  if (pjrt) {
    require(doc.at("backend") == "pjrt", "pair_style curator/pjrt requires a PJRT package");
    require(!kokkos, "pair_style curator/pjrt does not support Kokkos");
    require(doc.contains("dtype"), "Curator PJRT requires an explicit dtype");
    read_pjrt(doc.at("runtime"), model);
  } else {
    require(doc.at("backend") != "pjrt", "Curator PJRT packages require pair_style curator/pjrt");
  }
  model.dtype = doc.value("dtype", "float32");
  require(model.dtype == "float32" || model.dtype == "float64", "Unsupported Curator model precision");
  require(doc.at("cutoff").is_number(), "Expected a numeric Curator cutoff");
  model.cutoff = doc.at("cutoff").get<double>();
  require(std::isfinite(model.cutoff) && model.cutoff > 0, "Invalid Curator cutoff");
  model.species = doc.at("species").get<std::vector<std::string>>();
  model.model_species = doc.value("model_species", model.species);
  const std::set<std::string> elements(model.species.begin(), model.species.end());
  require(!elements.empty() && elements.size() == model.species.size() &&
          model.model_species.size() == elements.size() &&
          std::set<std::string>(model.model_species.begin(), model.model_species.end()) == elements,
          "Curator requires consistent, unique elements");
  for (const auto &element : elements) atomic_number(element);
  if (doc.contains("parameter_sha256")) {
    model.parameter_sha256 = doc.at("parameter_sha256").get<std::string>();
    validate_digest(model.parameter_sha256);
  }
  const auto &caps = doc.at("capabilities");
  model.production_md = caps.value("production_md", true);
  require(!caps.value("charges", false) && caps.value("force_closure", true),
          "Curator does not support QEq or incomplete force closure in this runtime");
  model.outputs = caps.at("outputs").get<std::set<std::string>>();
  require(model.outputs.count("energy") && model.outputs.count("forces"),
          "Curator deployments must provide energy and forces");
  require(doc.at("backend") != "torchscript" || !model.outputs.count("atomic_virial"),
          "Curator TorchScript does not supply per-atom virials");
  for (const auto &key : model.outputs)
    require(!key.empty() && key.find('\0') == std::string::npos, "Invalid Curator output name");
  model.scalar_uncertainty = caps.value("scalar_uncertainty", std::set<std::string>{});
  model.per_atom_uncertainty = caps.value("per_atom_uncertainty", std::set<std::string>{});
  if (doc.at("backend") == "jax" || pjrt) {
    const auto size = doc.value("ensemble_size", json(1));
    const std::string backend = pjrt ? "PJRT" : "JAX";
    require(size.is_number_integer() && size == 1 && (!doc.contains("head") || doc.at("head").is_null()),
            "Curator " + backend + " requires a single model without a selected head");
    const auto uncertainty = caps.value("uncertainty", json(nullptr));
    require((uncertainty.is_null() || uncertainty == "none") && model.scalar_uncertainty.empty() &&
            model.per_atom_uncertainty.empty(), "Curator " + backend + " does not support uncertainty");
    const std::set<std::string> supported = {"energy", "atomic_energy", "forces", "virial", "atomic_virial"};
    for (const auto &key : model.outputs)
      require(supported.count(key), "Unsupported Curator " + backend + " output: " + key);
  }
  for (const auto &keys : {model.scalar_uncertainty, model.per_atom_uncertainty})
    for (const auto &key : keys)
      require(model.outputs.count(key), "Undeclared Curator uncertainty output: " + key);

  const auto root = fs::canonical(fs::absolute(path).parent_path());
  auto entry = read_entry(doc, root);
  if (pjrt && entry.mpi) {
    model.halo_payload = read_entry(doc, root, "halo_payload").path;
    require(model.halo_payload != entry.path, "PJRT requires distinct single-rank and MPI entry points");
    const auto &width = doc.at("halo_payload").at("max_width");
    require(width.is_number_integer() && width >= 0 &&
                width.get<std::uint64_t>() <= std::numeric_limits<std::int32_t>::max() / 2 / model.max_atoms,
            "Invalid Curator PJRT halo max_width for the configured max_atoms");
    model.max_halo_width = width.get<int>();
  }
  if (doc.contains("fallback")) {
    auto fallback = read_entry(doc.at("fallback"), root);
    require(entry.backend == "native_cuda" && fallback.backend == "mliap",
            "Only native_cuda packages support an ML-IAP fallback");
    if (!native_cuda || !kokkos) {
      entry = fallback;
      model.fallback = true;
    }
  }
  require(entry.backend != "native_cuda" || (native_cuda && kokkos),
          "Native CUDA requires a CUDA/Kokkos build, -sf kk or a packaged ML-IAP fallback");
  require(!entry.kokkos || kokkos, "Selected Curator model requires Kokkos");
  model.backend = entry.backend;
  model.payload = entry.path;
  model.payload_sha256 = entry.digest;
  model.mpi = entry.mpi && (!entry.mpi_kokkos || kokkos) && (!entry.mpi_host_only || !kokkos);
  return model;
}

}  // namespace curator
