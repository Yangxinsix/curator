#include "curator_model_manifest.h"
#include "json.h"
#include <openssl/evp.h>

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <memory>
#include <stdexcept>

namespace curator {
using LAMMPS_NS::json;
namespace fs = std::filesystem;

bool has_npz_suffix(const std::string &path)
{
  if (path.size() < 4) return false;
  auto suffix = path.substr(path.size() - 4);
  for (char &c : suffix) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  return suffix == ".npz";
}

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

struct Entry {
  std::string backend, path, digest;
  bool mpi, kokkos, mpi_kokkos, mpi_host_only;
};

Entry read_entry(const json &entry, const fs::path &root)
{
  const auto backend = entry.at("backend").get<std::string>();
  const auto &runtime = entry.at("runtime");
  const auto &payload = entry.at("payload");
  const auto &format = payload.at("format");
  require((backend == "torchscript" && format == "torchscript") ||
          (backend == "mliap" && format == "python") ||
          (backend == "jax" && format == "npz") ||
          (backend == "native_cuda" && format == "cdesc"), "Invalid Curator backend or payload format");
  require(runtime.value("newton", "on") == "on", "Curator packages require newton on");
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
  // Unified dispatches by filename. A symlink must not change the loader.
  if (backend == "jax")
    require(relative.extension() == ".npz" && path.extension() == ".npz",
            "Curator JAX payloads require the lowercase .npz suffix");
  else
    require(!has_npz_suffix(name) && !has_npz_suffix(path.string()),
            "Curator .npz payloads require the jax backend");
  const auto expected = payload.at("sha256").get<std::string>();
  validate_digest(expected);
  require(sha256(path) == expected, "Curator payload checksum mismatch: " + name);
  const bool uncertainty_bridge = runtime.value("uncertainty_bridge_required", false);
  require(backend != "jax" || !uncertainty_bridge, "Curator JAX does not support uncertainty");
  const bool mpi = runtime.at("mpi").get<bool>();
  require(backend != "jax" || !mpi, "Curator JAX supports one MPI rank");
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

Deployment read_manifest(const std::string &path, bool kokkos, bool native_cuda)
{
  Deployment model;
  const auto doc = parse(path, model.manifest_sha256);
  require(doc.at("schema") == "curator.lammps.model", "Unknown Curator model schema");
  for (auto name : {"version", "schema_version", "energy_derivative_scaling_version"}) {
    if (std::string(name) != "version" && !doc.contains(name)) continue;
    require(doc.at(name).is_number_integer() && doc.at(name) == 1, "Unsupported Curator model version");
  }
  require(doc.at("units") == "metal", "Curator requires units metal");
  const auto dtype = doc.value("dtype", "float32");
  require(dtype == "float32" || dtype == "float64", "Unsupported Curator model precision");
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
  if (doc.at("backend") == "jax") {
    const auto size = doc.value("ensemble_size", json(1));
    require(size.is_number_integer() && size == 1 && (!doc.contains("head") || doc.at("head").is_null()),
            "Curator JAX requires a single model without a selected head");
    const auto uncertainty = caps.value("uncertainty", json(nullptr));
    require((uncertainty.is_null() || uncertainty == "none") && model.scalar_uncertainty.empty() &&
            model.per_atom_uncertainty.empty(), "Curator JAX does not support uncertainty");
    const std::set<std::string> supported = {"energy", "atomic_energy", "forces", "virial", "atomic_virial"};
    for (const auto &key : model.outputs)
      require(supported.count(key), "Unsupported Curator JAX output: " + key);
  }
  for (const auto &keys : {model.scalar_uncertainty, model.per_atom_uncertainty})
    for (const auto &key : keys)
      require(model.outputs.count(key), "Undeclared Curator uncertainty output: " + key);

  const auto root = fs::canonical(fs::absolute(path).parent_path());
  auto entry = read_entry(doc, root);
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
