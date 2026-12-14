// CDESC v1. Keep field IDs and native capacities in sync with descriptor/cdesc.py.
#include "curator_cdesc.h"

#include <openssl/evp.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <initializer_list>
#include <iterator>
#include <limits>
#include <memory>

namespace curator {
namespace cdesc {

const CDescField &required_field(const Fields &fields, uint32_t id)
{
  const auto found = fields.find(id);
  if (found == fields.end())
    throw std::runtime_error("missing required CDESC field " + std::to_string(id));
  return found->second;
}

namespace {

constexpr uint8_t Float32 = 1, Int32 = 2, UInt8 = 3;
constexpr uint64_t MaxIndex = std::numeric_limits<int32_t>::max();
static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559, "CDESC requires float32");

// Check each length against the physical file size before allocating its data.
class Reader {
 public:
  explicit Reader(const std::string &path) : input(path, std::ios::binary | std::ios::ate)
  {
    const auto length = input.tellg();
    if (length < 0) throw std::runtime_error("cannot open CDESC file " + path);
    remaining = static_cast<uint64_t>(length);
    input.seekg(0);
  }

  void read(void *destination, uint64_t count)
  {
    if (count > remaining || (count && !input.read(static_cast<char *>(destination), count)))
      throw std::runtime_error("truncated CDESC file");
    remaining -= count;
  }

  template <class T> T get()
  {
    T value;
    read(&value, sizeof(T));
    return value;
  }

  void padding()
  {
    // The complete file and every record end at an eight-byte boundary.
    while (remaining % 8)
      if (get<uint8_t>() != 0) throw std::runtime_error("nonzero CDESC padding");
  }

  uint64_t remaining;

 private:
  std::ifstream input;
};

void read_species(Reader &input, CDescFile &result, uint32_t count)
{
  // The training type table uses increasing atomic number. The user-specified
  // LAMMPS type order is a separate permutation in the package manifest.
  static const char *const elements[] = {
      "H", "He", "Li", "Be", "B", "C", "N", "O", "F", "Ne", "Na", "Mg", "Al", "Si",
      "P", "S", "Cl", "Ar", "K", "Ca", "Sc", "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni",
      "Cu", "Zn", "Ga", "Ge", "As", "Se", "Br", "Kr", "Rb", "Sr", "Y", "Zr", "Nb",
      "Mo", "Tc", "Ru", "Rh", "Pd", "Ag", "Cd", "In", "Sn", "Sb", "Te", "I", "Xe",
      "Cs", "Ba", "La", "Ce", "Pr", "Nd", "Pm", "Sm", "Eu", "Gd", "Tb", "Dy", "Ho",
      "Er", "Tm", "Yb", "Lu", "Hf", "Ta", "W", "Re", "Os", "Ir", "Pt", "Au", "Hg",
      "Tl", "Pb", "Bi", "Po", "At", "Rn", "Fr", "Ra", "Ac", "Th", "Pa", "U", "Np",
      "Pu", "Am", "Cm", "Bk", "Cf", "Es", "Fm", "Md", "No", "Lr", "Rf", "Db", "Sg",
      "Bh", "Hs", "Mt", "Ds", "Rg", "Cn", "Nh", "Fl", "Mc", "Lv", "Ts", "Og"};
  if (count == 0 || count > 118) throw std::runtime_error("invalid CDESC species count");
  auto next = std::begin(elements);
  for (uint32_t i = 0; i < count; ++i) {
    const auto length = input.get<uint32_t>();
    if (length == 0 || length > 2 || input.get<uint32_t>() != 0)
      throw std::runtime_error("invalid CDESC species record");
    char text[2];
    input.read(text, length);
    input.padding();
    result.species.emplace_back(text, length);
    next = std::find(next, std::end(elements), result.species.back());
    if (next == std::end(elements)) throw std::runtime_error("invalid CDESC species order or symbol");
    ++next;
  }
}

void read_field(Reader &input, Fields &fields)
{
  const auto id = input.get<uint32_t>();
  const auto dtype = input.get<uint8_t>();
  const auto rank = input.get<uint8_t>();
  const auto reserved = input.get<uint16_t>();
  const auto bytes = input.get<uint64_t>();
  if (reserved || input.get<uint64_t>() || fields.count(id) || rank > 4 ||
      (dtype != Float32 && dtype != Int32 && dtype != UInt8))
    throw std::runtime_error("invalid or duplicate CDESC field " + std::to_string(id));

  auto &field = fields[id];
  field.dtype = dtype;
  uint64_t elements = 1;
  for (unsigned axis = 0; axis < rank; ++axis) {
    const auto extent = input.get<uint64_t>();
    // Native tensor offsets are signed 32-bit integers.
    if (extent > MaxIndex || (extent && elements > MaxIndex / extent))
      throw std::runtime_error("CDESC shape exceeds native index capacity");
    elements *= extent;
    field.shape.push_back(extent);
  }
  if (bytes != elements * (dtype == UInt8 ? 1 : 4) || bytes > input.remaining ||
      bytes > field.data.max_size())
    throw std::runtime_error("invalid byte count for CDESC field " + std::to_string(id));
  field.data.resize(bytes);
  input.read(field.data.data(), bytes);
  input.padding();
  if (dtype == Float32) {
    for (size_t offset = 0; offset < bytes; offset += sizeof(float)) {
      float value;
      std::memcpy(&value, field.data.data() + offset, sizeof(value));
      if (!std::isfinite(value))
        throw std::runtime_error("non-finite CDESC field " + std::to_string(id));
    }
  }
}

const CDescField &tensor(const Fields &fields, uint32_t id, uint8_t dtype,
                         std::initializer_list<uint64_t> shape)
{
  const auto &field = required_field(fields, id);
  if (field.dtype != dtype ||
      !std::equal(shape.begin(), shape.end(), field.shape.begin(), field.shape.end()))
    throw std::runtime_error("invalid shape or dtype for CDESC field " + std::to_string(id));
  return field;
}

bool flag(const Fields &fields, uint32_t id)
{
  const auto value = scalar_field<uint8_t>(fields, id, UInt8);
  if (value > 1) throw std::runtime_error("invalid CDESC boolean field " + std::to_string(id));
  return value != 0;
}

void validate_nep(const Fields &fields, uint64_t ntypes)
{
  const auto lmax = scalar_field<int32_t>(fields, 4, Int32);
  const bool q222 = flag(fields, 5), q1111 = flag(fields, 6), typewise = flag(fields, 7);
  if (scalar_field<float>(fields, 2, Float32) <= 0 || lmax < 1 || lmax > 4 || (q222 && lmax < 2))
    throw std::runtime_error("unsupported CDESC NEP angular metadata");

  const auto channels = [&](uint32_t id) {
    const auto &field = required_field(fields, id);
    const auto &shape = field.shape;
    if (field.dtype != Float32 || shape.size() != 3 || shape[0] != ntypes * ntypes ||
        shape[1] == 0 || shape[2] == 0 || shape[2] > 16)
      throw std::runtime_error("invalid CDESC NEP coefficient shape");
    return shape[1];
  };
  const auto radial = channels(100), angular = channels(101);
  const auto dim = radial + angular * (lmax + q222 + q1111);
  if (dim > MaxIndex || radial + angular * lmax * (lmax + 2) > MaxIndex / sizeof(float))
    throw std::runtime_error("CDESC NEP descriptor exceeds native capacity");
  const auto &output = required_field(fields, 105);
  if (output.dtype != Float32 || output.shape.size() != 2 || output.shape[0] != ntypes ||
      output.shape[1] == 0 || output.shape[1] > 128)
    throw std::runtime_error("invalid CDESC NEP output shape");
  const auto hidden = output.shape[1];
  if (typewise) {
    tensor(fields, 102, Float32, {ntypes, hidden, dim});
    tensor(fields, 103, Float32, {ntypes, hidden});
    tensor(fields, 104, Float32, {0});
  } else {
    tensor(fields, 102, Float32, {hidden, dim});
    tensor(fields, 103, Float32, {hidden});
    tensor(fields, 104, Float32, {ntypes, hidden});
  }
  tensor(fields, 106, Float32, {});
  tensor(fields, 107, Float32, {q222 ? 4u : 0u});
}

int32_t index_at(const CDescField &field, size_t index)
{
  int32_t value;
  std::memcpy(&value, field.data.data() + index * sizeof(value), sizeof(value));
  return value;
}

void validate_mtp(const Fields &fields, uint64_t ntypes)
{
  const auto nmax = scalar_field<int32_t>(fields, 405, Int32);
  const auto power = scalar_field<float>(fields, 407, Float32);
  const bool cosine = flag(fields, 408);
  if (nmax < 1 || nmax > 32 || scalar_field<float>(fields, 406, Float32) <= 0 ||
      (!cosine && power < 2))
    throw std::runtime_error("unsupported CDESC MTP radial metadata");
  tensor(fields, 400, Float32, {static_cast<uint64_t>(nmax)});
  const auto &linear = required_field(fields, 401);
  if (linear.dtype != Float32 || linear.shape.size() != 2 || linear.shape[0] != ntypes ||
      linear.shape[1] == 0)
    throw std::runtime_error("invalid CDESC MTP coefficient shape");
  const auto dim = linear.shape[1];
  tensor(fields, 402, Float32, {ntypes});
  const auto &families = tensor(fields, 403, Int32, {dim});
  const auto &basis = tensor(fields, 404, Int32, {dim, 3});
  const auto channels = static_cast<int32_t>(ntypes * nmax);
  // Each contraction has one, two or three live channel indices. Checking
  // all three slots prevents a padded -1 from entering a native contraction.
  for (size_t i = 0; i < dim; ++i) {
    const auto family = index_at(families, i);
    if (family < 0 || family >= 17) throw std::runtime_error("invalid CDESC MTP family");
    const int arity = family < 2 ? 1 : family < 7 ? 2 : 3;
    for (int slot = 0; slot < 3; ++slot) {
      const auto channel = index_at(basis, 3 * i + slot);
      if (slot < arity ? (channel < 0 || channel >= channels) : channel != -1)
        throw std::runtime_error("invalid CDESC MTP basis index");
    }
  }
}

// Shared radial convention for ACE and CACE. The CUDA kernels use polynomial
// derivatives at the cutoff unless the cosine switch is selected.
void validate_radial(const Fields &fields, uint32_t prefactor)
{
  const auto scale = scalar_field<float>(fields, prefactor, Float32);
  const auto power = scalar_field<float>(fields, prefactor + 1, Float32);
  const bool cosine = flag(fields, prefactor + 2);
  if (scale <= 0 || (!cosine && power < 2))
    throw std::runtime_error("unsupported CDESC radial cutoff metadata");
}

uint64_t rows(const Fields &fields, uint32_t id, uint64_t width)
{
  const auto &field = required_field(fields, id);
  if (field.dtype != Int32 || field.shape.size() != 2 || field.shape[1] != width)
    throw std::runtime_error("invalid CDESC index matrix " + std::to_string(id));
  return field.shape[0];
}

std::array<int32_t, 5> offsets(const Fields &fields, uint32_t id, uint64_t end)
{
  const auto &field = tensor(fields, id, Int32, {5});
  std::array<int32_t, 5> values;
  for (size_t i = 0; i < values.size(); ++i) values[i] = index_at(field, i);
  if (values[0] || values.back() != static_cast<int32_t>(end) ||
      !std::is_sorted(values.begin(), values.end()))
    throw std::runtime_error("invalid CDESC ACE offsets");
  return values;
}

void validate_ace(const Fields &fields, uint64_t ntypes)
{
  const auto lmax = scalar_field<int32_t>(fields, 4, Int32);
  const auto nmax = scalar_field<int32_t>(fields, 210, Int32);
  const auto correlation = scalar_field<int32_t>(fields, 211, Int32);
  if (lmax < 0 || lmax > 4 || nmax < 1 || nmax > 32 || correlation < 1 || correlation > 4)
    throw std::runtime_error("unsupported CDESC ACE radial or angular metadata");
  validate_radial(fields, 212);
  tensor(fields, 200, Float32, {static_cast<uint64_t>(nmax)});
  const auto &linear = required_field(fields, 201);
  if (linear.dtype != Float32 || linear.shape.size() != 2 || linear.shape[0] != ntypes ||
      !linear.shape[1])
    throw std::runtime_error("invalid CDESC ACE readout shape");
  tensor(fields, 202, Float32, {ntypes});
  const auto combinations = offsets(fields, 204, rows(fields, 203, 4));
  const auto entries = rows(fields, 205, 5);
  tensor(fields, 206, Float32, {entries});
  const auto couplings = offsets(fields, 207, entries);
  const auto &paths = tensor(fields, 208, Int32, {4});
  const auto features = offsets(fields, 209, linear.shape[1]);
  const auto &selected = required_field(fields, 203);
  const auto &indices = required_field(fields, 205);
  const int channels = static_cast<int>(ntypes) * nmax;
  const int angular = (lmax + 1) * (lmax + 1);
  for (int order = 1; order <= 4; ++order) {
    const auto count = index_at(paths, order - 1);
    const int64_t width = combinations[order] - combinations[order - 1];
    const int terms = couplings[order] - couplings[order - 1];
    if ((order <= correlation ? (count <= 0 || !width || !terms) : (count || width || terms)) ||
        features[order] - features[order - 1] != width * count)
      throw std::runtime_error("invalid CDESC ACE feature offsets or path counts");
    for (int i = combinations[order - 1]; i < combinations[order]; ++i) {
      for (int j = 0; j < order; ++j) {
        const auto index = index_at(selected, 4 * i + j);
        if (index < 0 || index >= channels)
          throw std::runtime_error("invalid CDESC ACE channel index");
      }
    }
    for (int i = couplings[order - 1]; i < couplings[order]; ++i) {
      for (int j = 0; j < order; ++j) {
        const auto index = index_at(indices, 5 * i + j);
        if (index < 0 || index >= angular)
          throw std::runtime_error("invalid CDESC ACE angular index");
      }
      const auto path = index_at(indices, 5 * i + 4);
      if (path < 0 || path >= count)
        throw std::runtime_error("invalid CDESC ACE path index");
    }
  }
}

std::vector<int64_t> readout(const Fields &fields, uint32_t dimensions, uint32_t weights,
                             uint64_t descriptor_size)
{
  const auto &field = required_field(fields, dimensions);
  if (field.dtype != Int32 || field.shape.size() != 1 || field.shape[0] < 2)
    throw std::runtime_error("invalid CDESC readout dimensions");
  std::vector<int64_t> dims;
  uint64_t num_weights = 0, num_biases = 0;
  for (size_t i = 0; i < field.shape[0]; ++i) {
    const auto width = index_at(field, i);
    if (width <= 0 || (!i && static_cast<uint64_t>(width) != descriptor_size))
      throw std::runtime_error("invalid CDESC readout width");
    if (i) {
      num_weights += dims.back() * width;
      num_biases += width;
      if (num_weights > MaxIndex || num_biases > MaxIndex)
        throw std::runtime_error("CDESC readout exceeds native index capacity");
    }
    dims.push_back(width);
  }
  if (dims.back() != 1) throw std::runtime_error("CDESC readout must return one scalar");
  tensor(fields, weights, Float32, {num_weights});
  tensor(fields, weights + 1, Float32, {num_biases});
  return dims;
}

std::vector<int64_t> validate_cace(const Fields &fields, uint64_t ntypes)
{
  const auto lmax = scalar_field<int32_t>(fields, 4, Int32);
  const auto raw = scalar_field<int32_t>(fields, 310, Int32);
  const auto radial = scalar_field<int32_t>(fields, 311, Int32);
  const auto angular = scalar_field<int32_t>(fields, 312, Int32);
  if (raw < 1 || raw > 32 || radial < 1 || radial > 32 || lmax < 0 || lmax > 4 ||
      angular < 1 || scalar_field<uint8_t>(fields, 316, UInt8) > 2)
    throw std::runtime_error("unsupported CDESC CACE scalar metadata");
  validate_radial(fields, 313);
  tensor(fields, 300, Float32, {static_cast<uint64_t>(raw)});
  const auto &embedding = required_field(fields, 301);
  if (embedding.dtype != Float32 || embedding.shape.size() != 2 || embedding.shape[0] != ntypes ||
      embedding.shape[1] < 1 || embedding.shape[1] > 4)
    throw std::runtime_error("invalid CDESC CACE embedding");
  const auto channels = embedding.shape[1] * embedding.shape[1];
  tensor(fields, 302, Float32, {channels, static_cast<uint64_t>(lmax + 1),
                               static_cast<uint64_t>(raw), static_cast<uint64_t>(radial)});
  const auto monomials = rows(fields, 303, 3);
  if (monomials < 1 || monomials > 35)
    throw std::runtime_error("invalid CDESC CACE monomial count");
  const auto &exponents = required_field(fields, 303);
  const auto &degrees = tensor(fields, 304, Int32, {monomials});
  for (size_t i = 0; i < monomials; ++i) {
    int degree = 0;
    for (int j = 0; j < 3; ++j) {
      const auto exponent = index_at(exponents, 3 * i + j);
      if (exponent < 0 || exponent > lmax)
        throw std::runtime_error("invalid CDESC CACE Cartesian exponent");
      degree += exponent;
    }
    if (degree > lmax || degree != index_at(degrees, i))
      throw std::runtime_error("invalid CDESC CACE angular degree");
  }
  const auto terms = rows(fields, 305, 4);
  const auto &indices = required_field(fields, 305);
  tensor(fields, 306, Float32, {terms});
  const auto &outputs = tensor(fields, 307, Int32, {terms});
  const auto &orders = tensor(fields, 308, Int32, {terms});
  for (size_t i = 0; i < terms; ++i) {
    const auto order = index_at(orders, i), output = index_at(outputs, i);
    if (order < 2 || order > 4 || output < 1 || output >= angular)
      throw std::runtime_error("invalid CDESC CACE angular term");
    for (int j = 0; j < order; ++j) {
      const auto index = index_at(indices, 4 * i + j);
      if (index < 0 || index >= static_cast<int32_t>(monomials))
        throw std::runtime_error("invalid CDESC CACE term index");
    }
  }
  tensor(fields, 309, Float32, {ntypes});
  return readout(fields, 317, 318, channels * radial * angular);
}

std::vector<int64_t> validate_dpa4c(const Fields &fields, uint64_t ntypes)
{
  // The CUDA kernel specializes all moment and readout widths for Nano.
  constexpr int32_t nano[] = {8, 4, 4, 4, 2};
  const auto &profile = tensor(fields, 500, Int32, {5});
  if (std::memcmp(nano, profile.data.data(), sizeof(nano)) ||
      scalar_field<int32_t>(fields, 4, Int32) != 2 ||
      scalar_field<int32_t>(fields, 501, Int32) != 0 ||
      scalar_field<int32_t>(fields, 520, Int32) != 0)
    throw std::runtime_error("unsupported CDESC DPA4C profile or activation");
  const auto &table = required_field(fields, 503);
  const double step = scalar_field<float>(fields, 502, Float32);
  const double cutoff = scalar_field<float>(fields, 1, Float32);
  if (table.dtype != Float32 || table.shape.size() != 3 || table.shape[0] < 2 ||
      table.shape[1] != 8 || table.shape[2] != 3 || step <= 0 ||
      std::abs((table.shape[0] - 1) * step - cutoff) > 1.e-5 * std::max(1., cutoff))
    throw std::runtime_error("invalid CDESC DPA4C radial table");
  for (uint32_t id : {504u, 505u}) tensor(fields, id, Float32, {ntypes, ntypes, 8});
  tensor(fields, 506, Float32, {ntypes, 8});
  for (uint32_t id : {507u, 508u, 509u}) tensor(fields, id, Float32, {4, 4});
  tensor(fields, 510, Float32, {4, 2});

  const auto &degrees = tensor(fields, 511, Int32, {24});
  const auto &indices = tensor(fields, 512, Int32, {24, 3});
  tensor(fields, 513, Float32, {24});
  for (size_t i = 0; i < 24; ++i) {
    const auto a = index_at(indices, 3 * i);
    const auto b = index_at(indices, 3 * i + 1);
    const auto c = index_at(indices, 3 * i + 2);
    const auto degree = index_at(degrees, i);
    const bool valid_112 = degree == 0 && a >= 0 && a <= c && c < 4 && b >= 0 && b < 2;
    const bool valid_222 = degree == 1 && a >= 0 && a <= b && b <= c && c < 2;
    if (!valid_112 && !valid_222)
      throw std::runtime_error("invalid CDESC DPA4C bispectrum index");
  }
  tensor(fields, 514, Float32, {70});
  const auto &inv_std = tensor(fields, 515, Float32, {70});
  for (size_t i = 0; i < 70; ++i) {
    float value;
    std::memcpy(&value, inv_std.data.data() + i * sizeof(value), sizeof(value));
    if (value <= 0) throw std::runtime_error("invalid CDESC DPA4C calibration");
  }
  tensor(fields, 519, Float32, {ntypes});
  auto dims = readout(fields, 518, 516, 70);
  if (dims != std::vector<int64_t>{70, 96, 96, 96, 1})
    throw std::runtime_error("unsupported CDESC DPA4C readout");
  return dims;
}

std::string parameter_digest(const Fields &fields, uint32_t first, uint32_t last)
{
  const auto &expected = tensor(fields, 10, UInt8, {32});
  std::unique_ptr<EVP_MD_CTX, decltype(&EVP_MD_CTX_free)> ctx(EVP_MD_CTX_new(), EVP_MD_CTX_free);
  if (!ctx || EVP_DigestInit_ex(ctx.get(), EVP_sha256(), nullptr) != 1)
    throw std::runtime_error("cannot initialize CDESC SHA-256");
  const auto update = [&](const void *data, size_t bytes) {
    if (bytes && EVP_DigestUpdate(ctx.get(), data, bytes) != 1)
      throw std::runtime_error("cannot update CDESC SHA-256");
  };
  // The endian marker has already established little-endian storage.
  // Hash the canonical <IBBHQQ> record, extents and data, without padding.
  for (uint32_t id = first; id <= last; ++id) {
    const auto &field = required_field(fields, id);
    const uint8_t rank = static_cast<uint8_t>(field.shape.size());
    const uint16_t reserved = 0;
    const uint64_t sizes[] = {field.data.size(), 0};
    update(&id, sizeof(id));
    update(&field.dtype, sizeof(field.dtype));
    update(&rank, sizeof(rank));
    update(&reserved, sizeof(reserved));
    update(sizes, sizeof(sizes));
    update(field.shape.data(), field.shape.size() * sizeof(uint64_t));
    update(field.data.data(), field.data.size());
  }
  std::array<uint8_t, 32> digest{};
  if (EVP_DigestFinal_ex(ctx.get(), digest.data(), nullptr) != 1 ||
      !std::equal(digest.begin(), digest.end(), expected.data.begin()))
    throw std::runtime_error("CDESC parameter_sha256 mismatch");
  const char hex[] = "0123456789abcdef";
  std::string result;
  for (const auto byte : digest) {
    result += hex[byte >> 4];
    result += hex[byte & 15];
  }
  return result;
}

}  // namespace

CDescFile read_cdesc(const std::string &path)
{
  Reader input(path);
  const auto size = input.remaining;
  char magic[8];
  input.read(magic, sizeof(magic));
  if (std::memcmp(magic, "CDESC\0\0", 8) || input.get<uint32_t>() != 1 ||
      input.get<uint32_t>() != 0x01020304)
    throw std::runtime_error("invalid CDESC magic, version or endian marker");
  CDescFile result;
  result.model_kind = input.get<ModelKind>();
  const auto species = input.get<uint32_t>();
  const auto count = input.get<uint32_t>();
  if (input.get<uint32_t>() != 0 || input.get<uint64_t>() != size || size % 8)
    throw std::runtime_error("invalid CDESC flags or file size");
  // Require the exact v1 schema. Extra fields would escape the parameter hash.
  constexpr uint32_t counts[] = {0, 18, 21, 26, 14, 27};
  if (result.model_kind < NEP || result.model_kind > DPA4C || count != counts[result.model_kind])
    throw std::runtime_error("unsupported CDESC model kind or field count");
  read_species(input, result, species);
  for (uint32_t i = 0; i < count; ++i) read_field(input, result.fields);
  if (input.remaining) throw std::runtime_error("unexpected trailing CDESC data");
  const auto &fields = result.fields;
  if (scalar_field<float>(fields, 1, Float32) <= 0 || scalar_field<float>(fields, 3, Float32) <= 0)
    throw std::runtime_error("invalid CDESC cutoff or average neighbor count");
  scalar_field<float>(fields, 8, Float32);
  tensor(fields, 9, Float32, {species});
  switch (result.model_kind) {
    case NEP:
      validate_nep(fields, species);
      result.parameter_sha256 = parameter_digest(fields, 100, 107);
      break;
    case ACE:
      validate_ace(fields, species);
      result.parameter_sha256 = parameter_digest(fields, 200, 214);
      break;
    case CACE:
      result.readout_dims = validate_cace(fields, species);
      result.parameter_sha256 = parameter_digest(fields, 300, 319);
      break;
    case MTP:
      validate_mtp(fields, species);
      result.parameter_sha256 = parameter_digest(fields, 400, 408);
      break;
    case DPA4C:
      result.readout_dims = validate_dpa4c(fields, species);
      result.parameter_sha256 = parameter_digest(fields, 500, 520);
      break;
  }
  return result;
}

}  // namespace cdesc
}  // namespace curator
