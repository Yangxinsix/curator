#pragma once

#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace curator {
namespace cdesc {

struct CDescField {
  uint8_t dtype = 0;
  std::vector<uint64_t> shape;
  std::vector<uint8_t> data;
};

using Fields = std::unordered_map<uint32_t, CDescField>;

enum ModelKind : uint32_t { NEP = 1, ACE = 2, CACE = 3, MTP = 4, DPA4C = 5 };

struct CDescFile {
  ModelKind model_kind{};
  std::vector<int64_t> readout_dims;
  std::vector<std::string> species;
  Fields fields;
  std::string parameter_sha256;
};

// Validate the entire native payload before creating device tensors.
CDescFile read_cdesc(const std::string &path);
const CDescField &required_field(const Fields &fields, uint32_t id);

template <class T>
T scalar_field(const Fields &fields, uint32_t id, uint8_t dtype)
{
  const auto &field = required_field(fields, id);
  if (field.dtype != dtype || !field.shape.empty() || field.data.size() != sizeof(T))
    throw std::runtime_error("invalid scalar CDESC field " + std::to_string(id));
  T value;
  std::memcpy(&value, field.data.data(), sizeof(value));
  return value;
}

}  // namespace cdesc
}  // namespace curator
