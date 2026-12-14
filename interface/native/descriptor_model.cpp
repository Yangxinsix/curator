// Keep model dispatch independent of Kokkos neighbor storage and force scatter.
// The same CUDA entry points back PyTorch training and LAMMPS deployment.
#include "descriptor_model.h"

#include "ace/ace_cuda.h"
#include "cace/cace_cuda.h"
#include "dpa4c/dpa4c_cuda.h"
#include "mtp/mtp_cuda.h"
#include "nep/nep_cuda.h"

#include <ATen/ATen.h>

namespace curator::cdesc {
using at::Tensor;
using Tensors = std::vector<Tensor>;

DescriptorModel::DescriptorModel(const CDescFile &file, const at::Device &device) :
    kind_(file.model_kind),
    cutoff_(scalar_field<float>(file.fields, 1, 1)),
    average_neighbors_(scalar_field<float>(file.fields, 3, 1)),
    readout_dims_(file.readout_dims)
{
  // The host reader validated dtype, byte count and every packed index.
  const auto &fields = file.fields;
  auto load = [&](uint32_t first, uint32_t last) {
    for (uint32_t id = first; id <= last; ++id) {
      const auto &field = required_field(fields, id);
      const std::vector<int64_t> shape(field.shape.begin(), field.shape.end());
      const auto dtype = field.dtype == 1 ? at::kFloat : at::kInt;
      auto host = at::empty(shape, at::TensorOptions().dtype(dtype));
      if (!field.data.empty()) std::memcpy(host.data_ptr(), field.data.data(), field.data.size());
      weights_.push_back(host.to(device, dtype == at::kInt ? at::kLong : dtype));
    }
  };
  auto radial = [&](uint32_t first) {
    radial_prefactor_ = scalar_field<float>(fields, first, 1);
    cutoff_power_ = scalar_field<float>(fields, first + 1, 1);
    cosine_ = scalar_field<uint8_t>(fields, first + 2, 3);
  };
  if (kind_ != MTP) l_max_ = scalar_field<int32_t>(fields, 4, 2);
  switch (kind_) {
    case NEP:
      angular_cutoff_ = scalar_field<float>(fields, 2, 1);
      q222_ = scalar_field<uint8_t>(fields, 5, 3);
      q1111_ = scalar_field<uint8_t>(fields, 6, 3);
      typewise_ = scalar_field<uint8_t>(fields, 7, 3);
      load(100, 107);
      weights_[6] = weights_[6].reshape({1});
      break;
    case ACE:
      n_max_ = scalar_field<int32_t>(fields, 210, 2);
      correlation_ = scalar_field<int32_t>(fields, 211, 2);
      radial(212);
      load(200, 209);
      break;
    case CACE: {
      num_raw_ = scalar_field<int32_t>(fields, 310, 2);
      num_radial_ = scalar_field<int32_t>(fields, 311, 2);
      num_angular_ = scalar_field<int32_t>(fields, 312, 2);
      radial(313);
      readout_activation_ = scalar_field<uint8_t>(fields, 316, 3);
      load(300, 309);
      load(318, 319);
      // Pre-slice the flattened scalar readout once. Curator linear layers
      // store [input,output], with identity activation at the final layer.
      int64_t weight = 0, bias = 0;
      for (size_t i = 1; i < readout_dims_.size(); ++i) {
        const int64_t in = readout_dims_[i - 1], out = readout_dims_[i];
        layers_.push_back({weights_[10].narrow(0, weight, in * out).view({in, out}),
                           weights_[11].narrow(0, bias, out)});
        weight += in * out;
        bias += out;
      }
      break;
    }
    case MTP:
      n_max_ = scalar_field<int32_t>(fields, 405, 2);
      radial(406);
      load(400, 404);
      break;
    case DPA4C:
      table_step_ = scalar_field<float>(fields, 502, 1);
      readout_activation_ = scalar_field<int32_t>(fields, 520, 2);
      load(503, 517);
      load(519, 519);
      break;
  }
}

size_t DescriptorModel::bytes() const
{
  size_t total = 0;
  for (const auto &weight : weights_) total += weight.nbytes();
  return total;
}

Tensors DescriptorModel::evaluate(const Tensor &offsets, const Tensor &centers,
                                  const Tensor &neighbors, const Tensor &diff,
                                  const Tensor &types, int64_t nlocal,
                                  size_t &temporary_bytes, const Tensor &rows) const
{
  const auto &w = weights_;
  switch (kind_) {
    case NEP:
      return nep_forward_cuda(offsets, rows, centers, neighbors, diff, types,
                              w[0], w[1], w[2], w[3], w[4], w[5], w[6], w[7], nlocal,
                              cutoff_, angular_cutoff_, average_neighbors_, l_max_,
                              q222_, q1111_, typewise_, true);
    case MTP:
      return mtp_forward_cuda(offsets, centers, neighbors, diff, types, w[0], w[1], w[2],
                              w[3], w[4], nlocal, cutoff_, radial_prefactor_, cutoff_power_,
                              average_neighbors_, n_max_, cosine_, {}, true, true, &temporary_bytes);
    case ACE:
      return ace_forward_cuda(offsets, centers, neighbors, diff, types, w[0], w[1], w[2],
                              w[3], w[4], w[5], w[6], w[7], w[8], w[9], nlocal,
                              cutoff_, radial_prefactor_, cutoff_power_, average_neighbors_,
                              n_max_, l_max_, correlation_, cosine_, false);
    case CACE:
      return cace(offsets, centers, neighbors, diff, types, nlocal, temporary_bytes);
    case DPA4C:
      return dpa4c_forward_cuda(offsets, centers, neighbors, diff, types, w[0], w[1], w[2],
                                w[3], w[4], w[5], w[6], w[7], w[8], w[9], w[10], w[11],
                                w[12], w[13], w[14], w[15], nlocal, cutoff_, table_step_,
                                readout_dims_, readout_activation_, false);
  }
  throw std::runtime_error("Unsupported CDESC model kind");
}

Tensors DescriptorModel::cace(const Tensor &offsets, const Tensor &centers, const Tensor &neighbors,
                              const Tensor &diff, const Tensor &types, int64_t nlocal,
                              size_t &temporary_bytes) const
{
  const auto &w = weights_;
  const auto features = cace_descriptor_cuda(
      offsets, centers, neighbors, diff, types, w[0], w[1], w[2], w[3], w[4], w[5], w[6],
      w[7], w[8], nlocal, cutoff_, radial_prefactor_, cutoff_power_, average_neighbors_,
      num_raw_, num_radial_, l_max_, num_angular_, cosine_);
  temporary_bytes = features[0].nbytes() + features[1].nbytes();
  auto activation = features[0];
  Tensors saved;
  saved.reserve(layers_.size() - 1);
  for (size_t i = 0; i < layers_.size(); ++i) {
    const auto &layer = layers_[i];
    activation = at::addmm(layer.bias, activation, layer.weight);
    if (i + 1 == layers_.size() || !readout_activation_) continue;
    if (readout_activation_ == 2) activation = at::tanh(activation);
    saved.push_back(activation);  // SiLU uses its input, tanh its output.
    temporary_bytes += activation.nbytes();
    if (readout_activation_ == 1) activation = at::silu(activation);
  }
  const auto energy = activation.squeeze(-1) + w[9].index_select(0, types.narrow(0, 0, nlocal));
  auto adjoint = at::ones_like(activation);
  for (size_t i = layers_.size(); i-- > 0;) {
    adjoint = at::mm(adjoint, layers_[i].weight.t());
    if (i && readout_activation_ == 1) adjoint = at::silu_backward(adjoint, saved[i - 1]);
    if (i && readout_activation_ == 2) adjoint = at::tanh_backward(adjoint, saved[i - 1]);
  }
  temporary_bytes += adjoint.nbytes();
  const auto geometry = cace_geometry_backward_cuda(
      offsets, centers, neighbors, diff, types, w[0], w[1], w[2], w[3], w[4], w[5], w[6],
      w[7], w[8], nlocal, cutoff_, radial_prefactor_, cutoff_power_, average_neighbors_,
      num_raw_, num_radial_, l_max_, num_angular_, cosine_, features[1], adjoint.contiguous(), false);
  return {energy, geometry[0]};
}

}  // namespace curator::cdesc
