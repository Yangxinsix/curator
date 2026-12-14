#pragma once

#include "curator_cdesc.h"

#include <ATen/core/Tensor.h>

namespace curator::cdesc {

// Immutable, device-resident CDESC weights. The caller owns all geometry,
// selects the CUDA stream, and applies the energy/force calibration.
class DescriptorModel {
 public:
  DescriptorModel(const CDescFile &, const at::Device &);
  size_t bytes() const;

  // All models return local atomic energies and directed edge gradients
  // as their first two outputs. NEP also needs the center of each CSR row.
  std::vector<at::Tensor> evaluate(const at::Tensor &offsets, const at::Tensor &centers,
                                   const at::Tensor &neighbors, const at::Tensor &diff,
                                   const at::Tensor &types, int64_t nlocal,
                                   size_t &temporary_bytes, const at::Tensor &rows = {}) const;

 private:
  struct Linear {
    at::Tensor weight, bias;
  };
  std::vector<at::Tensor> cace(const at::Tensor &, const at::Tensor &, const at::Tensor &,
                              const at::Tensor &, const at::Tensor &, int64_t, size_t &) const;
  const ModelKind kind_;
  const double cutoff_, average_neighbors_;
  double angular_cutoff_ = 0, radial_prefactor_ = 0, cutoff_power_ = 0, table_step_ = 0;
  int64_t l_max_ = 0, n_max_ = 0, correlation_ = 0;
  int64_t num_raw_ = 0, num_radial_ = 0, num_angular_ = 0;
  int64_t readout_activation_ = 0;
  bool q222_ = false, q1111_ = false, typewise_ = false, cosine_ = false;
  std::vector<int64_t> readout_dims_;
  std::vector<at::Tensor> weights_;
  std::vector<Linear> layers_;
};

}  // namespace curator::cdesc
