#pragma once

#include <ATen/core/Tensor.h>
#include <vector>

// Torch and LAMMPS both provide validated int64 CSR rows grouped by center.
// Any overallocated edge slots at or after row_ptr[num_local] are inactive.
std::vector<at::Tensor> dpa4c_forward_cuda(
    const at::Tensor& row_ptr,
    const at::Tensor& centers,
    const at::Tensor& neighbors,
    const at::Tensor& edge_diff,
    const at::Tensor& atom_types,
    const at::Tensor& radial_table,
    const at::Tensor& pair_scale,
    const at::Tensor& pair_shift,
    const at::Tensor& type_embedding,
    const at::Tensor& alignment_1,
    const at::Tensor& alignment_2,
    const at::Tensor& projection_1,
    const at::Tensor& projection_2,
    const at::Tensor& bispectrum_degrees,
    const at::Tensor& bispectrum_indices,
    const at::Tensor& bispectrum_scale,
    const at::Tensor& calibration_mean,
    const at::Tensor& calibration_inv_std,
    const at::Tensor& readout_weights,
    const at::Tensor& readout_biases,
    const at::Tensor& atomic_bias,
    int64_t num_local,
    double cutoff,
    double table_step,
    const std::vector<int64_t>& readout_dims,
    int64_t readout_activation,
    bool compute_atomic_forces);
