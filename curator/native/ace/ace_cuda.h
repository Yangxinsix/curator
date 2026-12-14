#pragma once
#include <ATen/core/Tensor.h>
#include <vector>

// Rows may refer to fewer valid edges than the allocated buffer capacity.
// LAMMPS consumes dE/d(edge_diff) and scatters forces and virials itself.
std::vector<at::Tensor> ace_forward_cuda(
    const at::Tensor& row_ptr,
    const at::Tensor& centers,
    const at::Tensor& neighbors,
    const at::Tensor& edge_diff,
    const at::Tensor& atom_types,
    const at::Tensor& radial_weights,
    const at::Tensor& linear_coefficients,
    const at::Tensor& atomic_bias,
    const at::Tensor& channel_combinations,
    const at::Tensor& combination_offsets,
    const at::Tensor& coupling_indices,
    const at::Tensor& coupling_values,
    const at::Tensor& coupling_offsets,
    const at::Tensor& path_counts,
    const at::Tensor& feature_offsets,
    int64_t num_local,
    double cutoff,
    double radial_prefactor,
    double cutoff_power,
    double average_neighbors,
    int64_t n_max,
    int64_t l_max,
    int64_t correlation,
    bool cosine_cutoff,
    bool compute_atomic_forces = true);

std::vector<at::Tensor> ace_energy_backward_cuda(
    const at::Tensor& atom_types,
    const at::Tensor& invariants,
    const at::Tensor& grad_atomic_energy,
    const at::Tensor& linear_coefficients,
    const at::Tensor& atomic_bias);
