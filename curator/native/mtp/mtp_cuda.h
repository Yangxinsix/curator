#pragma once
#include <ATen/core/Tensor.h>
#include <cstddef>
#include <vector>

std::vector<at::Tensor> mtp_forward_cuda(
    const at::Tensor& row_ptr,
    const at::Tensor& centers,
    const at::Tensor& neighbors,
    const at::Tensor& edge_diff,
    const at::Tensor& atom_types,
    const at::Tensor& radial_weights,
    const at::Tensor& linear_coefficients,
    const at::Tensor& atomic_bias,
    const at::Tensor& families,
    const at::Tensor& basis_indices,
    int64_t num_local,
    double cutoff,
    double radial_prefactor,
    double cutoff_power,
    double average_neighbors,
    int64_t n_max,
    bool cosine_cutoff,
    const std::vector<at::Tensor>& upstream,
    bool need_edge, bool edge_only = false,
    std::size_t* temporary_bytes = nullptr);

std::vector<at::Tensor> mtp_energy_backward_cuda(
    const at::Tensor& atom_types,
    const at::Tensor& invariants,
    const at::Tensor& grad_atomic_energy,
    const at::Tensor& linear_coefficients,
    const at::Tensor& atomic_bias);
