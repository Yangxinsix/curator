#pragma once
#include <ATen/core/Tensor.h>
#include <vector>

std::vector<at::Tensor> nep_evaluate_cuda(
    const at::Tensor& row_ptr, const at::Tensor& centers, const at::Tensor& neighbors,
    const at::Tensor& diff, const at::Tensor& types, const std::vector<at::Tensor>& weights,
    int64_t num_local, double cutoff, double angular_cutoff, double average_neighbors,
    int64_t degree, bool q222, bool q1111, bool typewise,
    const std::vector<at::Tensor>& upstream, bool need_edge);

std::vector<at::Tensor> nep_forward_cuda(
    const at::Tensor& offsets, const at::Tensor& rows, const at::Tensor& centers, const at::Tensor& neighbors,
    const at::Tensor& diff, const at::Tensor& types, const at::Tensor& radial, const at::Tensor& angular,
    const at::Tensor& hidden, const at::Tensor& bias, const at::Tensor& type_bias, const at::Tensor& output,
    const at::Tensor& atomic_bias, const at::Tensor& q, int64_t num_local, double cutoff,
    double angular_cutoff, double average_neighbors, int64_t degree, bool q222,
    bool q1111, bool typewise, bool mliap_edge_force_only);
