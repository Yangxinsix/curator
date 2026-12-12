"""Projection residuals against independent pseudoinverse/SVD references."""

import math

import pytest
import torch

from curator.select.kernel import FeatureKernelMatrix, KernelMatrix
from curator.select.residual import ProjectionResidual, evaluate_feature_subset, evaluate_subset


class DenseKernel(KernelMatrix):
    def __init__(self, kernel):
        super().__init__(len(kernel))
        self.kernel = kernel
        self.column_calls = 0

    def get_diag(self):
        return self.kernel.diagonal()

    def get_column(self, index):
        self.column_calls += 1
        return self.kernel[:, index]


def direct_residual(kernel, indices):
    if not indices:
        return kernel.diagonal()
    selected = list(dict.fromkeys(indices))
    approximation = kernel[:, selected] @ torch.linalg.pinv(kernel[selected][:, selected], hermitian=True) @ kernel[selected]
    return (kernel - approximation).diagonal().clamp_min(0)


@pytest.mark.parametrize("kind", ["linear", "gaussian", "ensemble"])
def test_arbitrary_pivots_match_direct_pseudoinverse_at_every_step(kind):
    generator = torch.Generator().manual_seed(52)
    features = torch.randn(2, 9, 5, generator=generator, dtype=torch.float64)
    if kind == "linear":
        kernel = features[0] @ features[0].T
    elif kind == "gaussian":
        kernel = torch.exp(-torch.cdist(features[0], features[0]).square() / 4)
    else:
        kernel = (features @ features.transpose(1, 2)).mean(dim=0)
    evaluator = ProjectionResidual(DenseKernel(kernel), block_size=2)
    selected = []
    previous = 1.0
    for index in [3, 0, 7, 1, 5]:
        selected.append(index)
        result = evaluator.update(index)
        expected = direct_residual(kernel, selected)
        torch.testing.assert_close(evaluator.residuals, expected, atol=2e-12, rtol=2e-12)
        assert result["error"] == pytest.approx(float(expected.sum() / kernel.trace()), abs=1e-12)
        assert result["gain"] == pytest.approx(previous - result["error"], abs=1e-14)
        assert result["error"] <= previous + 1e-14
        previous = result["error"]
    assert evaluator.storage_bytes < (9 * 6 + 2 * 9 + 3) * 8


def test_dependent_or_duplicate_point_does_not_exhaust_unrelated_pool_residual():
    features = torch.tensor([[1., 0.], [2., 0.], [0., 3.], [0., 0.]], dtype=torch.float64)
    matrix = DenseKernel(features @ features.T)
    evaluator = ProjectionResidual(matrix)
    first = evaluator.update(0)
    dependent = evaluator.update(1)
    duplicate = evaluator.update(0)
    assert first["rank"] == dependent["rank"] == duplicate["rank"] == 1
    assert first["error"] == dependent["error"] == duplicate["error"] == pytest.approx(9 / 14)
    assert dependent["gain"] == duplicate["gain"] == 0
    assert evaluator.max_relative_residual == 1
    assert evaluator.update(3)["error"] == dependent["error"]
    assert evaluator.update(2)["error"] == 0
    assert evaluator.selected_indices == [0, 1, 3, 2]
    assert matrix.column_calls == 4


@pytest.mark.parametrize("scale", [1e-200, 1.0, 1e200, 1e307])
def test_kernel_scaling_and_large_finite_trace(scale):
    kernel = torch.tensor([[2., 1., 0.], [1., 3., 0.], [0., 0., 4.]], dtype=torch.float64) * scale
    evaluator = ProjectionResidual(DenseKernel(kernel))
    result = evaluator.update(0)
    assert result["error"] == pytest.approx(6.5 / 9)
    assert result["max_relative_residual"] == 1
    assert evaluator.update(1)["error"] == pytest.approx(4 / 9)


@pytest.mark.parametrize("n_total,n_pool", [(0, None), (5, None), (5, 0)])
def test_empty_or_zero_pool(n_total, n_pool):
    matrix = DenseKernel(torch.zeros(n_total, n_total, dtype=torch.float64))
    evaluator = ProjectionResidual(matrix, n_pool=n_pool)
    assert evaluator.error == evaluator.max_relative_residual == 0
    for index in range(n_total):
        assert evaluator.update(index) == {"error": 0., "gain": 0., "rank": 0, "max_relative_residual": 0.}


def test_conditioning_tail_changes_numerator_but_not_original_pool_denominator():
    features = torch.tensor([[1., 0.], [0., 2.], [10., 0.]], dtype=torch.float64)
    matrix = DenseKernel(features @ features.T)
    evaluator = ProjectionResidual(matrix, n_pool=2)
    assert evaluator.update(2)["error"] == pytest.approx(4 / 5)
    assert evaluator.update(0)["error"] == pytest.approx(4 / 5)
    assert evaluator.update(1)["error"] == 0
    report = evaluate_subset(matrix, [0, 0, 1, 2], n_pool=2, initial_indices=[2])
    assert report["selected_count"] == 2
    assert report["rank"] == 2
    assert report["residual_history"] == pytest.approx([.8, .8, 0])


def test_supplied_kernel_column_reuses_existing_computation():
    matrix = DenseKernel(torch.eye(5, dtype=torch.float64))
    evaluator = ProjectionResidual(matrix, block_size=2)
    evaluator.update(2, matrix.kernel[:, 2])
    assert matrix.column_calls == 0
    assert evaluator.error == pytest.approx(.8)
    assert evaluator.storage_bytes < 5 * 5 * 8


@pytest.mark.parametrize("kwargs", [{"n_pool": -1}, {"n_pool": 4}, {"n_pool": .5}, {"block_size": 0}, {"block_size": 1.5}])
def test_invalid_configuration(kwargs):
    with pytest.raises(ValueError):
        ProjectionResidual(DenseKernel(torch.eye(3)), **kwargs)


@pytest.mark.parametrize("index", [-1, 3, .5, True])
def test_invalid_index(index):
    with pytest.raises(ValueError):
        ProjectionResidual(DenseKernel(torch.eye(3))).update(index)


@pytest.mark.parametrize("value", [-1., math.nan, math.inf])
def test_invalid_diagonal(value):
    kernel = torch.eye(3, dtype=torch.float64)
    kernel[0, 0] = value
    with pytest.raises(ValueError, match="kernel diagonal"):
        ProjectionResidual(DenseKernel(kernel))


@pytest.mark.parametrize("kernel", [torch.tensor([[1., 2.], [2., 1.]]), torch.tensor([[0., 1.], [1., 1.]])])
def test_indefinite_kernel_rejected(kernel):
    with pytest.raises(ValueError, match="not PSD"):
        ProjectionResidual(DenseKernel(kernel)).update(0)


@pytest.mark.parametrize("column", [torch.ones(2), torch.tensor([1., math.nan, 0.]), torch.tensor([2., 0., 0.])])
def test_invalid_supplied_column(column):
    with pytest.raises(ValueError):
        ProjectionResidual(DenseKernel(torch.eye(3))).update(0, column)


@pytest.mark.parametrize("initial", [[], [11]])
@pytest.mark.parametrize("subset", [[], [2], [4, 2, 9], [0, 1, 2, 3, 4, 5]])
def test_whole_feature_subset_matches_incremental_evaluation(initial, subset):
    features = torch.randn(12, 6, generator=torch.Generator().manual_seed(29), dtype=torch.float64)
    expected = evaluate_subset(FeatureKernelMatrix(features[None]), subset, n_pool=10, initial_indices=initial)
    actual = evaluate_feature_subset(features, subset, n_pool=10, initial_indices=initial, row_chunk_size=3)
    for key in ["error", "represented_fraction", "max_relative_residual", "rank", "selected_count"]:
        assert actual[key] == pytest.approx(expected[key], abs=1e-12)
    assert actual["residual_history"] is None


@pytest.mark.parametrize("shape", [(0, 3), (5, 0), (5, 3)])
def test_whole_feature_subset_zero_features(shape):
    features = torch.zeros(shape, dtype=torch.float64)
    report = evaluate_feature_subset(features, [0, 0] if len(features) else [])
    assert report["error"] == 0
    assert report["represented_fraction"] == 1
    assert report["rank"] == 0


def test_whole_feature_subset_handles_dependent_rows_and_is_order_invariant():
    features = torch.tensor([[1., 0.], [2., 0.], [0., 3.]], dtype=torch.float64)
    first = evaluate_feature_subset(features, [0, 1])
    second = evaluate_feature_subset(features, [1, 0, 1])
    assert first == second
    assert first["error"] == pytest.approx(9 / 14)
    assert first["rank"] == 1


def test_float32_kernel_updates_keep_finite_nonnegative_residuals():
    features = torch.tensor([[1., 0., 0.], [1., 2., 0.], [0., 0., 3.], [2., 4., 0.]])
    evaluator = ProjectionResidual(FeatureKernelMatrix(features[None]))
    for index in range(len(features)):
        evaluator.update(index)
    assert evaluator.error < 1e-5
    assert torch.isfinite(evaluator.residuals).all()
    assert (evaluator.residuals >= 0).all()


@pytest.mark.parametrize("features,kwargs", [
    (torch.ones(3), {}), (torch.tensor([[math.nan]]), {}),
    (torch.ones(2, 3), {"row_chunk_size": 0}), (torch.ones(2, 3), {"n_pool": 3}),
])
def test_invalid_whole_feature_inputs(features, kwargs):
    with pytest.raises(ValueError):
        evaluate_feature_subset(features, [], **kwargs)


@pytest.mark.parametrize("delta", [1e-6, 1e-7, 1e-9])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_near_collinear_explicit_features_recover_the_true_span(delta, dtype):
    features = torch.tensor([[1., 0.], [1., delta], [0., 1.]], dtype=dtype)
    evaluator = ProjectionResidual(FeatureKernelMatrix(features[None]))
    evaluator.update(0)
    result = evaluator.update(1)
    expected = evaluate_feature_subset(features, [0, 1])
    assert evaluator.backend == "feature_qr"
    assert result["rank"] == expected["rank"] == 2
    assert result["error"] == pytest.approx(expected["error"], abs=1e-25)
    assert result["error"] < 1e-25


def test_feature_fallback_only_runs_svd_once_then_updates_incrementally(monkeypatch):
    features = torch.tensor([[1., 0., 0.], [1., 1e-7, 0.], [0., 0., 2.], [.5, 1., 2.]], dtype=torch.float64)
    original_features = features.clone()
    calls = []
    original = torch.linalg.svd

    def record(*args, **kwargs):
        calls.append(args[0].shape)
        return original(*args, **kwargs)

    monkeypatch.setattr(torch.linalg, "svd", record)
    evaluator = ProjectionResidual(FeatureKernelMatrix(features[None]))
    for index in [0, 1, 2, 3]:
        evaluator.update(index)
    assert calls == [torch.Size([2, 3])]
    assert evaluator.rank == 3
    assert evaluator.error < 1e-25
    assert evaluator.update(1)["gain"] == 0
    torch.testing.assert_close(features, original_features, rtol=0, atol=0)
    assert evaluator.storage_bytes >= (features.numel() + 3 * features.shape[1]) * 8


def test_float32_rounded_gram_falls_back_to_accurate_feature_evaluation():
    features = torch.randn(20, 3, generator=torch.Generator().manual_seed(14))
    evaluator = ProjectionResidual(FeatureKernelMatrix(features[None]))
    for index in range(len(features)):
        evaluator.update(index)
    assert evaluator.backend == "feature_qr"
    assert evaluator.rank == 3
    assert evaluator.error < 1e-25


def test_offline_linear_kernel_feature_attribute_supports_stable_fallback():
    features = torch.tensor([[1., 0.], [1., 1e-7], [0., 1.]], dtype=torch.float64)
    matrix = DenseKernel(features @ features.T)
    matrix.features = features
    evaluator = ProjectionResidual(matrix)
    evaluator.update(0)
    assert evaluator.update(1)["error"] < 1e-25


def test_feature_fallback_rejects_mismatched_explicit_features():
    features = torch.tensor([[1., 0.], [1., 1e-7], [0., 1.]], dtype=torch.float64)
    matrix = DenseKernel(features @ features.T)
    matrix.features = features.clone()
    matrix.features[2] *= -1
    evaluator = ProjectionResidual(matrix)
    evaluator.update(0)
    with pytest.raises(ValueError, match="do not describe"):
        evaluator.update(1)


def test_exact_dependent_features_do_not_allocate_feature_fallback():
    features = torch.tensor([[1., 0.], [2., 0.], [0., 3.]], dtype=torch.float64)
    evaluator = ProjectionResidual(FeatureKernelMatrix(features[None]))
    evaluator.update(0)
    before = evaluator.storage_bytes
    result = evaluator.update(1)
    assert evaluator.backend == "kernel_cholesky"
    assert evaluator.storage_bytes == before
    assert result["gain"] == 0
    assert result["error"] == pytest.approx(9 / 14)
