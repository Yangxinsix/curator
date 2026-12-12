"""Selection streams preserve objectives, raw columns, and seeded prefixes."""
from itertools import islice

import pytest
import torch

from curator.select.kernel import FeatureKernelMatrix, KernelMatrix
from curator.select.select import lcmd_greedy, max_det_greedy, max_dist_greedy
from curator.select.streams import (
    iter_lcmd, iter_maxdet, iter_maxdist, iter_random, iter_rbrp, iter_rpcholesky,
)


class CountingKernel(KernelMatrix):
    def __init__(self, features):
        super().__init__(len(features))
        self.features = features
        self.calls = []

    def get_diag(self):
        return self.features.square().sum(1)

    def get_column(self, index):
        self.calls.append(int(index))
        return self.features @ self.features[index]


def indices(stream, count):
    return [index for index, _ in islice(stream, count)]


@pytest.mark.parametrize("n_train", [0, 1, 3])
@pytest.mark.parametrize("budget", [1, 4, 9])
@pytest.mark.parametrize("stream,legacy", [
    (iter_lcmd, lcmd_greedy), (iter_maxdist, max_dist_greedy),
    (iter_maxdet, max_det_greedy),
])
def test_legacy_sequence_and_one_column_per_point(stream, legacy, n_train, budget):
    x = torch.randn(12, 6, generator=torch.Generator().manual_seed(42), dtype=torch.float64)
    matrix = CountingKernel(x)
    actual = indices(stream(matrix, n_train=n_train), budget)
    expected = legacy(CountingKernel(x), budget, n_train=n_train).tolist()
    assert actual == expected
    assert len(matrix.calls) == len(actual) + n_train
    assert len(set(matrix.calls)) == len(matrix.calls)


@pytest.mark.parametrize("stream,legacy", [(iter_lcmd, lcmd_greedy), (iter_maxdist, max_dist_greedy)])
@pytest.mark.parametrize("n_train", [0, 2])
def test_ties_and_duplicates_preserve_legacy(stream, legacy, n_train):
    x = torch.tensor([[1., 0.], [1., 0.], [-1., 0.], [0., 1.], [0., 0.], [0., 0.]], dtype=torch.float64)
    assert indices(stream(CountingKernel(x), n_train), 6) == legacy(CountingKernel(x), 6, n_train).tolist()


@pytest.mark.parametrize("stream", [iter_lcmd, iter_maxdist])
def test_custom_distance_validation_reuses_column(stream):
    class CheckedKernel(CountingKernel):
        def get_sq_dists(self, index):
            column = self.get_column(index)
            distances = self.get_diag()[index] + self.get_diag() - 2 * column
            if index == 3:
                raise ValueError("custom validation")
            return distances.clamp_min(0)

    matrix = CheckedKernel(torch.arange(4, dtype=torch.float64)[:, None])
    with pytest.raises(ValueError, match="custom validation"):
        next(stream(matrix))
    assert matrix.calls == [3]


@pytest.mark.parametrize("stream,kwargs", [
    (iter_lcmd, {}), (iter_maxdist, {}), (iter_maxdet, {}),
    (iter_random, {"seed": 9}), (iter_rpcholesky, {"seed": 9}),
    (iter_rbrp, {"seed": 9, "block_size": 4}),
])
def test_prefix_reproducibility_unique_indices_and_raw_columns(stream, kwargs):
    x = torch.randn(25, 15, generator=torch.Generator().manual_seed(18), dtype=torch.float64)
    small = list(islice(stream(CountingKernel(x), **kwargs), 3))
    large = list(islice(stream(CountingKernel(x), **kwargs), 11))
    assert [i for i, _ in small] == [i for i, _ in large[:3]]
    assert len({i for i, _ in large}) == len(large)
    for index, column in large:
        torch.testing.assert_close(column, x @ x[index], rtol=0, atol=0)


def test_rbrp_filters_duplicate_rows_and_spans_input():
    x = torch.eye(4, dtype=torch.float64).repeat_interleave(20, dim=0)
    chosen = indices(iter_rbrp(CountingKernel(x), seed=5, block_size=16), 80)
    assert len(chosen) == 4
    assert len(set(index // 20 for index in chosen)) == 4
    reconstructed = x @ torch.linalg.pinv(x[chosen]) @ x[chosen]
    torch.testing.assert_close(reconstructed, x)


def test_rbrp_block_cpqr_is_not_plain_random_sampling():
    # Sampling the whole pool must expose the CPQR-selected largest norm first.
    x = torch.diag(torch.tensor([1., 7., 2., 4.], dtype=torch.float64))
    chosen = indices(iter_rbrp(CountingKernel(x), seed=4, block_size=4), 4)
    assert chosen[0] == 1
    assert sorted(chosen) == list(range(4))


def test_rbrp_mean_model_features_match_concatenated_kernel():
    features = torch.randn(2, 17, 8, generator=torch.Generator().manual_seed(15), dtype=torch.float64)
    matrix = FeatureKernelMatrix(features)
    flattened = features.permute(1, 0, 2).reshape(17, -1) / 2 ** .5
    expected = indices(iter_rbrp(CountingKernel(flattened), seed=2, block_size=3), 9)
    actual = indices(iter_rbrp(matrix, seed=2, block_size=3), 9)
    assert actual == expected


@pytest.mark.parametrize("stream", [iter_rbrp, iter_rpcholesky])
def test_unregularized_streams_condition_on_dependent_training_rows(stream):
    x = torch.tensor([[1., 0.], [0., 1.], [0., 2.], [1., 0.], [1., 0.]], dtype=torch.float64)
    chosen = indices(stream(CountingKernel(x), n_train=2, seed=7), 3)
    assert len(chosen) == 1
    assert chosen[0] in (1, 2)


@pytest.mark.parametrize("stream", [iter_rbrp, iter_rpcholesky])
def test_large_norm_training_point_does_not_hide_independent_pool_direction(stream):
    x = torch.tensor([[1., 0.], [2., 0.], [0., 1e10]], dtype=torch.float64)
    chosen = indices(stream(CountingKernel(x), n_train=1, seed=7), 2)
    assert len(chosen) == 1
    assert chosen[0] in (0, 1)


@pytest.mark.parametrize("stream", [iter_rbrp, iter_rpcholesky])
def test_small_independent_pool_direction_survives_large_pool_direction(stream):
    x = torch.tensor([[1e10, 0., 0.], [0., 1., 0.], [0., 0., 2.]], dtype=torch.float64)
    chosen = indices(stream(CountingKernel(x), seed=7), 3)
    assert sorted(chosen) == [0, 1, 2]


@pytest.mark.parametrize("n_train", [0, 1])
def test_rbrp_rejects_nonmatching_kernel_with_identical_diagonal(n_train):
    class NonlinearKernel(CountingKernel):
        def get_column(self, index):
            return torch.eye(3, dtype=torch.float64)[:, index]

    kernel = NonlinearKernel(torch.ones(3, 1, dtype=torch.float64))
    with pytest.raises(ValueError, match="matching linear kernel"):
        list(iter_rbrp(kernel, n_train=n_train))


def test_regularized_maxdet_can_fill_beyond_rank_without_ridge_in_columns():
    x = torch.ones(7, 2, dtype=torch.float64)
    result = list(iter_maxdet(CountingKernel(x)))
    assert len(result) == 7
    assert len({i for i, _ in result}) == 7
    for _, column in result:
        torch.testing.assert_close(column, torch.full((7,), 2., dtype=torch.float64))
    assert len(list(iter_maxdet(CountingKernel(x), regularization=0))) == 1


@pytest.mark.parametrize("stream", [iter_lcmd, iter_maxdist, iter_maxdet, iter_random, iter_rbrp, iter_rpcholesky])
def test_all_training_returns_empty(stream):
    assert list(stream(CountingKernel(torch.eye(4, dtype=torch.float64)), n_train=4)) == []


@pytest.mark.parametrize("stream", [iter_maxdet, iter_rpcholesky])
def test_cholesky_factor_is_allocated_incrementally(monkeypatch, stream):
    sizes = []
    original = torch.Tensor.new_empty

    def record(self, size, *args, **kwargs):
        sizes.append(size)
        return original(self, size, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "new_empty", record)
    x = torch.randn(1000, 20, generator=torch.Generator().manual_seed(17), dtype=torch.float64)
    matrix = CountingKernel(x)
    assert len(indices(stream(matrix), 4)) == 4
    assert len(matrix.calls) == 4
    assert all(size != (1000, 1000) for size in sizes)
    assert (16, 1000) in sizes
