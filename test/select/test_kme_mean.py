"""Check first-order selectors against explicit small frame tables."""
import json

import numpy as np
import pytest
import torch

from curator.select.kme_mean import select_mean


def _reference(means, method, anchors, batch_size):
    chosen = list(anchors)
    gains = []
    for _ in range(batch_size):
        remaining = np.setdiff1d(np.arange(len(means)), chosen)
        rows = means[remaining]
        selected = means[chosen]
        if method == "k1_mean_maxdet":
            matrix = 0.01 * np.eye(means.shape[1]) + selected.T @ selected
            base = np.linalg.slogdet(matrix)[1]
            scores = [np.linalg.slogdet(matrix + np.outer(x, x))[1] - base for x in rows]
        elif chosen:
            distances = np.square(rows[:, None] - selected[None, :]).sum(axis=2)
            nearest = distances.min(axis=1)
            owners = distances.argmin(axis=1)
            sums = np.bincount(owners, weights=nearest)
            scores = np.where(sums[owners] == sums.max(), nearest, -np.inf)
        else:
            scores = np.square(rows).sum(axis=1)
        best = np.argmax(scores)
        chosen.append(remaining[best])
        gains.append(scores[best])
    return chosen[len(anchors):], gains


@pytest.mark.parametrize("method", ["k1_mean_maxdet", "k1_mean_lcmd"])
@pytest.mark.parametrize("anchors", [[], [8, 1, 12]])
def test_mean_order_scores_and_replication(method, anchors, monkeypatch):
    rng = np.random.default_rng(836)
    sizes = rng.integers(1, 8, size=22)
    frames = [rng.normal(size=(n, 5)) for n in sizes]
    means = np.stack([frame.mean(0) for frame in frames])
    expected, scores = _reference(means, method, anchors, 13)
    for copies in (1, 3):
        if copies > 1:
            monkeypatch.delattr(torch, "segment_reduce", raising=False)
        psi = torch.from_numpy(np.concatenate([np.tile(frame, (copies, 1)) for frame in frames]))
        original = psi.clone()
        offsets = np.r_[0, sizes.cumsum() * copies]
        indices, info = select_mean(psi, offsets, method=method, anchors=anchors, batch_size=13)
        assert indices.tolist() == expected
        assert indices.dtype == torch.long and indices.device.type == "cpu"
        assert torch.equal(psi, original)
        assert info["method"] == method and info["atomic_reduction"] == "mean"
        np.testing.assert_allclose(info["selected_scores"], scores, atol=1e-11, rtol=1e-11)
        if method == "k1_mean_maxdet":
            assert info["ridge"] == 0.01
            assert info["selected_scores"] == info["selected_marginal_gains"]
        json.dumps(info, allow_nan=False)


@pytest.mark.parametrize("method", ["k1_mean_maxdet", "k1_mean_lcmd"])
def test_zero_means_exhaust_pool_in_original_order(method):
    psi = torch.tensor([[1., 2.], [-1., -2.]], dtype=torch.float64).repeat(7, 1)
    indices, info = select_mean(psi, np.arange(0, 15, 2), method=method,
                                anchors=[4, 2], batch_size=5)
    assert indices.tolist() == [0, 1, 3, 5, 6]
    assert info["selected_scores"] == [0.] * 5


def test_lcmd_first_pick_preserves_norm_rounding_on_near_unit_vectors():
    # The second squared dot product is 1 + eps, but both FP64 norms are 1.
    psi = torch.tensor([[1., 0.], [1., 2.0 ** -26]], dtype=torch.float64)
    indices, _ = select_mean(psi, np.arange(3), method="k1_mean_lcmd",
                             anchors=[], batch_size=1)
    assert indices.tolist() == [0]
