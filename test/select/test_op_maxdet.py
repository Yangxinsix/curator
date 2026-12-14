"""Operator selection against independent, explicit feature-space log-determinants."""

import json

import numpy as np
import pytest
import torch

from curator.select.op_maxdet import op_maxdet


def dense_reference(psi, offsets, anchors, count, mean):
    frames = np.split(psi.numpy(), offsets[1:-1])
    operators = [x.T @ x / (len(x) if mean else 1) for x in frames]
    total = 0.01 * np.eye(psi.shape[1])
    for index in anchors:
        total += operators[index]
    remaining = sorted(set(range(len(frames))) - set(anchors))
    indices, gains = [], []
    for _ in range(count):
        base = np.linalg.slogdet(total)[1]
        scores = [np.linalg.slogdet(total + operators[i])[1] - base for i in remaining]
        best = int(np.argmax(scores))
        indices.append(remaining.pop(best))
        gains.append(scores[best])
        total += operators[indices[-1]]
    return indices, gains


@pytest.mark.parametrize("anchors", [[], [16, 2, 7]])
@pytest.mark.parametrize("mean", [False, True])
@pytest.mark.parametrize("lazy", [False, True])
def test_operator_order_and_gains(anchors, mean, lazy):
    rng = np.random.default_rng(384)
    offsets = np.r_[0, rng.integers(1, 12, size=31).cumsum()]
    psi = torch.from_numpy(rng.normal(size=(offsets[-1], 8)))
    original = psi.clone()
    expected, gains = dense_reference(psi, offsets, anchors, 13, mean)
    rows, info = op_maxdet(psi, offsets, anchors=anchors, batch_size=13, mean=mean, lazy=lazy)
    assert torch.equal(psi, original)
    assert rows.device.type == "cpu" and rows.dtype == torch.long
    assert rows.tolist() == expected
    assert info["ridge"] == 0.01
    assert info["evaluated_marginals"] <= sum(31 - len(anchors) - i for i in range(13))
    np.testing.assert_allclose(info["selected_marginal_gains"], gains, rtol=1e-12, atol=1e-12)
    json.dumps(info, allow_nan=False)


@pytest.mark.parametrize("lazy", [False, True])
def test_repeated_frames_and_zero_gain_use_original_ordinals(lazy):
    psi = torch.zeros((19, 3), dtype=torch.float64)
    psi[[9, 15, 17], 0] = 1
    offsets = np.arange(len(psi) + 1)
    rows, info = op_maxdet(psi, offsets, anchors=[15, 1], batch_size=17, lazy=lazy)
    assert rows.tolist() == [9, 17] + [i for i in range(19) if i not in (9, 15, 17, 1)]
    assert info["selected_marginal_gains"][2:] == [0.0] * 15
    empty, diag = op_maxdet(psi, offsets, anchors=rows.tolist(), batch_size=0, lazy=lazy)
    assert empty.numel() == 0 and diag["evaluated_marginals"] == 0


def test_mean_removes_frame_size_weight():
    psi = torch.tensor([[1.0], [0.8]], dtype=torch.float64)
    repeated = torch.repeat_interleave(psi, torch.tensor([1, 3]), dim=0)
    kwargs = dict(anchors=[], batch_size=2)
    expected, original = op_maxdet(psi, np.arange(3), mean=True, **kwargs)
    actual, mean = op_maxdet(repeated, np.array([0, 1, 4]), mean=True, **kwargs)
    counted, _ = op_maxdet(repeated, np.array([0, 1, 4]), **kwargs)
    assert expected.tolist() == actual.tolist() == [0, 1]
    np.testing.assert_allclose(mean["selected_marginal_gains"], original["selected_marginal_gains"])
    assert counted.tolist() == [1, 0]


def test_lazy_recomputes_only_competitive_frames():
    psi = torch.diag(torch.arange(48, 0, -1, dtype=torch.float64))
    offsets = np.arange(len(psi) + 1)
    kwargs = dict(anchors=[], batch_size=10)
    first, lazy = op_maxdet(psi, offsets, **kwargs)
    second, full = op_maxdet(psi, offsets, lazy=False, **kwargs)
    assert torch.equal(first, second)
    assert lazy["evaluated_marginals"] < full["evaluated_marginals"]


@pytest.mark.parametrize("mean", [True, False])
def test_large_frame_uses_dual_determinant(mean, monkeypatch):
    offsets = np.array([0, 1700, 1702, 1708])
    psi = torch.from_numpy(np.random.default_rng(23).normal(size=(offsets[-1], 4)))
    expected, gains = dense_reference(psi, offsets, [], 3, mean)
    original = torch.linalg.cholesky_ex

    def check_size(matrix):
        assert matrix.shape[-1] <= 6
        return original(matrix)

    monkeypatch.setattr(torch.linalg, "cholesky_ex", check_size)
    actual, info = op_maxdet(psi, offsets, anchors=[], batch_size=3, mean=mean)
    assert actual.tolist() == expected
    np.testing.assert_allclose(info["selected_marginal_gains"], gains, atol=1e-12)
