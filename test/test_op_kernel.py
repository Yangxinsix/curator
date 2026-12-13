"""CPU checks against small dense, explicitly vectorized second moments."""

import json

import numpy as np
import pytest
import torch

from curator.select.kernel import FeatureKernelMatrix
from curator.select.op_kernel import OpCountKernel, select_frame_kernel


def _pool(sizes, seed=12, width=4):
    rng = np.random.default_rng(seed)
    offsets = np.r_[0, np.cumsum(sizes)]
    psi = rng.normal(size=(offsets[-1], width))
    psi /= np.linalg.norm(psi, axis=1, keepdims=True)
    frames = np.split(psi, offsets[1:-1])
    vectors = np.stack([(x.T @ x).ravel() for x in frames])
    return torch.from_numpy(psi), offsets, vectors @ vectors.T


@pytest.mark.parametrize("tile", [1, 4, 8192])
def test_columns_distances_and_noncontiguous_probe(tile):
    psi, offsets, dense = _pool([1, 4, 2, 4, 9, 3, 1])
    kernel = OpCountKernel(psi.requires_grad_(), offsets, device="cpu", atom_tile=tile)
    rows = np.array([4, 3, 1, 3, 6])
    assert kernel.get_number_of_columns() == len(dense)
    assert kernel.get_diag().dtype == torch.float64
    np.testing.assert_allclose(kernel.get_diag(), dense.diagonal())
    for i in range(len(dense)):
        column = kernel.get_column(i)
        assert not column.requires_grad
        np.testing.assert_allclose(column, dense[:, i], atol=1e-14)
        distances = dense.diagonal() + dense[i, i] - 2 * dense[:, i]
        np.testing.assert_allclose(kernel.get_sq_dists(i), distances, atol=1e-13)
        np.testing.assert_allclose(kernel.get_column_rows(i, rows), dense[rows, i], atol=1e-14)


def test_segment_reduce_fallback_and_duplicated_atoms(monkeypatch):
    monkeypatch.delattr(torch, "segment_reduce", raising=False)
    atoms = torch.eye(2, dtype=torch.float64)
    psi = torch.cat((atoms, atoms, atoms))
    kernel = OpCountKernel(psi, [0, 2, 6])
    assert kernel.get_diag().tolist() == [2, 8]
    assert kernel.get_column(0).tolist() == [2, 4]
    assert kernel.get_column(1).tolist() == [4, 8]


def test_kernel_checks_inputs():
    psi = torch.eye(3, dtype=torch.float64)
    for offsets in ([], [0, 1, 1, 3], [1, 3], [0, 2], [0.0, 3.0], [[0, 3]]):
        with pytest.raises(ValueError, match="offsets"):
            OpCountKernel(psi, offsets)
    with pytest.raises(ValueError, match="FP64"):
        OpCountKernel(psi.float(), [0, 3])
    with pytest.raises(ValueError, match="atom_tile"):
        OpCountKernel(psi, [0, 3], atom_tile=0)
    kernel = OpCountKernel(psi, [0, 3])
    with pytest.raises(IndexError):
        kernel.get_column(-1)
    with pytest.raises(ValueError, match="rows"):
        kernel.get_column_rows(0, [0, 1])
    with pytest.raises(ValueError, match="Nonfinite"):
        OpCountKernel(psi * float("nan"), [0, 3])


def _dense_selection(gram, method, anchors, batch_size):
    """Re-evaluate each objective from scratch on every remaining candidate."""
    selected = list(anchors)
    scores = []
    diagonal = gram.diagonal()
    distances = diagonal[:, None] + diagonal[None, :] - 2 * gram
    regularized = np.eye(len(gram)) + gram / (0.01 * np.median(diagonal))

    def logdet(indices):
        return np.linalg.slogdet(regularized[np.ix_(indices, indices)])[1]

    for _ in range(batch_size):
        remaining = [i for i in range(len(gram)) if i not in selected]
        if method == "kernel_maxdet":
            values = np.array([logdet(selected + [i]) - logdet(selected) for i in remaining])
        elif not selected:
            values = diagonal[remaining]
        else:
            d = distances[np.ix_(remaining, selected)]
            values = d.min(axis=1)
            if method == "lcmd":
                nearest = d.argmin(axis=1)
                masses = np.bincount(nearest, weights=values)
                values[masses[nearest] < masses.max()] = -np.inf
        winner = values.argmax()
        selected.append(remaining[winner])
        scores.append(values[winner])
    return selected[len(anchors):], scores


@pytest.mark.parametrize("method", ["lcmd", "fps", "kernel_maxdet"])
@pytest.mark.parametrize("anchors", [[], [9, 0, 6]])
def test_original_indices_and_scores_against_dense_objectives(method, anchors):
    psi, offsets, dense = _pool([1, 3, 2, 9, 5, 1, 2, 12, 3, 8, 11, 6])
    expected, scores = _dense_selection(dense, method, anchors, 7)
    for tile in (2, 8192):
        indices, info = select_frame_kernel(
            OpCountKernel(psi, offsets, atom_tile=tile), method=method, anchors=anchors, batch_size=7
        )
        assert indices.dtype == torch.long and indices.device.type == "cpu"
        assert indices.tolist() == expected
        np.testing.assert_allclose(info["selected_scores"], scores, atol=1e-12)
        if method == "kernel_maxdet":
            assert info["lambda_K"] == pytest.approx(0.01 * np.median(dense.diagonal()))
        json.dumps(info, allow_nan=False)


def test_kernel_maxdet_median_ridge_changes_fifth_pick():
    from curator.select.select import max_det_greedy

    psi, offsets, dense = _pool([1, 3, 2, 9, 5, 1, 2, 12], seed=33, width=3)
    kernel = OpCountKernel(psi, offsets)
    indices, info = select_frame_kernel(kernel, method="kernel_maxdet", anchors=[], batch_size=5)
    assert info["median_pool_diagonal"] == pytest.approx(np.median(dense.diagonal()))
    assert indices.tolist() == [7, 3, 4, 2, 6]
    assert max_det_greedy(kernel, 5, regularization=0.01).tolist() == [7, 3, 4, 2, 1]
    assert max_det_greedy(kernel, 5, absolute_ridge=info["lambda_K"]).tolist() == indices.tolist()
    with pytest.raises(ValueError, match="absolute_ridge"):
        max_det_greedy(kernel, 2, absolute_ridge=-1.0)


@pytest.mark.parametrize("scale", [1e77, 5e-78])
def test_kernel_maxdet_avoids_mean_and_reciprocal_overflow(scale):
    kernel = OpCountKernel(scale * torch.eye(2, dtype=torch.float64), [0, 1, 2])
    indices, info = select_frame_kernel(kernel, method="kernel_maxdet", anchors=[], batch_size=2)
    assert indices.tolist() == [0, 1]
    np.testing.assert_allclose(info["selected_scores"], np.log(101), atol=1e-11)


@pytest.mark.parametrize("method", ["lcmd", "fps", "kernel_maxdet"])
def test_duplicate_frames_empty_clusters_and_exact_exhaustion(method):
    kernel = OpCountKernel(torch.ones(6, 1, dtype=torch.float64), np.arange(7))
    indices, info = select_frame_kernel(kernel, method=method, anchors=[4, 1], batch_size=4)
    assert indices.tolist() == [0, 2, 3, 5]
    if method != "kernel_maxdet":
        assert info["selected_scores"] == [0.0] * 4
    empty, info = select_frame_kernel(kernel, method=method, anchors=list(range(6)), batch_size=0)
    assert empty.numel() == 0 and info["selected_scores"] == []


def test_lcmd_respects_given_anchor_order_for_equidistant_points():
    features = torch.tensor([6, 2, -1, 0, 4], dtype=torch.float64).reshape(1, -1, 1)
    kernel = FeatureKernelMatrix(features)
    # 2 is equidistant to anchors 0 and 4. Its owner changes the winning cluster.
    for anchors, expected in [([3, 4], 1), ([4, 3], 0)]:
        indices, info = select_frame_kernel(kernel, method="lcmd", anchors=anchors, batch_size=1)
        assert indices.tolist() == [expected]
        assert info["selected_scores"] == [4.0]


def test_reject_invalid_budgets_anchors_and_zero_median():
    kernel = OpCountKernel(torch.zeros(3, 2, dtype=torch.float64), np.arange(4))
    for anchors, batch_size in [([2], 3), ([], -1), ([0, 0], 1), ([3], 0), ([-1], 1)]:
        with pytest.raises(ValueError):
            select_frame_kernel(kernel, method="fps", anchors=anchors, batch_size=batch_size)
    with pytest.raises(ValueError, match="median"):
        select_frame_kernel(kernel, method="kernel_maxdet", anchors=[], batch_size=1)
