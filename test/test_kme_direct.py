"""Landmark coordinates, index mapping and independent probes for DIRECT."""
import json

import numpy as np
import pytest
import torch

from curator.select import kme_direct
from curator.select.kernel import FeatureKernelMatrix, KernelMatrix

pytest.importorskip("scipy")
pytest.importorskip("threadpoolctl")


@pytest.mark.parametrize("count", [5, 11])
def test_symmetric_projection_and_probe_against_feature_svd(monkeypatch, count):
    # Fewer and more landmarks than the true feature rank.
    x = np.random.default_rng(22).normal(size=(29, 8))
    kernel = FeatureKernelMatrix(torch.from_numpy(x).unsqueeze(0))
    first, second = np.random.SeedSequence(712).spawn(2)
    landmarks = np.sort(np.random.default_rng(first).choice(len(x), count, replace=False))
    probe = np.sort(np.random.default_rng(second).choice(len(x), 13, replace=False))
    anchors = [int(landmarks[2]), int(landmarks[0])]
    candidates = np.delete(np.arange(len(x)), anchors)
    u, _, vh = np.linalg.svd(x[landmarks], full_matrices=False)
    expected = x @ vh.T @ u.T

    def check_coordinates(matrix, *, batch_size, random_state, stable_center_ties):
        assert stable_center_ties
        assert (batch_size, random_state) == (3, 712)
        np.testing.assert_allclose(matrix.mat[0].numpy(), expected[candidates], atol=1e-12)
        return torch.tensor([4, 2, 7])

    monkeypatch.setattr(kme_direct, "direct_birch", check_coordinates)
    rows, info = kme_direct.select_direct(
        kernel, anchors=anchors, batch_size=3, seed=712, landmark_count=count, probe_count=13,
    )
    assert rows.tolist() == candidates[[4, 2, 7]].tolist()
    assert rows.device.type == "cpu" and rows.dtype == torch.long
    assert info["frame_landmarks"] == landmarks.tolist()
    assert info["probe_frames"] == probe.tolist()
    assert info["numerical_rank"] == min(count, 8)
    exact = x[probe] @ x[probe].T
    approx = expected[probe] @ expected[probe].T
    error = np.linalg.norm(exact - approx) / np.linalg.norm(exact)
    assert info["relative_nystrom_probe_frobenius_error"] == pytest.approx(error, abs=1e-12)
    json.dumps(info, allow_nan=False)


def test_native_direct_excludes_anchors_and_is_independent_of_probe_size():
    pytest.importorskip("sklearn")
    generator = torch.Generator().manual_seed(8)
    kernel = FeatureKernelMatrix(torch.randn(1, 34, 15, dtype=torch.float64, generator=generator))
    kwargs = dict(anchors=[12, 3, 8], batch_size=6, seed=16, landmark_count=10)
    selected, info = kme_direct.select_direct(kernel, probe_count=13, **kwargs)
    again, replay = kme_direct.select_direct(kernel, **kwargs)
    assert selected.tolist() == again.tolist()
    assert selected.unique().numel() == 6
    assert not set(selected.tolist()).intersection(kwargs["anchors"])
    assert info["frame_landmarks"] == replay["frame_landmarks"]
    assert replay["probe_frames"] == list(range(34))


def test_default_sampling_reuses_landmarks_and_limits_extra_work_to_probe_rows(monkeypatch):
    class Identity(KernelMatrix):
        def __init__(self):
            super().__init__(1024)
            self.full, self.partial = [], []

        def get_column(self, i):
            self.full.append(i)
            column = torch.zeros(self.num_columns, dtype=torch.float64)
            column[i] = 1
            return column

        def get_column_rows(self, i, rows):
            self.partial.append(i)
            assert len(rows) == 256
            return torch.from_numpy((rows == i).astype(np.float64))

    kernel = Identity()
    monkeypatch.setattr(kme_direct, "direct_birch", lambda *a, **kw: torch.tensor([0]))
    selected, info = kme_direct.select_direct(kernel, anchors=[0], batch_size=1, seed=7)
    assert selected.tolist() == [1]
    assert len(kernel.full) == 512
    assert kernel.full == info["frame_landmarks"]
    assert kernel.partial == sorted(set(info["probe_frames"]) - set(kernel.full))


def test_rejects_empty_landmark_spectrum():
    zeros = FeatureKernelMatrix(torch.zeros(1, 4, 3, dtype=torch.float64))
    with pytest.raises(ArithmeticError, match="eigenspectrum"):
        kme_direct.select_direct(zeros, anchors=[], batch_size=2, seed=3)


@pytest.mark.parametrize("result", [[0], [0, 0]])
def test_rejects_short_or_repeated_results(monkeypatch, result):
    kernel = FeatureKernelMatrix(torch.eye(4, dtype=torch.float64).unsqueeze(0))
    monkeypatch.setattr(kme_direct, "direct_birch", lambda *a, **kw: torch.tensor(result))
    with pytest.raises(RuntimeError, match="distinct"):
        kme_direct.select_direct(kernel, anchors=[], batch_size=2, seed=3)


def test_exact_midpoint_uses_pool_order_only_when_requested(monkeypatch):
    PCA = pytest.importorskip("sklearn.decomposition").PCA

    def two_members(self, features):
        # Both distances equal 0.1 mathematically. In FP64 the second one
        # rounds down, so ordinary argsort would pick the second frame.
        self.explained_variance_ = np.array([2.0])
        self.explained_variance_ratio_ = np.array([1.0])
        return np.array([[0.1], [0.3]])

    monkeypatch.setattr(PCA, "fit_transform", two_members)
    matrix = FeatureKernelMatrix(torch.eye(2, dtype=torch.float64).unsqueeze(0))
    assert kme_direct.direct_birch(matrix, batch_size=1).tolist() == [1]
    assert kme_direct.direct_birch(matrix, batch_size=1, stable_center_ties=True).tolist() == [0]
