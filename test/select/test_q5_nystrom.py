"""Reference checks for the global five-scale atomic Nyström map."""

import hashlib
import json
from unittest.mock import patch

import numpy as np
import pytest
import torch

from curator.layer.feature import q5
from curator.layer.feature.q5 import Q5NystromMap


def _factors(n=17):
    rng = torch.Generator().manual_seed(768)
    return [
        (torch.randn(n, p, generator=rng, dtype=torch.float64),
         torch.randn(n, q, generator=rng, dtype=torch.float64))
        for p, q in [(4, 3), (1, 5), (3, 1)]
    ]


def _expand(factors):
    return torch.cat([torch.einsum("ni,nj->nij", a, b).flatten(1) for a, b in factors], dim=1)


def _reference(dense):
    distances = np.linalg.norm(dense[:, None] - dense[None, :], axis=2)
    pairs = distances[np.triu_indices(len(dense), 1)]
    positive = pairs[pairs > 0]
    sigmas = np.quantile(positive, [0.1, 0.25, 0.5, 0.75, 0.9])
    gram = np.exp(-0.5 * (distances[:, :, None] / sigmas) ** 2).mean(axis=2)
    return sigmas, len(positive), gram


@pytest.mark.parametrize("block_size", [1, 4, 64])
@pytest.mark.parametrize("factored", [True, False])
def test_q5_matches_uniform_projection_of_explicit_mixture(block_size, factored):
    pairs = _factors()
    dense = _expand(pairs)
    raw = pairs if factored else dense
    dimension = 8
    seed = 719
    mapping = Q5NystromMap.fit(raw, dimension=dimension, seed=seed, block_size=block_size)
    psi = mapping.transform(raw)

    ids = np.random.default_rng(seed).choice(len(dense), dimension, replace=False)
    expected_sample = np.random.default_rng(seed).choice(len(dense), len(dense), replace=False)
    np.testing.assert_array_equal(mapping.sample_indices, expected_sample)
    np.testing.assert_array_equal(mapping.landmark_indices, ids)

    sigmas, n_positive, gram = _reference(dense.numpy())
    cross = gram[:, ids]
    projected = cross @ np.linalg.solve(cross[ids], cross.T)
    np.testing.assert_allclose(mapping.sigmas, sigmas, rtol=2e-15)
    assert mapping.rank == dimension
    assert psi.dtype == torch.float64 and psi.device.type == "cpu"
    np.testing.assert_allclose((psi @ psi.T).numpy(), projected, rtol=2e-13, atol=2e-13)
    assert (psi.square().sum(1) < 0.99).any()  # No diagonal normalization.

    info = mapping.diagnostics()
    assert json.loads(json.dumps(info, allow_nan=False)) == info
    assert info["positive_pairs"] == n_positive
    assert info["numerical_rank"] == dimension
    assert info["landmark_ids_sha256"] == hashlib.sha256(ids.astype("<i8").tobytes()).hexdigest()
    assert info["max_abs_landmark_reconstruction_error"] < 1e-12


def test_duplicates_excluded_from_calibration_and_null_directions_removed():
    pairs = _factors(7)
    indices = [0, 1, 2, 0, 0, 1, 3, 4, 4, 5, 6]
    raw = [(a[indices], b[indices]) for a, b in pairs]
    mapping = Q5NystromMap.fit(raw)
    sigmas, n_positive, gram = _reference(_expand(raw).numpy())
    np.testing.assert_allclose(mapping.sigmas, sigmas, rtol=2e-15)
    info = mapping.diagnostics()
    assert info["dimension"] == 2048 and info["seed"] == 2026092901
    assert info["landmark_count"] == len(indices)
    assert info["positive_pairs"] == n_positive
    assert info["eigenvalue_cutoff"] == pytest.approx(
        np.finfo(np.float64).eps * 2048 * np.linalg.eigvalsh(gram)[-1], abs=1e-24
    )
    psi = mapping.transform(raw)
    assert psi.shape == (len(indices), 7)
    np.testing.assert_allclose((psi @ psi.T).numpy(), gram, atol=2e-13)


def test_numerical_rank_uses_requested_dimension_even_when_pool_is_smaller():
    # The smallest eigenvalue lies between the two cutoffs. Both maps use all atoms.
    raw = torch.tensor([0.0, 2e-6, 1.0, 2.0, 3.0, 4.0], dtype=torch.float64)[:, None]
    assert Q5NystromMap.fit(raw, dimension=6).rank == 6
    assert Q5NystromMap.fit(raw, dimension=2048).rank == 5


def test_calibration_cap_and_independently_restarted_default_draws():
    n = 4101
    x = torch.arange(n, dtype=torch.float64)[:, None]
    raw = [(x, torch.ones_like(x))]
    with patch.object(q5, "_explicit", wraps=q5._explicit) as expand:
        mapping = Q5NystromMap.fit(raw, dimension=7)
        mapping.transform(raw)
    expand.assert_called_once()
    sampled_pairs, = expand.call_args.args
    assert len(sampled_pairs[0][0]) == 4096
    rng = np.random.default_rng(2026092901)
    sampled = rng.choice(n, 4096, replace=False)
    ids = np.random.default_rng(2026092901).choice(n, 7, replace=False)
    np.testing.assert_array_equal(mapping.sample_indices, sampled)
    np.testing.assert_array_equal(mapping.landmark_indices, ids)
    assert mapping.diagnostics()["positive_pairs"] == 4096 * 4095 // 2


def test_transform_reuses_frozen_landmarks_for_compatible_rows():
    raw = _expand(_factors()).requires_grad_()
    mapping = Q5NystromMap.fit(raw, dimension=5, block_size=2)
    features = mapping.transform(raw)
    assert not features.requires_grad
    copy = raw.detach().clone()
    raw.detach().zero_()
    torch.testing.assert_close(mapping.transform(copy[[7, 1, 2]]), features[[7, 1, 2]])
    with pytest.raises(ValueError, match="layout"):
        mapping.transform(copy[:, :-1])
    with pytest.raises(ValueError, match="layout"):
        mapping.transform(_factors())


@pytest.mark.parametrize("raw, match", [
    (torch.zeros(4, 3, dtype=torch.float64), "strictly positive"),
    (torch.ones(1, 2, dtype=torch.float64), "at least two"),
    (torch.ones(4, 3, dtype=torch.float32), "float64"),
    (torch.full((2, 1), float("inf"), dtype=torch.float64), "finite"),
    (torch.tensor([[1e200], [0.0]], dtype=torch.float64), "Nonfinite"),
    ([(torch.ones(2, 3), torch.ones(1, 4))], "same atom count"),
])
def test_invalid_features(raw, match):
    with pytest.raises(ValueError, match=match):
        Q5NystromMap.fit(raw)


@pytest.mark.parametrize("settings", [
    {"dimension": 0}, {"dimension": True}, {"seed": -1}, {"seed": 2.5}, {"block_size": 0},
])
def test_invalid_settings(settings):
    with pytest.raises(ValueError, match=next(iter(settings))):
        Q5NystromMap.fit(_factors(), **settings)
