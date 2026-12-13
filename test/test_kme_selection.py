"""Public KME selection contract shared by all methods."""
import json

import numpy as np
import pytest
import torch

from curator.layer.feature import Q5NystromMap
from curator.select import select_kme
from curator.select.kme import KME_METHODS


@pytest.fixture(scope="module")
def pool():
    rng = np.random.default_rng(7)
    offsets = np.r_[0, rng.integers(2, 8, size=24).cumsum()]
    raw = torch.from_numpy(rng.normal(size=(offsets[-1], 8)))
    mapping = Q5NystromMap.fit(raw, dimension=32)
    return mapping.transform(raw), offsets


@pytest.mark.parametrize("method", KME_METHODS)
def test_shared_map_and_original_indices(pool, method):
    psi, offsets = pool
    anchors = [9, 2]
    before = psi.clone()
    rows, info = select_kme(psi, offsets, method=method, anchors=anchors, batch_size=4)
    assert rows.dtype == torch.long and rows.device.type == "cpu"
    assert rows.shape == (4,) and len(set(rows.tolist())) == 4
    assert set(rows.tolist()).isdisjoint(anchors)
    assert info["method"] == method and info["rank"] == psi.shape[1]
    assert info["pool_size"] == 24 and info["batch_size"] == 4
    json.dumps(info, allow_nan=False)
    replay, _ = select_kme(
        psi.numpy(), torch.tensor(offsets), method=method,
        anchors=torch.tensor(anchors), batch_size=np.int64(4),
    )
    assert torch.equal(rows, replay)
    assert torch.equal(before, psi)


@pytest.mark.parametrize("method", KME_METHODS)
def test_zero_budget_and_last_two_frames(pool, method):
    psi, offsets = pool
    anchors = [i for i in range(24) if i not in (5, 8)]
    rows, _ = select_kme(psi, offsets, method=method, anchors=anchors, batch_size=2)
    assert set(rows.tolist()) == {5, 8}
    empty, _ = select_kme(psi, offsets, method=method, anchors=range(24), batch_size=0)
    assert empty.shape == (0,) and empty.dtype == torch.long


@pytest.mark.parametrize("options", [
    {"method": "unknown"}, {"anchors": [-1]}, {"anchors": [24]},
    {"anchors": [1, 1]}, {"anchors": [0, True]}, {"anchors": [0.0]},
    {"anchors": [[1]]}, {"anchors": [1], "batch_size": 24},
    {"batch_size": True}, {"batch_size": 0.5}, {"batch_size": -1},
    {"seed": -1}, {"seed": False},
])
def test_invalid_requests(pool, options):
    with pytest.raises(ValueError):
        select_kme(*pool, **{"method": "fps", "batch_size": 1, **options})


@pytest.mark.parametrize("offsets", [
    [], [0], [0.0, 3.0], [1, 3], [0, 2], [0, 1, 1, 3], [0, 2, 1, 3], [0, False, 3],
])
def test_invalid_frame_boundaries(offsets):
    with pytest.raises(ValueError, match="offsets"):
        select_kme(torch.eye(3, dtype=torch.float64), offsets, method="lcmd", batch_size=1)


@pytest.mark.parametrize("invalid", [
    torch.zeros(3, 2), torch.zeros(3, 0, dtype=torch.float64),
    torch.zeros(3, dtype=torch.float64), torch.full((3, 2), torch.nan, dtype=torch.float64),
])
def test_invalid_atomic_map(invalid):
    with pytest.raises(ValueError, match="psi"):
        select_kme(invalid, [0, 1, 3], method="fps", batch_size=1)
