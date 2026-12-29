"""Raw-bit row grouping on the shared Torch/JAX CUDA implementation."""
import os

import numpy as np
import pytest

from curator.native.mace import compact

cuda = pytest.mark.skipif(os.getenv("CURATOR_TEST_CUDA") != "1",
                          reason="enable one CUDA backend at a time")


def _collisions(width, dtype):
    data = np.zeros((20, width), dtype)
    words = data.view(np.uint32)
    # Swap the salted words seen by the kernel hash. All 16 rows have
    # the very same full hash and probe stride but different bit strings.
    for i in range(16):
        for j in range(4):
            if i & (1 << j):
                k = 2*j
                swap = ((0x9e3779b9*k) ^ (0x9e3779b9*(k+1))) & 0xffffffff
                words[i, k:k+2] = swap
    data[16, -1] = -0.
    data[17:19, -1] = np.nan
    # Distinguish NaN payloads, then a change in only the very last word.
    words[18, -np.dtype(dtype).itemsize//4] ^= 1
    words[19, -1] ^= 1
    ids = np.repeat(np.arange(len(data)), 1 + np.arange(len(data)) % 7)
    return data[np.random.default_rng(724).permutation(ids)]


def _cases():
    rows = _collisions(10, np.float32)
    yield rows, 20
    yield rows, 19
    yield rows, 1
    yield _collisions(19, np.float32), 23
    yield _collisions(64, np.float32), 20
    yield _collisions(67, np.float64), 20
    yield np.zeros((513, 1), np.float32), 1
    yield np.ones((1, 7), np.float64), 5
    yield np.empty((0, 3), np.float32), 0


def _check(rows, capacity, outputs):
    reps, ids, fits = outputs
    count = len({row.tobytes() for row in rows})
    assert reps.shape == (capacity,) and ids.shape == (len(rows),)
    assert reps.dtype == ids.dtype == np.int32
    assert fits.shape == () and fits.dtype == np.bool_
    assert bool(fits) == (count <= capacity)
    assert ((0 <= reps) & (reps < len(rows))).all()
    assert ((0 <= ids) & (ids < capacity)).all()
    used = min(count, capacity)
    np.testing.assert_array_equal(ids[reps[:used]], np.arange(used))
    np.testing.assert_array_equal(reps[used:], 0)
    if fits:
        np.testing.assert_array_equal(rows[reps][ids].view(np.uint32), rows.view(np.uint32))


@cuda
def test_torch_compact(cuda_guard):
    import torch

    with torch.cuda.stream(torch.cuda.Stream()):
        for rows, capacity in _cases():
            # Keep the same values in a non-contiguous view.
            x = torch.as_tensor(rows.T.copy(), device="cuda").T
            result = compact(x, capacity)
            _check(rows, capacity, tuple(y.cpu().numpy() for y in result))


@cuda
def test_jax_compact():
    jax = pytest.importorskip("jax")
    from curator.backends.jax.models import enable_x64

    run = jax.jit(compact, static_argnums=(1,))
    with enable_x64(), jax.default_device(jax.devices("gpu")[0]):
        for rows, capacity in _cases():
            _check(rows, capacity, jax.device_get(run(rows, capacity)))


def test_compact_invalid_layout():
    with pytest.raises(TypeError, match="static integer"):
        compact(np.empty((2, 4)), 1.5)
    for shape, capacity in [((1, 0), 1), ((2, 3, 1), 1), ((1, 1), 0), ((0, 3), 1)]:
        with pytest.raises(ValueError):
            compact(np.empty(shape), capacity)
