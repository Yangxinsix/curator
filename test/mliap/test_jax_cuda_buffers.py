"""Exercise the JAX/CuPy handoff on one GPU without a LAMMPS build."""

import os
from types import SimpleNamespace

import numpy as np
import pytest


@pytest.mark.skipif(
    os.getenv("CURATOR_TEST_CUDA") != "1" or os.getenv("JAX_PLATFORMS") != "cuda",
    reason="set CURATOR_TEST_CUDA=1 and JAX_PLATFORMS=cuda on one idle GPU",
)
@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_force_scatter_waits_for_producer_and_finishes_before_reuse(dtype):
    import cupy as cp
    import jax

    from curator.backends.jax.lammps.cuda import CudaBridge
    from curator.backends.jax.lammps.graph import _grow
    from curator.backends.jax.models import enable_x64

    assert cp.cuda.runtime.getDeviceCount() == 1, "Expose one CUDA device"
    bridge = CudaBridge(["H", "O"], np.dtype(dtype))
    streams = cp.cuda.Stream.null, cp.cuda.Stream(non_blocking=True), cp.cuda.Stream(non_blocking=True)

    @jax.jit
    def apply(params, z, edges, dr, n, m):
        # Encode the species of the periodic owner in each returned row.
        return z.astype(dr.dtype), dr * z[edges[:, 1], None]

    capacity = 1
    results = []
    counts = [2, 2, 0, 6, 4, 2, 0, 8] + [2, 4, 6, 8] * 8
    for step, count in enumerate(counts, 1):
        capacity = _grow(capacity, count)
        stream = streams[step % len(streams)]
        with stream, jax.default_device(bridge.device), enable_x64(dtype == "float64"):
            i = cp.arange(count, dtype=cp.int32) % 2
            data = SimpleNamespace(
                nlocal=2, ntotal=4, npairs=count, kokkos_cuda_stream=stream.ptr,
                elems=cp.asarray([0, 1, 1, 0], cp.int32), iatoms=cp.asarray([1, 0], cp.int32),
                pair_i=i, pair_j=i + 2, single_rank_owner_map=cp.asarray([0, 1, 1, 0], cp.int32),
                rij=cp.full((count, 3), step, cp.float64), eatoms=cp.empty(2), eflag=2 if step <= 8 else 0,
            )
            output = []
            # Queue a native consumer on the producer's stream. Delay all host
            # reads until the adapter has reused both slots many times.
            method = "update_pair_forces_float32" if dtype == "float32" else "update_pair_forces"
            setattr(data, method, lambda f, dst=output: dst.append(f.copy()))
            bridge.evaluate(data, (3, capacity), apply, {})
            assert 1 <= len(bridge.pending) <= 2
            results.append((data, output))
    for stream in streams:
        stream.synchronize()
    for step, (data, output) in enumerate(results, 1):
        if data.eflag:
            np.testing.assert_array_equal(data.eatoms.get(), [8., 1.])
        if data.npairs:
            forces, = output
            assert forces.dtype == dtype
            expected = step * np.tile([[8] * 3, [1] * 3], (data.npairs // 2, 1))
            np.testing.assert_array_equal(forces.get(), expected)
        else:
            assert not output
