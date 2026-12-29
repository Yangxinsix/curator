"""Bound the cuEq filter tape for reduced MACE."""
from operator import matmul

import numpy as np
import pytest

from curator.native.mace import tiles as mace_tiles


def test_channel_tile_keeps_full_warps_and_handles_empty_or_odd_widths():
    plan = mace_tiles.projection_plan
    assert plan(0, 16, 128, 8) == (128, 1, 0)
    assert plan(64, 16, 128, 4) == (128, 1, 0)
    # The wider dtype leaves no spare padding slot at the workspace boundary.
    assert plan(2**16, 16, 128, 4) == (64, 2, 2**15 + 1)
    assert plan(2**16, 16, 128, 8) == (32, 4, 2**15)
    assert plan(2**18, 16, 96, 8) == (32, 3, 2**17 + 1)
    assert plan(2**18, 16, 100, 8) == (100, 1, 0)


def test_channel_tiles_keep_indexed_messages_gradients_and_mixed_hvp(monkeypatch):
    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")
    cue = pytest.importorskip("cuequivariance")
    pytest.importorskip("cuequivariance_jax")
    pytest.importorskip("e3nn_jax")
    from curator.backends.jax.models.mace import _coupling_paths
    from curator.backends.jax.models import enable_x64, mace_cueq

    rng = np.random.default_rng(908)
    inputs, channels = (0, 1), 96
    paths = tuple(_coupling_paths(1, True, inputs))
    edge, groups, splits = mace_cueq._edge(cue, channels, inputs, 1, paths, grouped=True)
    op = mace_cueq._Kernels(edge, groups, None, (), (), splits)
    src = jnp.array([1, 2, 3, 3, 0, 1, 2], dtype=jnp.int32)
    dst = jnp.array([0, 0, 1, 2, 2, 2, 1], dtype=jnp.int32)
    # Force a real three-tile loop on a tiny graph, keeping the actual cuEq
    # descriptors and projection functions for both sides of the comparison.
    monkeypatch.setattr(mace_tiles, "_FILTER_WORKSPACE", 1)
    # Exercise the unconditional rematerializing scan even on CUDA. The
    # indexed scan and its runtime overflow branch have their own coverage.
    monkeypatch.setattr(mace_cueq, "_can_share", lambda h: False)
    avg = 2.7

    def differentiated(tiled):
        def loss(nodes, hidden, weight, sh):
            weight = weight.reshape(len(weight), channels, -1).swapaxes(1, 2).reshape(weight.shape)
            if tiled:
                y = op.projected_messages(nodes, src, dst, sh, hidden, weight, matmul,
                                          avg_num_neighbors=avg)
            else:
                y = op.grouped_messages(nodes, src, dst, sh, matmul(hidden, weight), avg_num_neighbors=avg)
            return sum(jnp.sin(z).sum() for z in y), y
        return jax.value_and_grad(loss, argnums=(0, 1, 2, 3), has_aux=True)

    with enable_x64(True):
        def random(*shape):
            return jnp.asarray(rng.normal(scale=.3, size=shape))

        args = ([random(5, channels, 2*ell+1) for ell in inputs], random(len(src), 6),
                random(6, len(paths)*channels), random(len(src), 4))
        tiled = differentiated(True)
        # A scan that saves all filter slices for the VJP exposes an array
        # [tiles, edges, paths * width] of the same size as the old filters.
        eqns = jax.make_jaxpr(tiled)(*args).jaxpr.eqns
        assert any(e.primitive.name == "scan" for e in eqns)
        full = len(src) * len(paths) * channels
        assert all(np.prod(var.aval.shape) != full for e in eqns for var in e.outvars)

        direction = jax.tree.map(jnp.cos, args)
        reference = jax.jvp(differentiated(False), args, direction)
        observed = jax.jvp(tiled, args, direction)
        for a, b in zip(jax.tree.leaves(observed), jax.tree.leaves(reference), strict=True):
            np.testing.assert_allclose(a, b, rtol=1.e-10, atol=1.e-10)
