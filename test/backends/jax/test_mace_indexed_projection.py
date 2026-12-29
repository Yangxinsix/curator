"""Equal filter values need not have equal derivatives."""
from operator import matmul

import numpy as np
import pytest

from curator.native.mace import tiles as mace_tiles


def test_bound_for_indexed_filters():
    from curator.native.mace.tiles import projection_capacity

    assert not projection_capacity(8, 3, 64, 4, 64)
    # The adjacent layer's primal may still be live, but the two layer
    # adjoints do not overlap. Only three full buffers are budgeted.
    assert not projection_capacity(2**16, 5, 128, 4, 128)
    assert projection_capacity(2**16, 6, 128, 4, 128)
    assert not projection_capacity(2**16, 6, 127, 4, 127)
    assert not projection_capacity(256, 3, 256, 4, 32)
    for channels, width in ((64, 32), (96, 32), (128, 32), (256, 64)):
        for n in (3249, 2**16, 2**19):
            size = projection_capacity(n, 16, channels, 4, width)
            assert 0 < size <= (n + 1)//2 + 1
            assert size * channels * 16 * 4 <= max(512 * 2**20, n * 16 * 64 * 4)


@pytest.mark.parametrize("width", [32, 64])
def test_equal_values_independent_jvp_and_full_edge_adjoint(monkeypatch, width):
    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")
    cue = pytest.importorskip("cuequivariance")
    pytest.importorskip("cuequivariance_jax")
    pytest.importorskip("e3nn_jax")
    from curator.backends.jax.models.mace import _coupling_paths
    from curator.backends.jax.models import enable_x64, mace_cueq
    from curator.native import mace

    rng = np.random.default_rng(215)
    inputs, channels = (0, 1), 64
    paths = tuple(_coupling_paths(1, True, inputs))
    poly, groups, splits = mace_cueq._edge(cue, channels, inputs, 1, paths, grouped=True)
    op = mace_cueq._Kernels(poly, groups, None, (), (), splits)
    src = jnp.asarray([2, 0, 0, 2, 1, 3, 0], jnp.int32)
    dst = jnp.asarray([0, 1, 0, 1, 2, 0, 0], jnp.int32)
    ids = jnp.asarray([2, 0, 1, 1, 2, 1, 0], jnp.int32)
    # Allow one FP64 tile and its adjoint. Exercise the real planner on a tiny graph.
    monkeypatch.setattr(mace_tiles, "_FILTER_WORKSPACE", 2 * len(src) * len(paths) * width * 8)
    if jax.default_backend() == "cpu":
        # Exercise the same compiled branches and derivatives on CPU. Only
        # the value-only lookup has a separate dedicated CUDA test.
        monkeypatch.setattr(mace_cueq, "_can_share", lambda h: True)

        def compact(h, capacity):
            rows = jnp.zeros(capacity, dtype=jnp.int32).at[ids].set(jnp.arange(len(ids), dtype=jnp.int32))
            return rows, ids, jnp.all(h[rows][ids] == h)

        monkeypatch.setattr(mace, "compact", compact)
    with enable_x64(True):
        def random(*shape):
            return jnp.asarray(rng.normal(scale=.3, size=shape))

        nodes = [random(4, channels, 2*l+1) for l in inputs]
        args = (random(3, 5)[ids], random(5, channels*len(paths)), nodes, random(len(src), 4))
        vectors = jax.tree.map(lambda x: random(*x.shape), args)

        def run(use_cache):
            def loss(h, w, x, sh):
                w = w.reshape(len(w), channels, -1).swapaxes(1, 2).reshape(w.shape)
                if use_cache:
                    y = op.projected_messages(x, src, dst, sh, h, w, matmul)
                else:
                    y = op.grouped_messages(x, src, dst, sh, matmul(h, w))
                return sum(jnp.cos(z).sum() for z in y)

            grad = jax.value_and_grad(loss, argnums=(0, 1, 2, 3))

            @jax.jit
            def gradients(values, direction):
                y, hv = jax.jvp(grad, values, direction)
                reverse = jax.grad(lambda *xs: jax.jvp(loss, xs, direction)[1], argnums=(0, 1, 2, 3))
                # The usual force-fitting pass differentiates a loss of
                # position gradients with respect to trainable weights.
                def force_error(w):
                    dh = jax.grad(loss)(values[0], w, *values[2:])
                    return jnp.square(dh - direction[0]).sum()

                return y, hv, reverse(*values), jax.grad(force_error)(values[1])

            return gradients

        cached, plain = run(True), run(False)
        for h in (args[0], random(*args[0].shape)):
            actual = cached((h, *args[1:]), vectors)
            expected = plain((h, *args[1:]), vectors)
            assert not np.allclose(actual[0][1][0][0], actual[0][1][0][4])
            for lhs, rhs in zip(jax.tree.leaves(actual), jax.tree.leaves(expected), strict=True):
                np.testing.assert_allclose(lhs, rhs, atol=2e-10, rtol=2e-10)
