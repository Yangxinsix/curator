"""Tape size and force derivatives of the radial MACE activation."""
import numpy as np
import pytest


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_radial_silu_saves_one_slope_and_matches_both_linear_maps(dtype):
    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")
    pytest.importorskip("e3nn_jax")
    from curator.backends.jax.models.mace import compact_silu
    from curator.backends.jax.models import enable_x64

    with enable_x64(True):
        x = jnp.array([[-40., -5., -1.27846454, -.1], [0., .1, 3., 40.]], dtype)
        y, pullback = jax.vjp(compact_silu, x)
        arrays = [a for a in jax.tree.leaves(pullback) if hasattr(a, "shape")]
        assert [a.shape for a in arrays] == [x.shape]
        expected, reference = jax.vjp(jax.nn.silu, x)
        np.testing.assert_array_equal(y, expected)
        tol = 8 * np.finfo(dtype).eps
        seed = jnp.cos(x)
        np.testing.assert_allclose(pullback(seed)[0], reference(seed)[0], atol=tol, rtol=tol)
        for tangent in (jnp.ones_like(x), jnp.sin(x)):
            actual = jax.jvp(compact_silu, (x,), (tangent,))[1]
            expected = jax.jvp(jax.nn.silu, (x,), (tangent,))[1]
            np.testing.assert_allclose(actual, expected, atol=tol, rtol=tol)
