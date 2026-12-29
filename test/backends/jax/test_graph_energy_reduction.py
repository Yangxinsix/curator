"""Single-frame energy reduction with and without a padded graph slot."""
import numpy as np
import pytest

jax = pytest.importorskip("jax")
jnp = pytest.importorskip("jax.numpy")

from curator.backends.jax.ops.reductions import segment_sum


@pytest.mark.parametrize("shape", [(), (3,), (2, 2)])
@pytest.mark.parametrize("graphs", [1, 2, 3])
def test_unsorted_segments_and_invalid_rows(shape, graphs):
    image = jnp.array([1, -1, 0, 2, 0, 1, 3])
    x = jnp.arange(np.prod((len(image), *shape)), dtype=jnp.float32).reshape(len(image), *shape)
    x = x.at[1].set(jnp.nan).at[-1].set(jnp.nan)
    actual = jax.jit(lambda v: segment_sum(v, image, graphs))(x)
    expected = jax.ops.segment_sum(x, image, graphs)
    np.testing.assert_array_equal(actual, expected)
    counts = segment_sum(jnp.ones(len(image), dtype=jnp.int32), image, graphs)
    assert counts.dtype == jnp.int32
    np.testing.assert_array_equal(counts, [2, 2, 1][:graphs])


def test_single_output_from_padded_batch_has_no_contended_energy_scatter():
    def energy(x, image):
        return segment_sum(jnp.pad(x ** 3, (0, 1)), image, 2)[0]

    def run(x, image):
        value, grad = jax.value_and_grad(energy)(x, image)
        _, hvp = jax.jvp(lambda y: jax.grad(energy)(y, image), (x,), (x,))
        return value, grad, hvp

    x = jnp.arange(128, dtype=jnp.float32) / 128
    index = jnp.pad(jnp.zeros(len(x), jnp.int32), (0, 1), constant_values=1)
    compiled = jax.jit(run)
    value, grad, hvp = compiled(x, index)
    np.testing.assert_allclose(value, (x ** 3).sum(), rtol=1.e-6)
    np.testing.assert_array_equal(grad, 3 * x ** 2)
    np.testing.assert_array_equal(hvp, 6 * x ** 2)
    assert "stablehlo.scatter" not in str(compiled.lower(x, index).compiler_ir(dialect="stablehlo"))
