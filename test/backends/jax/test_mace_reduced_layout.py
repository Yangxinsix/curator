"""Verify the reduced MACE filter layout and its differentiated interaction."""

import numpy as np
import pytest


def test_reduced_cueq_projects_in_path_order_and_keeps_channel_major_gradients():
    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")
    pytest.importorskip("e3nn_jax")
    pytest.importorskip("cuequivariance_jax")
    from curator.backends.jax.models.mace import MACE
    from curator.backends.jax.models import enable_x64

    rng = np.random.default_rng(142)
    with enable_x64(True):
        model = MACE(species=(1,), avg_num_neighbors=2.7, num_interactions=2, num_features=4,
                     num_basis=3, radial_MLP=(), lmax=2, correlation=1, backend="cueq")
        _, inputs, _, _ = tuple(model._layers())[1]
        op = model._kernels[1]
        assert op.edge_splits is not None
        assert any(len(group) > 2 * ell + 1 for ell, group in enumerate(op.groups))
        src = jnp.array([0, 2, 1, 3, 4, 1, 0], jnp.int32)
        dst = jnp.array([1, 0, 0, 4, 3, 3, 4], jnp.int32)
        params = model.initialize(433, np.float64)
        key = "interactions.1.radial.0.weight"
        weight = params.pop(key)
        c = model.num_features
        paths = weight.shape[1] // c

        def random(*shape):
            return jnp.asarray(rng.normal(scale=.4, size=shape))

        nodes = {ell: random(5, c, 2 * ell + 1) for ell in inputs}
        args = weight, random(len(src), model.num_basis), random(len(src), (model.lmax + 1)**2)

        def derivatives(kernels):
            def loss(w, radial, spherical):
                density = model._interaction({**params, key: w}, nodes, 1, inputs, None,
                                             src, dst, radial, spherical, kernels)
                return jnp.sin(density).sum(), density

            return jax.value_and_grad(loss, argnums=(0, 1, 2), has_aux=True)

        fast = derivatives(op)
        eqns = jax.make_jaxpr(fast)(*args).jaxpr.eqns
        transposes = {e.invars[0].aval.shape for e in eqns if e.primitive.name == "transpose"}
        assert (model.num_basis, c, paths) in transposes
        assert (len(src), c, paths) not in transposes
        assert (len(src), paths, c) not in transposes

        tangents = jax.tree.map(jnp.cos, args)
        expected = jax.jvp(derivatives(None), args, tangents)
        observed = jax.jvp(fast, args, tangents)
        for actual, reference in zip(jax.tree.leaves(observed), jax.tree.leaves(expected), strict=True):
            np.testing.assert_allclose(actual, reference, atol=5.e-11, rtol=5.e-11)
