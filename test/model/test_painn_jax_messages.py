"""Permuted edges, partial warps and mixed derivatives of the optional PaiNN map."""

import os

import numpy as np
import pytest

jax = pytest.importorskip("jax")
jnp = pytest.importorskip("jax.numpy")
from curator.native.painn import _jax as native


def _reference(s, v, w, u, edges):
    i, j = edges[:, 0], edges[:, 1]
    a, b, c = jnp.split(w * s[j], 3, axis=1)
    dv = a[:, None] * v[j].reshape(len(i), 3, -1) + b[:, None] * u[:, :, None]
    return jax.ops.segment_sum(jnp.concatenate((c, dv.reshape(len(i), -1)), 1), i, len(s))


def compare_paths(run, args):
    # XLA 0.10.2 on CUDA can read beyond short rows inside a fused scatter.
    # Compile the independent segment-sum reference for CPU and check that
    # the CUDA differential contains only native message reductions.
    cpu = jax.devices("cpu")[0]
    with jax.default_device(cpu):
        expected = run(_reference, jax.device_put(args, cpu))
    actual = run(native._forward, args)
    for a, b in zip(jax.tree.leaves(expected), jax.tree.leaves(actual), strict=True):
        np.testing.assert_allclose(a, b, rtol=3.0e-5, atol=3.0e-6)


def checked(f, check, args):
    compiled = jax.jit(check).lower(*args).compile()
    if f is native._forward:
        hlo = compiled.as_text()
        assert "curator_painn_" in hlo
        assert " scatter(" not in hlo
    return compiled(*args)


def inputs(width):
    rng = np.random.default_rng(445)
    n, e = 9, 25
    a, b, w, u = (
        jnp.asarray(0.2 * rng.standard_normal(shape), jnp.float32)
        for shape in ((n, 3 * width), (n, 3, width), (e, 3 * width), (e, 3))
    )
    # Include the zero-weight sentinel and a duplicate bond.
    edges = rng.integers(n - 1, size=(e, 2), dtype=np.int32)
    edges[1], edges[-1] = edges[0], n - 1
    return a, b, w.at[-1].set(0), u, *map(jnp.asarray, edges.T)


def test_painn_cpu_scoped_trace():
    with jax.default_device(jax.devices("cpu")[0]):

        def check(*xs):
            assert not native.supported(*xs)
            return xs[0]

        jax.jit(check)(*inputs(6))


def test_mixed_derivative_rules_on_cpu(monkeypatch):
    """Replace just the FFI calls to check both custom transpose rules."""
    def run(args, outputs, mask=0):
        if not mask:
            return _reference(*args)
        _, pullback = jax.vjp(_reference, *args[:5])
        grads = pullback(args[-1])
        return tuple(g for i, g in enumerate(grads) if mask & (1 << i))

    monkeypatch.setattr(native, "_run", run)
    with jax.default_device(jax.devices("cpu")[0]):
        s, v, w, u, i, j = inputs(7)
        edges = jnp.stack((i, j), axis=1)
        args = (s, v.reshape(s.shape), w, u)

        def derivatives(fn):
            def energy(*xs):
                return jnp.sin(fn(*xs, edges)).sum()

            def force_loss(*xs):
                return jnp.sum(jax.grad(energy, 3)(*xs)**2)

            grad = jax.grad(energy, (0, 1, 2, 3))
            directions = tuple(jnp.cos(x) for x in args)
            return jax.jvp(grad, args, directions), jax.grad(force_loss, (0, 1, 2))(*args)

        expected = derivatives(_reference)
        actual = derivatives(native._forward)
        for x, y in zip(jax.tree.leaves(expected), jax.tree.leaves(actual), strict=True):
            np.testing.assert_allclose(x, y, rtol=3.e-5, atol=3.e-6)


cuda = pytest.mark.skipif(os.environ.get("CURATOR_TEST_CUDA") != "1", reason="CUDA only")


@cuda
@pytest.mark.parametrize("width", [1, 35, 128, 255])
def test_painn_cuda_messages(width):
    xs = inputs(width)
    if jax.config.x64_enabled and width % 2:
        xs = (*xs[:-2], *(x.astype(jnp.int64) for x in xs[-2:]))
    assert native.supported(*xs)
    s, v, w, u, i, j = xs
    e = jnp.stack((i, j), axis=1)
    args = s, v.reshape(s.shape), w, u

    def run(f, inputs):
        *args, e = inputs

        def loss(*args):
            y = f(*args, e)
            return jnp.sum(jnp.sin(y)), y

        def check(*args):
            grad = jax.grad(lambda *x: loss(*x)[0], (0, 1, 2, 3))
            val = loss(*args)[1]
            direction = tuple(jnp.cos(2 * x) for x in args)
            g, h = jax.jvp(grad, args, direction)
            sub = jax.grad(lambda w, u: loss(*args[:2], w, u)[0], (0, 1))(*args[2:])
            return val, g, h, sub

        return checked(f, check, args)

    compare_paths(run, (*args, e))


@cuda
def test_painn_cuda_force_training_and_batching():
    a, b, w, u, i, j = inputs(7)
    args = a, b.reshape(a.shape), w, u, jnp.stack((i, j), axis=1)

    def run(f, inputs):
        def loss(a, b, w, u, edges):
            def energy(a, b, w, u):
                out = f(a, b, w, u, edges)
                return jnp.sum(out**2)

            du = jax.grad(energy, 3)(a, b, w, u)
            return jnp.sum(du**2)

        def check(a, b, w, u, e):
            derivatives = jax.grad(loss, (0, 1, 2))(a, b, w, u, e)

            def local(x):
                return f(a, b, w, x, e)

            direct = jax.jvp(local, (u,), (jnp.cos(u),))
            both = jax.vmap(jax.grad(loss, 0), in_axes=(None, None, None, 0, None))
            return derivatives, direct, both(a, b, w, jnp.stack((u, -u)), e)

        return checked(f, check, inputs)

    compare_paths(run, args)


def _evaluate_model(device, fused, monkeypatch):
    from curator.backends.jax.models.painn import PaiNN

    monkeypatch.setenv("CURATOR_PAINN_FUSED", "1" if fused else "0")
    with jax.default_device(device):
        model = PaiNN(17, 2, 5, 3.8)
        params = model.initialize(345, jnp.float32)
        batch = {
            "_image_index": jnp.zeros(4, jnp.int32),
            "n_atoms": jnp.array([3]),
            "atomic_numbers": jnp.array([1, 8, 1, 0]),
            "_edge_index": jnp.array([[0, 1], [1, 0], [2, 0], [0, 2], [0, 1], [3, 3]], jnp.int32),
            "cell": jnp.eye(3, dtype=jnp.float32)[None],
            "_cell_shift": jnp.zeros((6, 3), jnp.int32),
            "edge_mask": jnp.arange(6) < 5,
            "node_mask": jnp.arange(4) < 3,
        }
        xyz = jnp.array([[0., 0., 0.], [1., .4, .1], [.6, -.1, .9], [0., 0., 0.]], jnp.float32)

        def energy(p, positions):
            return model.energy(p, batch, positions).sum()

        f = jax.jit(jax.value_and_grad(energy, (0, 1))).lower(params, xyz).compile()
        assert ("curator_painn_" in f.as_text()) == (fused and device.platform == "gpu")
        return f(params, xyz)


def test_jax_model_cpu_fallback(monkeypatch):
    cpu = jax.devices("cpu")[0]
    ref = _evaluate_model(cpu, False, monkeypatch)
    actual = _evaluate_model(cpu, True, monkeypatch)
    for x, y in zip(jax.tree.leaves(ref), jax.tree.leaves(actual), strict=True):
        np.testing.assert_array_equal(x, y)


@cuda
def test_jax_painn_interaction_dispatch(monkeypatch):
    # Isolate message fusion from reduced-precision GPU matrix products.
    with jax.default_matmul_precision("highest"):
        ref = _evaluate_model(jax.devices("cpu")[0], False, monkeypatch)
        actual = _evaluate_model(jax.devices("gpu")[0], True, monkeypatch)
    for x, y in zip(jax.tree.leaves(ref), jax.tree.leaves(actual), strict=True):
        np.testing.assert_allclose(x, y, rtol=3.0e-5, atol=3.0e-6)
