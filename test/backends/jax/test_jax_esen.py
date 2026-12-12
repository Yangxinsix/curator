"""Edge-axis mode, smoothness and force training checks for native JAX eSEN."""

from dataclasses import asdict
import json
from pathlib import Path

import numpy as np
import pytest
from ase import Atoms
import yaml

jax = pytest.importorskip("jax")
import jax.numpy as jnp

try:
    from jax import enable_x64
except ImportError:
    from jax.experimental import enable_x64

from curator.backends.jax.data import Frame, collate
from curator.backends.jax.models.esen import ESEN, _quadrupole_axes, build_esen
from curator.core.batching import Bucket


def _batch(pad=0):
    molecule = Atoms("HHOH", positions=[[0., 0., 0.], [1., 0., 0.], [.1, .96, .3], [.3, .5, 3.62]],
                     cell=[[4., .1, 0.], [.2, 5., .3], [.3, .5, 4.5]], pbc=[False, False, True])
    frames = [Frame.from_atoms(a, 2.7) for a in (molecule, Atoms("O"))]
    return collate(frames, [Bucket(3 + pad, 6 + pad, 12 + pad)], np.float64)


def _model(lmax=2):
    return ESEN(species=(1, 8), avg_num_neighbors=3., feature_dim=8, num_interactions=2,
                cutoff=2.7, lmax=lmax, num_basis=6)


def test_preset_parameters_and_json_reconstruction():
    path = Path(__file__).resolve().parents[3] / "curator/configs/model/representation/esen.yaml"
    rep = yaml.safe_load(path.read_text())
    model = build_esen(rep, [1, 8], 2.5)
    assert model.feature_dim == 128 and model.lmax == 2
    assert model == ESEN(**json.loads(json.dumps(asdict(model))))
    assert model.parameter_groups().keys() == model.shapes().keys()
    assert {k: v.shape for k, v in model.initialize(1, np.float32).items()} == model.shapes()
    assert "interactions.1.m2.weight" in model.lora_targets()
    assert all(len(model.shapes()[k]) == 2 for k in model.lora_targets())
    assert any(name.startswith("readout.") for name in model.shapes())


@pytest.mark.parametrize("option,value", [
    ("backbone", {}), ("backbone_builder", "torch.model"), ("pretrained_path", "external.pt"),
    ("backbone_kwargs", {"external": True}), ("feature_hook", "output"), ("lmax", 3),
    ("max_neighbors", 12), ("readout", {"_target_": "external"}), ("cutoff", -1.),
])
def test_external_or_unimplemented_settings_are_explicit(option, value):
    with pytest.raises(ValueError, match=option):
        build_esen({option: value}, [1, 8], 2.)


def test_quadrupole_projectors_have_so2_dimensions_1_2_2():
    # Project at a pole and at a generic direction. No tangent chart is needed.
    with enable_x64(True):
        n = jnp.array([[0., 0., 1.], [1., 2., 3.]])
        n = n / jnp.linalg.norm(n, axis=-1, keepdims=True)
        b0, b1 = _quadrupole_axes(n)
        p0 = b0[:, :, None] * b0[:, None, :]
        p1 = b1 @ b1.transpose(0, 2, 1)
        p2 = jnp.eye(5) - p0 - p1
        for p, dim in zip((p0, p1, p2), (1, 2, 2)):
            np.testing.assert_allclose(p @ p, p, atol=1.e-12)
            np.testing.assert_allclose(jnp.trace(p, axis1=1, axis2=2), dim, atol=1.e-12)
        np.testing.assert_allclose(p0 @ p1, 0., atol=1.e-12)


@pytest.mark.parametrize("lmax", [1, 2])
def test_o3_covariance_padding_and_translation(lmax):
    with enable_x64(True):
        model = _model(lmax)
        params = model.initialize(3407, jnp.float64)
        batch = _batch()
        predict = jax.jit(model.predict)
        energy, force = predict(params, batch)
        assert np.linalg.norm(force) > 1.e-7
        np.testing.assert_allclose(force.sum(0), 0., atol=1.e-10)
        padded_e, padded_f = predict(params, _batch(pad=7))
        np.testing.assert_allclose(energy, padded_e[:3], atol=1.e-11)
        np.testing.assert_allclose(force, padded_f[:6], atol=1.e-11)
        np.testing.assert_array_equal(padded_e[2:], 0.)
        np.testing.assert_array_equal(padded_f[4:], 0.)
        q, _ = np.linalg.qr(np.random.default_rng(89).normal(size=(3, 3)))
        for r in (q, -q):
            transformed = dict(batch, positions=batch["positions"] @ r + 3., cell=batch["cell"] @ r)
            actual_e, actual_f = predict(params, transformed)
            np.testing.assert_allclose(actual_e, energy, atol=1.e-10)
            np.testing.assert_allclose(actual_f, force @ r, atol=1.e-10)


def test_force_only_loss_updates_all_angular_modes_and_matches_fd():
    with enable_x64(True):
        model = _model()
        params = model.initialize(32, jnp.float64)
        batch = _batch(pad=3)
        target = np.random.default_rng(8).normal(size=(4, 3))

        def loss(p, b):
            e, f = model.predict(p, b)
            return ((f[:4] - target) ** 2).mean(), (e, f)

        step = jax.jit(jax.value_and_grad(loss, has_aux=True))
        (initial, (_, force)), grads = step(params, batch)
        updated = jax.tree.map(lambda w, g: w - 1.e-4 * g, params, grads)
        assert step(updated, batch)[0][0] < initial
        for m in range(3):
            key = f"interactions.1.m{m}.weight"
            assert np.linalg.norm(grads[key]) > 1.e-12
            assert not np.array_equal(params[key], updated[key])
        h = 1.e-5
        key = "interactions.1.m2.weight"
        norm = np.linalg.norm(grads[key])
        direction = grads[key] / norm
        plus = dict(params, **{key: params[key] + h * direction})
        minus = dict(params, **{key: params[key] - h * direction})
        difference = (step(plus, batch)[0][0] - step(minus, batch)[0][0]) / (2 * h)
        np.testing.assert_allclose(difference, norm, rtol=1.e-5, atol=2.e-11)
        dx = np.zeros_like(batch["positions"])
        dx[3, 2] = h
        ep = step(params, dict(batch, positions=batch["positions"] + dx))[0][1][0]
        em = step(params, dict(batch, positions=batch["positions"] - dx))[0][1][0]
        np.testing.assert_allclose(-(ep[0] - em[0]) / (2 * h), force[3, 2], rtol=1.e-6, atol=1.e-9)


def test_cutoff_value_force_and_curvature_vanish_smoothly():
    with enable_x64(True):
        model = _model()
        params = model.initialize(17, jnp.float64)
        frame = Frame.from_atoms(Atoms("HO", positions=[[0., 0., 0.], [1., 0., 0.]]), 2.7)
        batch = collate([frame], [Bucket(2, 3, 4)], np.float64)

        def energy(r):
            xyz = jnp.asarray(batch["positions"]).at[1, 0].set(r)
            return model.energy(params, batch, xyz)[0]

        @jax.jit
        def sample(r):
            return jnp.stack((energy(r), jax.grad(energy)(r), jax.grad(jax.grad(energy))(r)))

        edge = sample(model.cutoff)
        np.testing.assert_allclose(edge[1:], 0., atol=1.e-11)
        np.testing.assert_allclose(sample(model.cutoff + .1), edge, atol=1.e-11)
        far = jnp.abs(sample(model.cutoff - 1.e-2) - edge)
        near = jnp.abs(sample(model.cutoff - 1.e-3) - edge)
        assert np.all(far > 1.e-11)
        assert np.all(near < .2 * far)
