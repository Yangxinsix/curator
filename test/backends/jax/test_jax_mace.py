"""O(3), product-basis, padding, and mixed derivative tests for JAX MACE."""
from dataclasses import asdict, replace
import json
from pathlib import Path

import numpy as np
import pytest
from ase import Atoms
import yaml

jax = pytest.importorskip("jax")
e3 = pytest.importorskip("e3nn_jax")
try:
    from jax import enable_x64
except ImportError:
    from jax.experimental import enable_x64

from curator.backends.jax.data import Frame, collate
from curator.backends.jax.models.equivariant import mix_channels
from curator.backends.jax.models.mace import MACE, _product_basis, build_mace
from curator.core.batching import Bucket


def _batch(atoms=9, edges=48):
    # The second hydrogen lies outside the first image. The fourth atom is
    # off the HHO plane to distinguish reflection from proper rotation.
    frame = Frame.from_atoms(
        Atoms("HHOH", positions=[[.1, .1, .2], [4.75, .5, .3], [.5, 1.1, .4], [.9, .2, 1.2]],
              cell=[[4., .1, .0], [.2, 5., .1], [.3, .2, 5.]], pbc=[True, False, False]),
        cutoff=3.5,
    )
    isolated = Frame.from_atoms(Atoms("O"), cutoff=3.5)
    return collate([frame, isolated], [Bucket(4, atoms, edges)], np.float64)


def _model():
    return MACE(species=(1, 8), avg_num_neighbors=3., cutoff=3.5, num_interactions=2,
                num_features=4, lmax=2, num_basis=6, radial_MLP=(8,))


def test_cueq_preserves_parameter_and_coordinate_derivatives():
    pytest.importorskip("cuequivariance_jax")
    with enable_x64():
        model = replace(_model(), lmax=1, hidden_degrees=None, correlation=(3, 2))
        accelerated = replace(model, backend="cueq")
        assert model.parameter_groups() == accelerated.parameter_groups()
        assert model.shapes() == accelerated.shapes()
        params = model.initialize(242, np.float64)
        batch = _batch()
        x = batch["positions"]
        direction = np.random.default_rng(83).normal(size=x.shape)

        def derivatives(backbone):
            def energy(p, pos):
                return backbone.energy(p, batch, pos).sum()

            @jax.jit
            def evaluate(p, pos, v):
                value, grad = jax.value_and_grad(energy, (0, 1))(p, pos)
                hv = jax.jvp(jax.grad(lambda r: energy(p, r)), (pos,), (v,))[1]

                def force_loss(weights):
                    forces = -jax.grad(energy, 1)(weights, pos)
                    return jax.numpy.square(forces - v).sum()

                return value, grad, hv, jax.grad(force_loss)(p)
            return evaluate(params, x, direction)

        expected, actual = derivatives(model), derivatives(accelerated)
        assert np.linalg.norm(expected[2]) > 0
        assert set(expected[3]) == set(actual[3]) == set(params)
        for left, right in zip(jax.tree_util.tree_leaves(expected), jax.tree_util.tree_leaves(actual), strict=True):
            np.testing.assert_allclose(left, right, atol=2.e-10, rtol=2.e-10)


@pytest.mark.parametrize("options", [
    dict(lmax=0, hidden_degrees=None, correlation=1),
    dict(lmax=2, hidden_degrees=(0, 2), parity=False, correlation=(2, 3)),
])
def test_cueq_respects_allowed_degrees_and_multiplicity(options):
    pytest.importorskip("cuequivariance_jax")
    with enable_x64():
        model = replace(_model(), **options)
        fast = replace(model, backend="cueq")
        params = model.initialize(29, np.float64)
        batch = _batch()
        args = params, batch, batch["positions"]
        ref = jax.jit(model.atomic_energy)(*args)
        value = jax.jit(fast.atomic_energy)(*args)
        np.testing.assert_allclose(ref, value, atol=1.e-11, rtol=1.e-11)


def test_cueq_indexed_skip_keeps_atom_order_and_all_weight_rows():
    pytest.importorskip("cuequivariance_jax")
    from curator.backends.jax.models.mace_cueq import indexed_species

    # Interleaved atoms, missing species and row zero for padded atoms.
    with enable_x64():
        types = jax.numpy.array([6, 3, 6, 6, 0, 3, 0])
        rng = np.random.default_rng(227)
        args = tuple(rng.normal(size=shape) for shape in [(8, 3), (8, 3, 5), (7, 3, 3)])

        def derivatives(indexed):
            def loss(table, weight, x):
                if indexed:
                    embedding, mix = indexed_species(table, types)
                    y = mix(x + embedding[:, :, None], weight)
                else:
                    y = mix_channels(x + table[types, :, None], weight[types])
                return jax.numpy.sin(y).sum(), y

            def gradient(*values):
                return jax.value_and_grad(loss, (0, 1, 2), has_aux=True)(*values)

            def run(table, weight, x):
                return jax.jvp(lambda a: gradient(table, weight, a), (x,), (x,))

            return jax.jit(run)(*args)

        expected, actual = derivatives(False), derivatives(True)
        for x, y in zip(jax.tree_util.tree_leaves(expected), jax.tree_util.tree_leaves(actual), strict=True):
            np.testing.assert_allclose(x, y, rtol=2.e-11, atol=2.e-11, equal_nan=False)
        for _, (embedding, weight, _) in actual:
            for grad in (embedding, weight):
                np.testing.assert_array_equal(np.asarray(grad)[[1, 2, 4, 5, 7]], 0.)


def test_scalar_residual_readout_keeps_atoms_independent():
    # Exercise the fused last layer with different layouts on the shared
    # projection and species-specific skip. Compare to separate per-atom dots.
    rng = np.random.default_rng(31)
    x, y, shared, skip, hidden = (
        rng.normal(0., .2, shape).astype(np.float32)
        for shape in ((4, 32, 1), (4, 32, 1), (32, 32), (4, 32, 32), (32, 16))
    )

    def readout(x, y, shared, skip, hidden):
        scalar = (mix_channels(x, shared) + mix_channels(y, skip))[:, :, 0]
        return jax.nn.silu(scalar @ hidden)[1].sum()

    with jax.default_matmul_precision("highest"):
        value, grad = jax.jit(jax.value_and_grad(readout, argnums=1))(x, y, shared, skip, hidden)
    h = (x[1, :, 0] @ shared + y[1, :, 0] @ skip[1]) @ hidden
    sigmoid = 1. / (1. + np.exp(-h))
    expected = np.zeros_like(y)
    expected[1, :, 0] = skip[1] @ hidden @ (sigmoid * (1. + h * (1. - sigmoid)))
    np.testing.assert_allclose(value, (h * sigmoid).sum(), atol=1.e-6)
    np.testing.assert_allclose(grad, expected, atol=1.e-6)


def test_hydra_mace_default_shapes_and_parameter_groups():
    root = Path(__file__).resolve().parents[3]
    rep = yaml.safe_load((root / "curator/configs/model/representation/mace.yaml").read_text())
    model = build_mace(rep, [3, 8, 15, 26], 40.)
    assert model.lmax == 3 and model.num_features == 32 and model.correlation == (3,) * 3
    assert MACE(**json.loads(json.dumps(asdict(model)))) == model
    params = model.initialize(3407, np.float32)
    assert {key: value.shape for key, value in params.items()} == model.shapes()
    assert set(params) == set(model.parameter_groups())
    assert set(model.parameter_groups().values()) == {
        "embeddings", "interactions_decay", "interactions_no_decay", "products", "readout"
    }
    assert set(model.lora_targets()) == {name for name, value in params.items() if value.ndim == 2}
    assert any(name.startswith("readout.") for name in model.lora_targets())
    assert params["products.0.order3.3.weight"].shape == (4, 32, 15)
    # Explicit irreps determine widths and available angular momenta.
    custom = build_mace(dict(rep, hidden_irreps="5x0e + 5x1o", MLP_irreps="3x0e",
                             correlation=[1, 2, 3], radial_MLP=[5]), (8, 1), 2.)
    assert custom.hidden_degrees == (0, 1)
    assert custom.shapes()["readout.2.hidden.weight"] == (5, 3)
    assert "products.0.order2.0.weight" not in custom.shapes()


@pytest.mark.parametrize("options,match", [
    ({"correlation": 4}, "correlation"), ({"correlation": [3]}, "correlation"),
    ({"lmax": 4}, "lmax"), ({"hidden_irreps": "2x0e + 4x1o"}, "hidden_irreps"),
    ({"MLP_irreps": "8x1o"}, "MLP_irreps"), ({"num_elements": 3}, "num_elements"),
    ({"distance_transform": "agnesi"}, "distance_transform"),
    ({"avg_num_neighbors": 0.}, "avg_num_neighbors"),
])
def test_reject_unimplemented_or_inconsistent_settings(options, match):
    with pytest.raises(ValueError, match=match):
        build_mace(options, [1, 8], 2.)


def test_reduced_cubic_basis_includes_cross_angular_paths():
    # Independently contract the uncompressed e3nn power basis. Mixed
    # monomials have 3 or 6 permutations, unlike scalar cubes.
    sh = e3.Irreps.spherical_harmonics(3)
    full = e3.reduced_symmetric_tensor_product_basis(
        sh, 3, keep_ir=[ir for _, ir in sh]
    )
    x = np.random.default_rng(3407).normal(size=(3, sh.dim))
    reference = np.einsum("bi,bj,bk,ijkp->bp", x, x, x, full.array, optimize=True)
    indices, matrix, _ = _product_basis(3, True, 3, (0, 1, 2, 3))
    np.testing.assert_allclose(x[:, indices].prod(axis=1) @ matrix, reference,
                               rtol=2e-12, atol=2e-12)


def test_mace_energy_force_rotation_reflection_and_padding():
    with enable_x64(True):
        model = _model()
        params = model.initialize(3407, np.float64)
        batch = _batch()
        predict = jax.jit(model.predict)
        e, f = predict(params, batch)
        assert np.linalg.norm(f) > 1.e-7
        np.testing.assert_allclose(f.sum(0), 0., atol=1.e-10)
        np.testing.assert_array_equal(e[2:], 0.)
        np.testing.assert_array_equal(f[4:], 0.)
        compact = _batch(atoms=6, edges=24)
        compact_e, compact_f = predict(params, compact)
        np.testing.assert_allclose(e, compact_e, atol=1.e-10)
        np.testing.assert_allclose(f[:5], compact_f[:5], atol=1.e-10)
        q, _ = np.linalg.qr(np.random.default_rng(71).normal(size=(3, 3)))
        for transform in (q, -q):
            rotated = dict(batch, positions=batch["positions"] @ transform,
                           cell=batch["cell"] @ transform)
            actual_e, actual_f = predict(params, rotated)
            np.testing.assert_allclose(actual_e, e, atol=1.e-9, rtol=1.e-8)
            np.testing.assert_allclose(actual_f, f @ transform, atol=1.e-9, rtol=1.e-8)
        atomic = jax.jit(model.atomic_energy)(params, batch, batch["positions"])
        np.testing.assert_allclose(atomic[:4].sum(), e[0], atol=1.e-10)
        np.testing.assert_array_equal(atomic[5:], 0.)


def test_force_loss_backpropagates_through_third_order_and_updates():
    with enable_x64(True):
        model = _model()
        params = model.initialize(34, np.float64)
        batch = _batch()
        target = np.random.default_rng(72).normal(size=batch["positions"].shape)

        def loss(p, b):
            energy, force = model.predict(p, b)
            residual = (force - target) * b["node_mask"][:, None]
            return (residual ** 2).mean(), (energy, force)

        grad = jax.jit(jax.value_and_grad(loss, has_aux=True))
        (initial, (e, f)), grads = grad(params, batch)
        assert all(np.isfinite(g).all() for g in grads.values())
        # Only a mixed force derivative can update these cubic weights.
        name = "products.0.order3.1.weight"
        norm = np.linalg.norm(grads[name])
        assert norm > 1.e-10
        direction = grads[name] / norm
        h = 1.e-5
        plus = dict(params, **{name: params[name] + h * direction})
        minus = dict(params, **{name: params[name] - h * direction})
        numerical = (grad(plus, batch)[0][0] - grad(minus, batch)[0][0]) / (2 * h)
        np.testing.assert_allclose(numerical, norm, rtol=1.e-5, atol=1.e-10)
        updated = jax.tree.map(lambda w, g: w - 1.e-4 * g, params, grads)
        assert not np.array_equal(params[name], updated[name])
        assert grad(updated, batch)[0][0] < initial
        dx = np.zeros_like(batch["positions"])
        dx[1, 0] = h
        ep = grad(params, dict(batch, positions=batch["positions"] + dx))[0][1][0]
        em = grad(params, dict(batch, positions=batch["positions"] - dx))[0][1][0]
        np.testing.assert_allclose(-(ep[0] - em[0]) / (2 * h), f[1, 0], rtol=1.e-6, atol=1.e-9)
