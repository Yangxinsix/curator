"""Tensor-product force tests on periodically translated and isolated atoms."""

import numpy as np
import pytest
from ase import Atoms

jax = pytest.importorskip("jax")
e3nn = pytest.importorskip("e3nn_jax")
try:
    from jax import enable_x64
except ImportError:
    from jax.experimental import enable_x64

from curator.backends.jax.models.allegro import Allegro, build_allegro
from curator.backends.jax.data import Frame, collate
from curator.backends.jax.models.equivariant import tensor_product
from curator.backends.jax.models.nequip import build_nequip
from curator.core.batching import Bucket


@pytest.mark.parametrize("degree,ell,out,channels", [
    (0, 0, 0, 1), (0, 1, 1, 1), (2, 0, 2, 4),
    (1, 1, 0, 1), (2, 2, 0, 4), (3, 3, 0, 1),
])
def test_scalar_coupling_and_both_derivatives(degree, ell, out, channels):
    # NequIP shares one harmonic across channels. Allegro uses one per channel.
    rng = np.random.default_rng(31)
    a = rng.normal(size=(7, 4, 2 * degree + 1))
    b = rng.normal(size=(7, channels, 2 * ell + 1))
    cotangent = rng.normal(size=(7, 4, 2 * out + 1))
    cg = e3nn.clebsch_gordan(degree, ell, out) * np.sqrt(2 * out + 1)

    def couple(left, right):
        return tensor_product(left, right, degree, ell, out)

    @jax.jit
    def evaluate(left, right, grad):
        value, backward = jax.vjp(couple, left, right)
        return value, *backward(grad)

    with enable_x64():
        actual = evaluate(a, b, cotangent)
    db = np.einsum("eck,eci,ijk->ecj", cotangent, a, cg)
    expected = (
        np.einsum("eci,ecj,ijk->eck", a, b, cg),
        np.einsum("eck,ecj,ijk->eci", cotangent, b, cg),
        db if channels == 4 else db.sum(axis=1, keepdims=True),
    )
    for value, reference in zip(actual, expected, strict=True):
        np.testing.assert_allclose(value, reference, rtol=1.e-13, atol=1.e-13)


@pytest.fixture(params=["nequip", "allegro"])
def model(request):
    if request.param == "allegro":
        return build_allegro(
            dict(cutoff=1.8, feature_dim=6, num_features=3, lmax=2,
                 num_interactions=2, num_basis=4, radial_mlp_width=8),
            [1, 8], 2.0,
        )
    return build_nequip(
        dict(
            cutoff=1.8, num_features=[4, 3, 2], lmax=2, num_interactions=2,
            num_basis=4, radial_mlp_width=8, readout_mlp_hidden_layers_depth=1,
        ),
        [1, 8], 2.0,
    )


def _batch():
    molecule = Frame.from_atoms(
        Atoms("HHO", positions=[[0, 0, 0], [.8, 0, 0], [3.5, .7, .4]],
              cell=[4, 5, 6], pbc=[True, False, False]),
        cutoff=1.8,
    )
    isolated = Frame.from_atoms(Atoms("O"), cutoff=1.8)
    assert molecule.shifts.any()
    return collate([molecule, isolated], [Bucket(4, 7, 12)], "float64")


def test_equivariance_forces_and_update(model):
    with enable_x64():
        batch = _batch()
        params = model.initialize(3407, "float64")
        assert {name: v.shape for name, v in params.items()} == model.shapes()
        targets = model.lora_targets()
        assert {targets[k] for k in targets if k.startswith("readout.")} == {"readout"}
        assert "embedding.weight" not in targets
        assert all(params[k].ndim == 2 for k in targets)
        predict = jax.jit(model.predict)
        energies, forces = predict(params, batch)
        np.testing.assert_allclose(forces.sum(axis=0), 0.0, atol=1e-11)
        np.testing.assert_array_equal(forces[3:], 0.0)
        np.testing.assert_array_equal(energies[2:], 0.0)
        # Also route all padded edges to a real atom with a nonzero shift.
        padded = {k: v.copy() for k, v in batch.items()}
        padded["_edge_index"][~batch["edge_mask"]] = [0, 1]
        padded["_cell_shift"][~batch["edge_mask"]] = [1, 0, 0]
        rotation, _ = np.linalg.qr(np.random.default_rng(42).normal(size=(3, 3)))
        for transform in (rotation, -rotation):
            moved = dict(
                padded, positions=batch["positions"] @ transform + .4,
                cell=batch["cell"] @ transform,
            )
            energy, force = predict(params, moved)
            np.testing.assert_allclose(energy, energies, atol=1e-11)
            np.testing.assert_allclose(force, forces @ transform, atol=1e-11)

        delta = np.zeros_like(batch["positions"])
        delta[2, 1] = 1e-6
        plus, minus = [
            predict(params, dict(batch, positions=batch["positions"] + sign * delta))[0][0]
            for sign in (1, -1)
        ]
        np.testing.assert_allclose((minus - plus) / 2e-6, forces[2, 1], rtol=1e-6, atol=1e-9)

        def force_loss(p, b):
            return (model.predict(p, b)[1] ** 2).sum()

        value, grad = jax.jit(jax.value_and_grad(force_loss))(params, batch)
        assert all(np.isfinite(v).all() for v in grad.values())
        assert np.linalg.norm(grad["interactions.0.out.2e.weight"]) > 1e-10
        updated = {k: params[k] - 1e-6 * grad[k] for k in params}
        assert (predict(updated, batch)[1] ** 2).sum() < value


def test_nequip_parity_and_widths():
    config = dict(num_features=3, num_interactions=4, lmax=1)
    full = build_nequip(config, [1, 8], 2.0)
    natural = build_nequip(dict(config, parity=False), [1, 8], 2.0)
    assert "interactions.1.out.1e.weight" in full.shapes()
    assert "interactions.1.out.1e.weight" not in natural.shapes()
    with pytest.raises(ValueError, match="num_features"):
        build_nequip(dict(num_features=[3]), [1, 8], 2.0)
    with pytest.raises(ValueError, match="species"):
        build_nequip(config, [1, 1], 2.0)


def test_center_locality_and_angular_response(model):
    """Allegro sees only the center's star, NequIP also sees a second shell."""
    with enable_x64():
        params = model.initialize(3408, "float64")
        atomic = jax.jit(model.atomic_energy)

        def atomic_energies(a, b):
            atoms = Atoms("OHH", positions=[(0, 0, 0), a, b])
            frame = Frame.from_atoms(atoms, cutoff=model.cutoff)
            batch = collate([frame], [Bucket(2, 5, 8)], "float64")
            values = np.asarray(atomic(params, batch, batch["positions"]))
            np.testing.assert_array_equal(values[3:], 0.0)
            return values[:3]

        # H-H does not enter the cutoff, and O-H lengths stay fixed.
        right = atomic_energies((1.4, 0, 0), (0, 1.4, 0))
        straight = atomic_energies((1.4, 0, 0), (-1.4, 0, 0))
        assert abs(right.sum() - straight.sum()) > 1e-12

        # Only atom 1 is directly bonded to the center.
        near = atomic_energies((1, 0, 0), (1.9, 0, 0))
        far = atomic_energies((1, 0, 0), (2.4, 0, 0))
        if isinstance(model, Allegro):
            assert near[0] == far[0]
        else:
            assert abs(near[0] - far[0]) > 1e-12


@pytest.mark.parametrize("field", ["backbone", "pretrained_path", "feature_layer", "type_map"])
def test_allegro_rejects_torch_options(field):
    with pytest.raises(ValueError, match=field):
        build_allegro({field: "external"}, [1], 1.0)


def test_zero_capacity_edges_and_unknown_species(model):
    frame = Frame.from_atoms(Atoms("H"), cutoff=model.cutoff)
    batch = collate([frame], [Bucket(2, 2, 0)], "float32")
    params = model.initialize(3409, "float32")
    predict = jax.jit(model.predict)
    energy, forces = predict(params, batch)
    assert np.isfinite(energy).all()
    np.testing.assert_array_equal(forces, 0)
    batch["atomic_numbers"][0] = 6
    assert np.isnan(predict(params, batch)[0][0])
