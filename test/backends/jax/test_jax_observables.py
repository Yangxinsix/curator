"""Finite differences on a padded batch with independent, non-orthogonal cells."""

from types import SimpleNamespace

import numpy as np
import pytest

jax = pytest.importorskip("jax")
import jax.numpy as jnp
try:
    from jax import enable_x64
except ImportError:
    from jax.experimental import enable_x64

from curator.backends.jax.tasks import observables as obs


class Bonds:
    def atomic_energy(self, k, data, positions):
        i, j = data["_edge_index"].T
        cells = data["cell"][data["_image_index"][i]]
        vectors = positions[j] - positions[i] + jnp.einsum("ei,eij->ej", data["_cell_shift"], cells)
        bonds = k * jnp.square(jnp.square(vectors).sum(axis=1))
        return jnp.zeros(len(positions)).at[i].add(bonds)

    def energy(self, k, data, positions):
        atomic = self.atomic_energy(k, data, positions)
        return jax.ops.segment_sum(atomic, data["_image_index"], len(data["graph_mask"]))


@pytest.fixture
def batch():
    with enable_x64(True):
        yield {
            "positions": np.array([[0.1, 0.2, 0.3], [1.1, 0.7, 0.2], [-0.3, 0.1, 0.],
                                   [0.1, 0.8, -0.8], [0., 0., 0.]]),
            "cell": np.array([[[2., .3, .2], [0, 3., 0], [0, 0, 4.]],
                              [[2., 0., 0.], [0., -3., 0], [0, 0, 4.]], np.zeros((3, 3))]),
            "_image_index": np.array([0, 0, 1, 1, 2]),
            "_domain": np.array([1, 0, 0]),
            "atomic_numbers": np.array([1, 6, 8, 1, 0]),
            "n_atoms": np.array([2, 2, 0]),
            "graph_mask": np.array([True, True, False]),
            "node_mask": np.array([True] * 4 + [False]),
            "_edge_index": np.array([[0, 1], [2, 3]]),
            "_cell_shift": np.array([[-1, 0, 0], [0, 0, 0]]),
            "energy_hessian_probe_vectors": np.arange(30.).reshape(2, 5, 3) / 7,
            "energy_hessian_sample_indices": np.array([[[1, 2], [0, 1]], [[0, 0], [-1, -1]],
                                                       [[-1, -1], [-1, -1]]]),
        }


def test_strain_position_and_cell_finite_differences(batch):
    model = Bonds()
    outputs = ("energy", "atomic_energy", "forces", "stress", "virial")
    k = 0.83
    pred = jax.jit(lambda b: obs.predict(model, k, b, outputs))(batch)
    np.testing.assert_allclose(pred["energy"][:2], pred["atomic_energy"][::2][:2])
    np.testing.assert_allclose(pred["stress"] * 24., -pred["virial"], atol=1.e-13)
    stress = obs.predict(model, k, batch, ("stress",))
    assert set(stress) == {"stress"}
    np.testing.assert_allclose(stress["stress"], pred["stress"])
    for values in pred.values():
        np.testing.assert_array_equal(values[-1], 0.)

    pos = batch["positions"]
    energy = jax.jit(lambda x, c: model.energy(k, {**batch, "cell": c}, x))
    for h in (1.e-3, 1.e-5):
        for atom, axis in np.ndindex(*pos.shape):
            d = np.zeros_like(pos)
            d[atom, axis] = h
            fd = (energy(pos - d, batch["cell"]) - energy(pos + d, batch["cell"])).sum() / (2 * h)
            np.testing.assert_allclose(fd, pred["forces"][atom, axis], atol=6 * h*h)
        for index, (i, j) in enumerate(((0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1))):
            d = np.zeros((3, 3))
            d[i, j] = d[j, i] = h if i == j else h/2
            plus, minus = np.eye(3) + d, np.eye(3) - d
            fd = (energy(pos @ plus, batch["cell"] @ plus)
                  - energy(pos @ minus, batch["cell"] @ minus)) / (2 * h)
            np.testing.assert_allclose(fd, -pred["virial"][:, index], atol=6 * h*h)


def test_hessian_and_matrix_free_projections(batch):
    model = Bonds()
    keys = ("energy_hessian_projected", "energy_hessian_sampled")
    full = obs.predict(model, 0.64, batch, ("energy_hessian", *keys))
    hessian = full["energy_hessian"]
    np.testing.assert_allclose(hessian, hessian.transpose(2, 3, 0, 1))
    np.testing.assert_array_equal(hessian[:2, :, 2:], 0.)
    force = jax.jit(lambda x: obs.predict(model, 0.64, {**batch, "positions": x}, ("forces",))["forces"])
    pos = batch["positions"]
    for atom, axis in np.ndindex(*pos.shape):
        d = np.zeros_like(pos)
        d[atom, axis] = 1.e-5
        fd = (force(pos - d) - force(pos + d)) / 2.e-5
        np.testing.assert_allclose(fd, hessian[atom, axis], atol=6.e-10)

    small = jax.jit(lambda b: obs.predict(model, 0.64, b, keys))(batch)
    product = np.einsum("aibj,pbj->pai", hessian, batch["energy_hessian_probe_vectors"])
    for pred in (full, small):
        np.testing.assert_allclose(pred[keys[0]], product, atol=1.e-12)
        np.testing.assert_allclose(pred[keys[1]][0], hessian[1, 2] + hessian[2, 0])
        np.testing.assert_allclose(pred[keys[1]][1], hessian[0, 1])


def test_mixed_gradients_with_nonperiodic_zero_volume(batch):
    batch["cell"][1] = 0
    model = Bonds()
    outputs = ("forces", "stress", "virial", "energy_hessian", "energy_hessian_projected")

    def quantities(k):
        values = obs.predict(model, k, batch, outputs)
        return jnp.stack([jnp.square(values[name]).sum() for name in outputs])

    k = 1.14
    derivative = jax.jacrev(quantities)(k)
    assert np.all(np.asarray(derivative) > 0)
    fd = (quantities(k + 1.e-5) - quantities(k - 1.e-5)) / 2.e-5
    np.testing.assert_allclose(derivative, fd, rtol=1.e-9)
    pred = obs.predict(model, k, batch, ("stress", "virial"))
    np.testing.assert_array_equal(pred["stress"][1], 0.)
    assert np.linalg.norm(pred["virial"][1]) > 0


def test_domain_calibration_preserves_conservation_and_inverts(batch):
    refs = np.arange(238.).reshape(2, 119) / 10.
    cal = SimpleNamespace(shift=(2.5, -0.4), scale=(1.5, 2.5), atomic_energies=refs)
    keys = ("energy", "atomic_energy", "forces", "stress", "virial", "energy_hessian",
            "energy_hessian_sampled", "energy_hessian_projected")
    raw = obs.predict(Bonds(), 0.66, batch, keys)
    scaled = obs.physical(raw, batch, cal)
    restored = obs.standardized(scaled, batch, cal)
    for key in keys:
        np.testing.assert_allclose(restored[key], raw[key], atol=1.e-13)
    for g, domain in enumerate(batch["_domain"][:2]):
        nodes = np.flatnonzero(batch["_image_index"] == g)
        expected = (raw["energy"][g] * cal.scale[domain] + 2 * cal.shift[domain]
                    + refs[domain, batch["atomic_numbers"][nodes]].sum())
        np.testing.assert_allclose(scaled["energy"][g], expected)
        np.testing.assert_allclose(scaled["atomic_energy"][nodes].sum(), expected)
        np.testing.assert_allclose(scaled["stress"][g], raw["stress"][g] * cal.scale[domain])
        np.testing.assert_allclose(scaled["forces"][nodes], raw["forces"][nodes] * cal.scale[domain])
        assert scaled["atomic_energy"][-1] == 0.


def test_painn_mixed_derivatives_on_padded_periodic_graph(batch):
    from curator.backends.jax.tasks.objectives import objective
    from curator.backends.jax.models.painn import PaiNN

    model = PaiNN(num_features=4, num_interactions=1, num_basis=3, cutoff=3.)
    params = model.initialize(71, np.float64)
    batch["_edge_index"] = np.array([[0, 1], [1, 0], [2, 3], [3, 2], [4, 4]])
    batch["_cell_shift"] = np.array([[-1, 0, 0], [1, 0, 0], [0, 0, 0], [0, 0, 0], [0, 0, 0]])
    batch["edge_mask"] = np.array([True, True, True, True, False])
    batch["targets"] = {
        "forces": np.full_like(batch["positions"], 0.4),
        "stress": np.full((3, 6), -0.3),
        "energy_hessian_projected": np.zeros_like(batch["energy_hessian_probe_vectors"]),
    }
    weights = {key: 1. for key in batch["targets"]}
    cal = SimpleNamespace(shift=0., scale=1.3)

    def evaluate(p, b):
        return objective(model, p, b, cal, weights)[0]

    # A common parameter direction exercises message passing and the readout.
    rng = np.random.default_rng(517)
    direction = jax.tree.map(lambda x: rng.normal(size=x.shape) / 10., params)
    loss_grad = jax.jit(jax.value_and_grad(evaluate))
    _, grad = loss_grad(params, batch)
    derivative = sum(jax.tree.leaves(jax.tree.map(jnp.vdot, grad, direction)))
    h = 1.e-5
    plus = jax.tree.map(lambda p, v: p + h * v, params, direction)
    minus = jax.tree.map(lambda p, v: p - h * v, params, direction)
    fd = (loss_grad(plus, batch)[0] - loss_grad(minus, batch)[0]) / (2 * h)
    assert abs(derivative) > 1.e-8
    np.testing.assert_allclose(derivative, fd, rtol=1.e-7, atol=1.e-10)
