"""Gaussian electrostatics and conservative charge response on tiny CPU graphs."""
from itertools import product
import math

import numpy as np
import pytest

jax = pytest.importorskip("jax")
jnp = pytest.importorskip("jax.numpy")
try:
    from jax import enable_x64
except ImportError:
    from jax.experimental import enable_x64

from curator.backends.jax.models.qeq import COULOMB, QEq, build_qeq, coulomb_kernel, equilibrate


@pytest.fixture
def batch():
    with enable_x64():
        yield {
            "positions": jnp.array([[0., 0., 0.], [1., 0., 0.], [.1, .2, .3], [1.1, 0., .2], [0., 0., 0.]]),
            "cell": jnp.zeros((3, 3, 3)).at[1].set(jnp.array([[4., 0., 0.], [.4, 4.5, 0.], [.25, .3, 5.]])),
            "pbc": jnp.array([[False] * 3, [True] * 3, [False] * 3]),
            "n_atoms": jnp.array([2, 2, 0]),
            "atomic_numbers": jnp.array([1, 8, 6, 9, 0]),
            "total_charge": jnp.array([0.5, -1., 0.]),
            "_image_index": jnp.array([0, 0, 1, 1, 2]),
            "_edge_index": jnp.array([[0, 1], [1, 0], [2, 3], [3, 2], [4, 4]]),
            "_cell_shift": jnp.zeros((5, 3), dtype=jnp.int32),
            "graph_mask": jnp.array([True, True, False]),
            "node_mask": jnp.array([True] * 4 + [False]),
            "edge_mask": jnp.array([True] * 4 + [False]),
        }


def test_isolated_and_periodic_kernel_match_independent_pair_sums(batch):
    sigma, shell = 0.6, 3
    kernel = coulomb_kernel(batch, batch["positions"], sigma=sigma, reciprocal_shell=shell)
    expected = np.zeros((5, 5))
    expected[0, 0] = expected[1, 1] = 1 / (math.sqrt(math.pi) * sigma)
    expected[0, 1] = expected[1, 0] = math.erf(1 / (2 * sigma))
    lattice = np.asarray(batch["cell"][1])
    reciprocal = 2 * np.pi * np.linalg.inv(lattice.T)
    positions = np.asarray(batch["positions"])[2:4]
    for h in product(range(-shell, shell + 1), repeat=3):
        if h == (0, 0, 0):
            continue
        k = np.array(h) @ reciprocal
        k2 = np.dot(k, k)
        phase = (positions[:, None] - positions[None, :]) @ k
        expected[2:4, 2:4] += (
            4 * np.pi / np.linalg.det(lattice) * np.exp(-sigma**2 * k2) / k2 * np.cos(phase)
        )
    np.testing.assert_allclose(kernel, COULOMB * expected, rtol=1e-11, atol=1e-12)
    moved = batch["positions"].at[2].add(lattice[1])
    repeated = coulomb_kernel(batch, moved, sigma=sigma, reciprocal_shell=shell)
    np.testing.assert_allclose(kernel, repeated, atol=1e-12)


def test_stationary_constrained_solution_matches_dense_lagrange_system(batch):
    kernel = coulomb_kernel(batch, batch["positions"], sigma=.75, reciprocal_shell=2)
    chi = jnp.array([.65, -.45, .06, .3, 3.])
    eta = jnp.array([1., 2., 3., 4., 2.])
    charge = jax.jit(equilibrate)(kernel, chi, eta, batch)
    for graph, sl in enumerate((slice(2), slice(2, 4))):
        block = np.asarray(kernel[sl, sl]) + np.diag(eta[sl])
        kkt = np.block([[block, np.ones((2, 1))], [np.ones((1, 2)), np.zeros((1, 1))]])
        ref = np.linalg.solve(kkt, np.r_[-chi[sl], batch["total_charge"][graph]])
        np.testing.assert_allclose(charge[sl], ref[:2], atol=1e-13)
    assert charge[-1] == 0.


def test_conservative_forces_local_residual_and_mixed_gradients(batch):
    model = build_qeq({"num_features": 4, "num_interactions": 1, "num_basis": 3,
                        "cutoff": 3., "qeq_reciprocal_shell": 2}, [1, 6, 8, 9], 1.)
    params = model.initialize(31, "float64")
    positions = batch["positions"]
    charges = model.atomic_charge(params, batch, positions)
    np.testing.assert_allclose(
        [charges[:2].sum(), charges[2:4].sum(), charges[-1]], batch["total_charge"], atol=1e-13,
    )
    energy, force = jax.jit(model.predict)(params, batch)
    residual = model.residual_forces(params, batch)
    assert energy[-1] == 0.
    assert np.all(np.isfinite(force)) and np.all(np.isfinite(residual))
    assert np.any(np.abs(residual) > 1e-10)
    for value in (force, residual):
        np.testing.assert_allclose(value[:2].sum(axis=0), 0., atol=1e-12)
        np.testing.assert_allclose(value[2:4].sum(axis=0), 0., atol=1e-12)
        np.testing.assert_array_equal(value[-1], 0.)

    epsilon = 1e-5
    for i in (1, 3):
        plus = model._terms(params, batch, positions.at[i, 0].add(epsilon))
        minus = model._terms(params, batch, positions.at[i, 0].add(-epsilon))
        for k, actual in enumerate((force, residual)):
            fd = -(plus[k].sum() - minus[k].sum()) / (2 * epsilon)
            np.testing.assert_allclose(actual[i, 0], fd, rtol=1e-6, atol=1e-9)

    def force_loss(p, b):
        return jnp.sum(model.predict(p, b)[1] ** 2)

    grads = jax.jit(jax.grad(force_loss))(params, batch)
    assert all(np.isfinite(value).all() for value in grads.values())
    readout = grads["readout.readout_mlp.1.linear.weight"]
    assert np.linalg.norm(readout[:, 1:]) > 1e-12
    updated = {name: value - 1e-4 * grads[name] for name, value in params.items()}
    assert not np.array_equal(updated["atom_embedding.weight"], params["atom_embedding.weight"])


@pytest.mark.parametrize("option", [{"sigma": 0.}, {"reciprocal_shell": 0}, {"hardness_floor": -0.5}])
def test_invalid_charge_hyperparameters(option):
    with pytest.raises(ValueError):
        QEq(**option)


def test_common_electronegativity_uses_graph_charge_in_fp32(batch):
    """Uniform shifts leave the constrained minimizer and all forces unchanged."""
    from curator.backends.jax.tasks.observables import predict

    data = {k: x.astype(jnp.float32) if x.dtype == jnp.float64 else x for k, x in batch.items()}
    model = QEq(num_features=4, num_interactions=1, num_basis=3, cutoff=3., reciprocal_shell=2)
    params = model.initialize(31, "float32")
    key = "readout.readout_mlp.1.linear.bias"

    def evaluate(bias, graph):
        p = {**params, key: params[key].at[1].set(bias)}
        return predict(model, p, graph, outputs=("energy", "atomic_energy", "forces", "virial",
                                                 "atomic_charge", "residual_forces"))

    x = jnp.float32(0.)
    y = jnp.float32(4.)
    run = jax.jit(evaluate)
    a, b = run(x, data), run(y, data)
    for key_name in ("atomic_charge", "forces", "virial", "residual_forces"):
        np.testing.assert_array_equal(a[key_name], b[key_name])
    np.testing.assert_allclose(b["energy"] - a["energy"], y * data["total_charge"], atol=2e-6)
    np.testing.assert_allclose(b["atomic_energy"] - a["atomic_energy"],
                               y * a["atomic_charge"], atol=2e-6)

    def loss(offset, graph):
        values = evaluate(offset, graph)
        return values["energy"].sum() + jnp.square(values["forces"]).sum()

    gradient = jax.jit(jax.grad(loss))
    assert gradient(y, data) == data["total_charge"].sum()
    neutral = dict(data, total_charge=jnp.zeros_like(data["total_charge"]))
    assert gradient(y, neutral) == 0.
    np.testing.assert_array_equal(run(y, neutral)["energy"], run(x, neutral)["energy"])


def test_periodic_virial_includes_change_of_reciprocal_lattice(batch):
    from curator.backends.jax.tasks.observables import predict

    model = QEq(num_features=4, num_interactions=1, num_basis=3, cutoff=3., reciprocal_shell=2)
    params = model.initialize(42, "float64")
    values = predict(model, params, batch, outputs=("atomic_charge", "virial", "stress"))
    for value in values.values():
        assert np.isfinite(value).all()
        np.testing.assert_array_equal(value[-1], 0.)
    np.testing.assert_allclose(values["atomic_charge"][2:4].sum(), -1., atol=1e-13)

    def deform(eps):
        scale = jnp.array([1. + eps, 1., 1.])
        data = {**batch, "cell": batch["cell"] * scale}
        return model.energy(params, data, batch["positions"] * scale)[1]

    h = 1e-5
    derivative = (deform(h) - deform(-h)) / (2 * h)
    np.testing.assert_allclose(values["virial"][1, 0], -derivative, rtol=1e-6)
    volume = np.linalg.det(batch["cell"][1])
    np.testing.assert_allclose(values["stress"][1, 0], derivative / volume, rtol=1e-6)


def test_invalid_boundary_conditions_rejected_before_compilation():
    from types import SimpleNamespace
    from curator.backends.jax.models import check_frames

    for pbc, cell in (([True, False, True], np.eye(3)), ([True] * 3, np.zeros((3, 3)))):
        frame = SimpleNamespace(pbc=np.asarray(pbc), cell=cell)
        with pytest.raises(ValueError, match="3D periodic"):
            check_frames({"name": "qeq"}, [frame])
