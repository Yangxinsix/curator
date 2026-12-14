"""Single directed edges distinguish vector orientation from message flow."""

import numpy as np
import pytest

jax = pytest.importorskip("jax")
import jax.numpy as jnp

from curator.backends.jax import ops
from curator.backends.jax.models.descriptors import geometry


def _batch():
    return {
        "positions": np.array([[.325, .29, .23], [3.83, .82, .46], [0, 0, 0]], np.float32),
        "cell": np.array([[[4, .12, .03], [0, 5, 0], [0, 0, 6]], np.zeros((3, 3))], np.float32),
        "atomic_numbers": np.array([1, 8, 0], np.int32),
        "n_atoms": np.array([2, 0], np.int32),
        "_image_index": np.array([0, 0, 1], np.int32),
        "_edge_index": np.array([[0, 1], [1, 0], [2, 2]], np.int32),
        "_cell_shift": np.array([[-1, 0, 0], [1, 0, 0], [0, 0, 0]], np.int32),
        "edge_mask": np.array([True, False, False]),
        "node_mask": np.array([True, True, False]),
    }


def test_edge_orientation_masks_and_cell_derivatives():
    batch = _batch()
    positions = batch["positions"]
    vector = np.array([-.495, .41, .2])
    i, j, delta = ops.edge_vectors(batch, positions)
    np.testing.assert_array_equal(i, [0, 1, 2])
    np.testing.assert_array_equal(j, [1, 0, 2])
    np.testing.assert_allclose(delta, [vector, -vector, np.zeros(3)], atol=2.e-7)

    # Descriptors expose a zero vector and finite safe distance for padding.
    _, _, masked, distance, active = geometry(batch, positions)
    np.testing.assert_array_equal(masked[1:], 0)
    np.testing.assert_array_equal(distance[1:], 1)
    np.testing.assert_array_equal(active, batch["edge_mask"])
    _, _, axis, length, valid = ops.edge_directions(batch, positions, mask_nodes=True)
    np.testing.assert_array_equal(valid, batch["edge_mask"])
    np.testing.assert_allclose(axis[0] * length[0], vector, atol=2.e-7)
    assert np.isfinite(axis).all()
    inactive = dict(batch, node_mask=np.array([True, False, False]))
    assert not ops.edge_directions(inactive, positions, mask_nodes=True)[-1].any()
    np.testing.assert_array_equal(
        ops.edge_directions(inactive, positions, mask_nodes=False)[-1], batch["edge_mask"]
    )

    def bond_energy(r, cells):
        _, _, _, length, valid = ops.edge_directions(dict(batch, cell=cells), r, mask_nodes=True)
        return jnp.where(valid, length[:, 0] ** 2 / 2, 0).sum()

    grad, cell_gradient = jax.grad(bond_energy, argnums=(0, 1))(positions, batch["cell"])
    np.testing.assert_allclose(grad, [-vector, vector, np.zeros(3)], atol=2.e-7)
    np.testing.assert_allclose(cell_gradient[0, 0], -vector, atol=2.e-7)
    np.testing.assert_array_equal(cell_gradient[1], 0)
    assert np.isfinite(jax.hessian(bond_energy)(positions, batch["cell"])).all()


def test_self_image_in_second_graph_and_conservative_reduction():
    batch = _batch()
    batch.update(
        _edge_index=np.array([[1, 1]], np.int32),
        _cell_shift=np.array([[1, -1, 0]], np.int32),
        _image_index=np.array([0, 1, 2], np.int32),
        n_atoms=np.array([1, 1, 0], np.int32),
        cell=np.array([np.eye(3), 2 * np.eye(3), np.zeros((3, 3))], np.float32),
        edge_mask=np.ones(1, bool),
    )

    def energy(k, graph, positions):
        _, j, vector = ops.edge_vectors(graph, positions)
        atomic = jnp.zeros(3).at[j].add((vector ** 2).sum(axis=1))
        atomic += k * (positions ** 2).sum(axis=1)
        return ops.sum_per_graph(atomic, graph)

    values, forces = ops.energy_and_forces(energy, .5, batch)
    expected = .5 * (batch["positions"] ** 2).sum(axis=1) + [0, 8, 0]
    np.testing.assert_allclose(values, expected, rtol=1.e-6)
    np.testing.assert_allclose(forces, -batch["positions"], atol=3.e-7)


def _model(name):
    if name == "painn":
        from curator.backends.jax.models.painn import PaiNN
        return PaiNN(num_features=3, num_interactions=1, num_basis=3, cutoff=2.5)
    common = dict(species=(1, 8), avg_num_neighbors=1., cutoff=2.5)
    if name == "mtp":
        from curator.backends.jax.models.mtp import MTP
        return MTP(**common, n_max=2, max_rank=1, max_correlation=2)
    common.update(num_interactions=1, num_basis=3, lmax=1)
    if name == "esen":
        from curator.backends.jax.models.esen import ESEN
        return ESEN(**common, feature_dim=3)
    pytest.importorskip("e3nn_jax")
    if name == "nequip":
        from curator.backends.jax.models.nequip import NequIP
        return NequIP(**common, num_features=(3, 2), radial_mlp_width=3, type_embed_num_features=3)
    from curator.backends.jax.models.mace import MACE
    return MACE(**common, num_features=3, correlation=2, radial_MLP=(3,))


@pytest.mark.parametrize("name, receiver", [
    ("painn", 0), ("mtp", 0), ("esen", 0), ("nequip", 0), ("mace", 1),
])
def test_only_receiver_changes_when_one_edge_is_enabled(name, receiver):
    model = _model(name)
    params = model.initialize(42, np.float32)
    batch = _batch()
    atomic = jax.jit(model.atomic_energy)
    isolated = atomic(params, dict(batch, edge_mask=np.zeros(3, bool)), batch["positions"])
    directed = atomic(params, batch, batch["positions"])
    # The masked reverse edge connects two real atoms. Enabling it by mistake
    # would cause both atomic energies to change.
    changed, = np.nonzero(np.asarray(directed - isolated))
    np.testing.assert_array_equal(changed, [receiver])
    np.testing.assert_array_equal(directed[2], 0)
