"""Compare Cartesian edge gradients with position and strain derivatives."""

import numpy as np
import pytest

jax = pytest.importorskip("jax")
import jax.numpy as jnp

from curator.backends.jax import ops
from curator.backends.jax.lammps.kernel import make_kernel
from curator.backends.jax.models import MultiDomain, enable_x64, model_from_spec
from curator.backends.jax.models.painn import PaiNN
from curator.backends.jax.models.qeq import QEq
from curator.backends.jax.tasks import observables
from curator.backends.jax.tasks.calibration import Calibration


_MODELS = {
    "painn": dict(num_features=4, num_basis=3, num_interactions=2),
    "mace": dict(num_features=3, num_basis=3, num_interactions=1, lmax=1, correlation=2, radial_MLP=[4]),
    "nequip": dict(num_features=3, num_basis=3, num_interactions=2, lmax=1, radial_mlp_width=4),
    "dpa4c": dict(channels=8, n_radial=4, readout_hidden_features=[8]),
    "mtp": dict(n_max=2, max_rank=1, max_correlation=2),
    "nep": dict(n_max_radial=1, n_max_angular=1, basis_size_radial=2, basis_size_angular=2,
                l_max=2, num_neurons=4),
    "allegro": dict(num_features=3, num_basis=3, num_interactions=1, lmax=1, radial_mlp_width=4,
                    feature_dim=4),
    "esen": dict(feature_dim=4, num_basis=3, num_interactions=1, lmax=1),
}


@pytest.mark.parametrize("name", _MODELS)
def test_edge_derivatives_match_periodic_position_and_strain_gradients(name):
    if name in {"mace", "nequip", "nep", "allegro", "dpa4c"}:
        pytest.importorskip("e3nn_jax")
    # Two images of the same neighbor and both self images. Self images
    # contribute to the virial even though the net force on their owner is zero.
    pos = np.array([[.12, .13, .22], [1.8, .46, .12]])
    cell = np.array([[2.2, .11, .02], [0., 7., 0.], [0., 0., 8.]])
    edges = np.array([[0, 1], [1, 0], [0, 1], [1, 0], [0, 0], [0, 0], [1, 1], [1, 1]], np.int32)
    shifts = np.zeros((len(edges), 3), np.int32)
    shifts[:, 0] = [0, 0, -1, 1, 1, -1, 1, -1]
    batch = dict(
        atomic_numbers=np.array([1, 8], np.int32), positions=pos, cell=cell[None],
        _edge_index=edges, _cell_shift=shifts, _image_index=np.zeros(2, np.int32),
        _domain=np.zeros(1, np.int32), n_atoms=np.array([2], np.int32),
        graph_mask=np.ones(1, bool), node_mask=np.ones(2, bool), edge_mask=np.ones(len(edges), bool),
    )
    cal = Calibration(shift=-.4, scale=2.3, atomic_energies=np.arange(119) * .17)
    with enable_x64(True):
        model = model_from_spec(dict(name=name, representation=dict(cutoff=2.4, **_MODELS[name]),
                                     domains=["default"], species=[1, 8], avg_num_neighbors=4.))
        params = model.initialize(3407, np.float64)

        @jax.jit
        def reference(p, graph):
            keys = ("energy", "atomic_energy", "forces", "virial")
            return observables.physical(observables.predict(model, p, graph, keys), graph, cal)

        expected = jax.device_get(reference(params, batch))
        i, j = edges.T
        dr = pos[j] - pos[i] + shifts @ cell
        # Poison unused capacity, including an edge with real endpoints.
        padded_edges = np.vstack((edges, [[0, 1], [-1000, 876]])).astype(np.int32)
        padded_dr = np.vstack((dr, dr[0], [np.inf, np.nan, -np.inf]))
        z = np.array([1, 8, -111, 567], np.int32)
        apply = make_kernel(model, cal)
        outputs = apply(params, z, padded_edges, padded_dr, np.int32(2), np.int32(len(i)))
        atomic, pair = jax.device_get(outputs)
    assert atomic.dtype == pair.dtype == np.float64
    np.testing.assert_array_equal(atomic[2:], 0)
    np.testing.assert_array_equal(pair[len(i):], 0)
    force = np.zeros_like(pos)
    np.add.at(force, i, pair[:len(i)])
    np.add.at(force, j, -pair[:len(i)])
    virial = -dr.T @ pair[:len(i)]
    virial = .5 * (virial + virial.T)
    voigt = virial[(0, 1, 2, 1, 0, 0), (0, 1, 2, 2, 2, 1)]
    np.testing.assert_allclose(atomic[:2], expected["atomic_energy"], rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(atomic.sum(), expected["energy"][0], rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(force, expected["forces"], rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(voigt, expected["virial"][0], rtol=1e-11, atol=1e-11)


@pytest.mark.parametrize("cuda,version,affected", [
    (False, "0.12.0", False),
    (True, "0.4.35", False),  # This JAX predates the compiler_options keyword.
    (True, "0.12.0", True),
    (True, "0.12.0.1", True),
    (True, "0.12.1", False),
])
def test_gemm_workaround_is_local_to_affected_cuda_executables(monkeypatch, cuda, version, affected):
    import jaxlib

    monkeypatch.setattr(jaxlib, "__version__", version)
    monkeypatch.setattr(jax, "jit", lambda fn, **kwargs: kwargs)
    options = make_kernel(PaiNN(), Calibration(), cuda=cuda)
    expected = {"compiler_options": {"xla_gpu_experimental_gemm_fusion_v2": False}}
    assert options == (expected if affected else {})


def test_dynamic_counts_reuse_one_trace_and_keep_directed_edge_order():
    class Springs:
        traces = 0

        def atomic_energy(self, params, batch, positions):
            self.traces += 1
            assert "cell" not in batch and "_cell_shift" not in batch
            i, j, dr = ops.edge_vectors(batch, positions)
            k = params["spring"] * batch["atomic_numbers"][j]
            return jnp.zeros(positions.shape[0], dtype=dr.dtype).at[i].add(k * (dr**2).sum(1) / 2)

    model = Springs()
    apply = make_kernel(model, Calibration(scale=2., shift=.5))
    params = {"spring": np.float32(.25)}
    z = np.array([1, 8, -200], np.int32)
    edges = np.array([[1, 0], [0, 1], [123, 456]], np.int32)
    dr = np.array([[1., 2., -1.], [-1., -2., 1.], [np.nan] * 3], np.float32)
    for n, count in ((2, 2), (1, 0), (2, 0), (2, 2)):
        atomic, pair = jax.device_get(apply(params, z, edges, dr, np.int32(n), np.int32(count)))
        assert atomic.dtype == pair.dtype == np.float32
        if count:
            np.testing.assert_allclose(pair[:2], dr[:2] * np.array([[.5], [4.]]))
            np.testing.assert_allclose(atomic, [12.5, 2., 0.])
        else:
            np.testing.assert_allclose(atomic[:n], .5)
        np.testing.assert_array_equal(atomic[n:], 0)
        np.testing.assert_array_equal(pair[count:], 0)
    assert model.traces == 1


def test_zero_edge_capacity_matches_masked_neighbors():
    model = PaiNN(num_features=4, num_interactions=1, num_basis=3)
    params = model.initialize(42, np.float32)
    apply = make_kernel(model, Calibration())
    z = np.array([1, 8], np.int32)

    def isolated(numbers, capacity):
        return apply(params, numbers, np.zeros((capacity, 2), np.int32),
                     np.zeros((capacity, 3), np.float32), np.int32(len(numbers)), np.int32(0))

    atomic, pair = isolated(z, 0)
    assert pair.shape == (0, 3)
    np.testing.assert_allclose(atomic, isolated(z, 3)[0], atol=1e-6)
    empty, padding = isolated(z[:0], 3)
    assert empty.shape == (0,)
    np.testing.assert_array_equal(padding, 0)


def test_reject_nonlocal_models_and_domain_selection():
    with pytest.raises(ValueError, match="QEq"):
        make_kernel(QEq(), Calibration())
    with pytest.raises(ValueError, match="single-domain"):
        make_kernel(MultiDomain(PaiNN(), ("a", "b")), Calibration())
    with pytest.raises(ValueError, match="single-domain"):
        make_kernel(PaiNN(), Calibration(atomic_energies=np.ones((2, 119))))


def test_precomputed_edges_cannot_silently_disable_position_gradients():
    batch = {"_edge_index": jnp.array([[0, 1]]), "_edge_difference": jnp.ones((1, 3))}
    with pytest.raises(ValueError, match="Position gradients"):
        jax.grad(lambda x: ops.edge_vectors(batch, x)[2].sum())(jnp.zeros((2, 3)))
