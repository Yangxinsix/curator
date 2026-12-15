"""Exercise the ML-IAP callback without a compiled LAMMPS installation."""

from dataclasses import asdict
from types import SimpleNamespace

import numpy as np
import pytest

jax = pytest.importorskip("jax")

from curator.backends.jax import checkpoint
from curator.backends.jax.lammps import load_unified
from curator.backends.jax.lammps.graph import GraphBuffers
from curator.backends.jax.lammps.payload import export_payload
from curator.backends.jax.models import enable_x64, save_weights
from curator.backends.jax.models.painn import PaiNN
from curator.backends.jax.tasks.calibration import Calibration


@pytest.fixture
def unified(tmp_path):
    with jax.default_device(jax.devices("cpu")[0]), enable_x64():
        model = PaiNN(4, 1, 3, 3.5)
        raw = save_weights(tmp_path / "source.npz", model, model.initialize(31, "float64"),
                           Calibration(shift=-.4, scale=1.6), "float64")
        payload = tmp_path / "potential.npz"
        export_payload(raw, payload, species=["O", "H"])
    return load_unified(payload)


def _step(pairs=2, **kwargs):
    data = SimpleNamespace(
        nlocal=2, nlistatoms=2, natomneigh=2, ntotal=4, npairs=pairs,
        nprocs=1, zero_based_types=True, eflag=3,
        tags=np.array([23, 103, 103, 23]), elems=np.array([0, 1, 1, 0]),
        iatoms=np.array([1, 0]), pair_i=np.arange(pairs) % 2,
        pair_j=2 + np.arange(pairs) % 2,
        rij=np.tile([[1., .2, -.1], [-1., -.2, .1]], (pairs // 2, 1)),
    )
    data.update_pair_forces = lambda f: setattr(data, "edges", f)
    vars(data).update(kwargs)
    return data


def test_weights_are_bound_at_pair_coeff(unified, tmp_path):
    (tmp_path / "potential.npz").unlink()
    data = _step()
    unified.compute_forces(data)
    assert np.isfinite(data.energy) and np.isfinite(data.edges).all()


def test_reuse_grow_and_mask_stale_edges(unified):
    initial = _step()
    unified.compute_forces(initial)
    assert initial.eatoms.shape == (2,)
    np.testing.assert_allclose(initial.energy, initial.eatoms.sum())
    assert initial.edges.shape == (2, 3) and initial.edges.dtype == np.float64
    old = unified.capacity

    larger = _step(8)
    unified.compute_forces(larger)
    assert unified.capacity[1] >= 8 > old[1]
    assert larger.edges.shape == (8, 3)
    capacity = unified.capacity
    empty = _step(0, pair_i=None, pair_j=None, rij=None)
    unified.compute_forces(empty)
    assert not hasattr(empty, "edges") and np.isfinite(empty.energy)
    assert empty.energy != initial.energy

    repeated = _step(iatoms=np.array([0, 1]), eatoms=np.empty(2))
    unified.compute_forces(repeated)
    assert unified.capacity == capacity
    np.testing.assert_allclose(repeated.eatoms, initial.eatoms[::-1], atol=1e-12)
    np.testing.assert_allclose(repeated.edges, initial.edges, atol=1e-12)


@pytest.mark.parametrize("flag", [0, 1, 2])
def test_write_only_requested_outputs(unified, flag):
    data = _step(eflag=flag)
    unified.compute_forces(data)
    assert hasattr(data, "energy") == bool(flag & 1)
    assert hasattr(data, "eatoms") == bool(flag & 2)
    assert np.isfinite(data.edges).all()


def test_cuda_writeback_checks_live_rows_before_scatter():
    """NumPy stands in for the device reductions. No CUDA imports are needed."""
    from curator.backends.jax.lammps.cuda import _write_cuda

    data = _step(eatoms=np.zeros(2))
    data.update_pair_forces_float32 = data.update_pair_forces
    atomic = np.array([1., -3., np.nan], np.float32)
    forces = np.array([[1., 2., 3.], [-1., -2., -3.], [np.nan] * 3], np.float32)
    for array in (atomic, forces):
        saved = array[0].copy()
        array[0] = np.nan
        with pytest.raises(FloatingPointError, match="nonfinite"):
            _write_cuda(np, data, atomic, forces)
        assert not hasattr(data, "energy") and not hasattr(data, "edges")
        assert not data.eatoms.any()
        array[0] = saved
    _write_cuda(np, data, atomic, forces)
    np.testing.assert_array_equal(data.eatoms, [-3., 1.])
    np.testing.assert_array_equal(data.edges, forces[:2])
    assert data.energy == -2.


def test_owner_mapping_is_fresh_even_when_counts_match():
    buf = GraphBuffers(np, ["O", "H"], "float32")
    for kwargs in ({}, {"tags": np.array([103, 23, 23, 103])},
                   {"tags": None, "single_rank_owner_map": np.array([0, 1, 1, 0])}):
        z, ij, dr = buf.pack(_step(**kwargs), (3, 4))
        np.testing.assert_array_equal(z[:2], [8, 1])
        np.testing.assert_array_equal(ij[:2], [[0, 1], [1, 0]])
        assert dr.dtype == np.float32
    _, ij, _ = buf.pack(_step(tags=np.array([103, 23, 103, 23])), (3, 4))
    np.testing.assert_array_equal(ij[:2], [[0, 0], [1, 1]])


@pytest.mark.parametrize("kwargs,error", [
    (dict(nprocs=2), "single MPI"),
    (dict(nlistatoms=1), "all owned"),
    (dict(ntotal=1), "counts"),
    (dict(elems=np.array([-1, 1])), "species"),
    (dict(pair_i=np.array([0, 2])), "central"),
    (dict(pair_j=np.array([0, 4])), "neighbor"),
    (dict(tags=np.array([1, 1, 1, 1])), "unique"),
    (dict(tags=np.array([1, 9, 2, 9])), "no local owner"),
    (dict(single_rank_owner_map=np.array([0, 1, 0, 2])), "periodic owner"),
    (dict(rij=np.zeros((2, 3))), "nonzero"),
])
def test_bad_native_data_fails_before_inference(unified, kwargs, error):
    with pytest.raises(ValueError, match=error):
        unified.compute_forces(_step(**kwargs))


def test_single_domain_tables_have_same_units_as_scalars(tmp_path):
    model = PaiNN(4, 1, 3, 3.5)
    params = model.initialize(42, "float32")
    refs = np.arange(119) * .01
    observations = []
    for cal in [Calibration(.5, 2., atomic_energies=refs),
                Calibration([.5], [2.], atomic_energies=refs[None])]:
        raw = save_weights(tmp_path / "input.npz", model, params, Calibration(), "float32")
        meta = checkpoint.metadata(raw)
        checkpoint.save(raw, dict(meta, calibration=asdict(cal)), params, params, None)
        payload = tmp_path / "model.npz"
        export_payload(raw, payload, species=["O", "H"])
        data = _step()
        load_unified(payload).compute_forces(data)
        observations.append(data)
    for key in ("energy", "eatoms", "edges"):
        np.testing.assert_allclose(getattr(observations[0], key), getattr(observations[1], key))
