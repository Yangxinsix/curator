"""ASE and single-frame graph checks with independent packed-batch references."""

import os

import numpy as np
import pytest
from ase import Atoms
from ase.calculators.calculator import PropertyNotImplementedError

jax = pytest.importorskip("jax")

from curator.backends.jax.calculator import JaxCalculator
from curator.backends.jax.data import Frame, collate
from curator.backends.jax.data import live
from curator.backends.jax.models import enable_x64, save_weights
from curator.backends.jax.models.painn import PaiNN
from curator.backends.jax.tasks.calibration import Calibration
from curator.backends.jax.tasks.observables import physical, predict
from curator.core.batching import Bucket
from curator.native import neighbor_list


def weights(tmp_path, dtype):
    m = PaiNN(num_features=5, num_interactions=1, num_basis=4, cutoff=2.)
    with enable_x64(dtype == "float64"):
        p = m.initialize(12, dtype)
        return save_weights(tmp_path / "model.npz", m, p, Calibration(shift=.3, scale=1.2), dtype)


def crystal():
    return Atoms("OH2", positions=[[.2, 0., 0.], [1., .1, 0.], [4., .2, 0.]],
                 pbc=True, cell=[[7., 0., 0.], [1., 8., 0.], [0., -.3, 7.]])


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_ase_painn_matches_packed_energies_forces_and_stress(tmp_path, dtype):
    calc = JaxCalculator(weights(tmp_path, dtype), device="cpu")
    atoms = crystal()
    atoms.calc = calc
    atoms.info["energy"] = ["ignore", "reference", "labels"]
    for x in (4., 7.6, 3.4):
        atoms.positions[2, 0] = x
        reference = atoms.copy()
        reference.info.clear()
        frame = Frame.from_atoms(reference, 2.)
        with enable_x64(dtype == "float64"):
            graph = collate([frame], [Bucket(2, 4, 8)], dtype)
            graph = jax.device_put(graph, calc.device)
            expected = physical(predict(calc.model, calc.params, graph, ["energy", "forces", "stress"]),
                                graph, calc.calibration)
        tol = 2.e-6 if dtype == "float32" else 1.e-12
        np.testing.assert_allclose(atoms.get_stress(), expected["stress"][0], atol=tol)
        np.testing.assert_allclose(atoms.get_forces(), expected["forces"][:3], atol=tol)
        np.testing.assert_allclose(atoms.get_potential_energy(), expected["energy"][0], atol=tol)
        assert atoms.get_potential_energy(force_consistent=True) == atoms.get_potential_energy()
    atoms.info["total_charge"] = np.array([.25])
    atoms.get_potential_energy()
    assert "total_charge" not in calc.check_state(atoms)
    atoms.info["total_charge"][0] = .5
    assert "total_charge" in calc.check_state(atoms)
    atoms.pbc = False
    atoms.set_cell([0., 0., 0.])
    with pytest.raises(PropertyNotImplementedError, match="volume"):
        atoms.get_stress()
    assert np.isfinite(atoms.get_forces()).all()


def test_reject_cuda_search_for_host_model(tmp_path):
    with pytest.raises(ValueError, match="CUDA"):
        JaxCalculator(weights(tmp_path, "float32"), device="cpu", neighbor_backend="cuda")


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_static_device_layout_with_cpu_search(monkeypatch, dtype):
    # Test device packing and FP32 image correction in a CPU-only installation.
    device = jax.devices("cpu")[0]

    def host_search(xyz, requests, *, cell, pbc, capacities):
        graph, = neighbor_list(np.asarray(xyz), requests, cell=np.asarray(cell), pbc=pbc, capacities=capacities)
        return (jax.device_put(graph, device),), graph.counts[None]
    monkeypatch.setattr(live, "checked_graphs", host_search)
    atoms = crystal()
    atoms.positions[0] += 200 * atoms.cell[0]
    atoms.info["total_charge"] = [.25]
    with enable_x64(dtype == "float64"), jax.default_device(device):
        a, cap = live.live_batch(atoms, {"cutoff": 2.}, dtype, 0, device=device, capacity=12)
        b, _ = live.live_batch(atoms, {"cutoff": 2.}, dtype, 0, device=None, capacity=12)
        assert cap == 12
        for key in a:
            np.testing.assert_array_equal(a[key], b[key])


@pytest.mark.skipif(os.getenv("CURATOR_TEST_CUDA") != "1", reason="requires a CUDA device")
def test_cuda_growth_and_readback(tmp_path):
    path = weights(tmp_path, "float32")
    cuda = JaxCalculator(path, device="gpu", neighbor_backend="cuda")
    cpu = JaxCalculator(path, device="cpu")
    atoms = crystal()
    cuda._size, cuda._capacity = len(atoms), 1
    for x in (4., 7.6, 3.4):
        atoms.positions[2, 0] = x
        # Compare the two search paths at the same FP32 matmul precision.
        with jax.default_matmul_precision("highest"):
            for calc in (cpu, cuda):
                calc.calculate(atoms, ["stress"])
        for key in cpu.results:
            np.testing.assert_allclose(cuda.results[key], cpu.results[key], atol=5.e-6, rtol=5.e-5)
