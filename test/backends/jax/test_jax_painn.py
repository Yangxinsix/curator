"""Numerical contract for the optional CPU JAX backend."""

import numpy as np
import pytest
from ase import Atoms

jax = pytest.importorskip("jax")
pytest.importorskip("optax")
try:
    from jax import enable_x64
except ImportError:
    from jax.experimental import enable_x64

from curator.backends.jax.data import Frame, collate
from curator.backends.jax.models.painn import PaiNN
from curator.backends.jax.tasks.calibration import Calibration
from benchmarks.jax_parity import compare_torch
from curator.core.batching import Bucket


def _batch(dtype):
    # A partial-periodic molecule with a translated atom, plus an isolated atom.
    frame = Frame.from_atoms(
        Atoms("HHO", positions=[[0, 0, 0], [1, 0, 0], [3.8, .9, -.3]],
              cell=[4.1, 5., 6.], pbc=[True, False, False]),
        cutoff=3.8,
    )
    frame.targets.update(energy=-1.7, forces=np.arange(9).reshape(3, 3) / 9.0)
    frame.targets["forces"][1, 2] = np.nan
    frame.weight = 0.7
    atom = Frame.from_atoms(Atoms("He"), cutoff=3.8)
    atom.targets["energy"] = 0.4
    atom.weight = 2.0
    return collate([frame, atom], [Bucket(4, 7, 24)], dtype)


@pytest.mark.parametrize("dtype", ["float64", "float32"])
def test_painn_force_loss_and_update(dtype):
    import torch
    from curator.model import Painn

    with torch.random.fork_rng(devices=[]), enable_x64(dtype == "float64"):
        torch.manual_seed(3407)
        torch_model = Painn(2, 8, 3.8, num_basis=6).to(dtype=getattr(torch, dtype))
        compare_torch(
            _batch(dtype), torch_model, PaiNN(8, 2, 6, 3.8), Calibration(-0.31, 1.73),
            **({"atol": 1e-5, "rtol": 1e-4} if dtype == "float32" else {}),
        )
