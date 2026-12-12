"""ML-IAP edge cases with real CPU potentials and borrowed-array stand-ins."""
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from curator.data import properties as p
from curator.layer import GlobalRescaleShift, GradientOutput, PairwiseDistance
from curator.model import NeuralNetworkPotential, Painn
from curator.model.mtp import MTP
from curator.simulate.lammps_mliap_interface import LAMMPS_MLIAP


def potential(name="painn"):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(3407)
        rep = (Painn(2, 8, 3., num_basis=4) if name == "painn" else
               MTP(species=["Li", "O"], n_max=2, avg_num_neighbors=2.))
        return NeuralNetworkPotential(
            rep, [PairwiseDistance()],
            [GradientOutput(), GlobalRescaleShift(heads=[
                dict(key=p.energy, scale_by=1.5, shift_by=-4.),
            ])],
            model_outputs=[p.energy],
        ).eval()


class BorrowedData(SimpleNamespace):
    """Like Kokkos, expose a writable view with no property setter."""

    @property
    def eatoms(self):
        return self.buffer


@pytest.mark.parametrize("name", ["painn", "mtp"])
@pytest.mark.parametrize("npairs", [0, 1])
def test_small_local_graph(name, npairs):
    model = potential(name)
    diff = torch.tensor([[1.1, .3, -.1]])[:npairs].clone().requires_grad_()
    batch = {
        p.n_atoms: torch.tensor([2]), p.Z: torch.tensor([3, 8]),
        p.edge_idx: torch.tensor([[0, 1]])[:npairs], p.edge_diff: diff,
        p.positions: torch.zeros(2, 3), p.image_idx: torch.tensor([0, 0]),
    }
    original = model.forward_with_lammps(batch, n_local=2, n_ghost=0)
    grad, = torch.autograd.grad(original[p.energy].sum(), diff)
    captured = []
    data = BorrowedData(
        nlocal=2, ntotal=2, npairs=npairs, elems=np.array([0, 1]),
        update_pair_forces=captured.append, energy=123.,
        buffer=np.full(2, np.nan), nlistatoms=2, iatoms=np.array([1, 0]),
    )
    # Empty lists need no pair fields. Native storage may be NULL.
    if npairs:
        data.pair_i = np.array([0])
        data.pair_j = np.array([1])
        data.rij = diff.detach().numpy()
    LAMMPS_MLIAP(model, ["Li", "O"]).compute_forces(data)
    assert data.energy == pytest.approx(original[p.energy].item())
    assert data.eatoms.sum() == pytest.approx(data.energy)
    if not npairs:
        assert not captured and grad.shape == (0, 3)
        return
    assert captured[0].shape == (npairs, 3)
    assert captured[0].dtype == np.float64 and captured[0].flags.c_contiguous
    np.testing.assert_allclose(captured[0], grad.detach().numpy(), atol=1e-6, rtol=1e-5)


@pytest.mark.parametrize("nghost", [0, 2])
@pytest.mark.parametrize("exchange", [True, False])
def test_empty_partition_clears_fields_and_keeps_communication(exchange, nghost):
    adapter = LAMMPS_MLIAP(potential(), ["Li", "O"])
    scalars, arrays = {"stale": 1.}, {"stale": np.ones(1)}
    calls = []

    def communicate(direction):
        def copy(src, dst, width):
            calls.append(direction)
            assert src.shape == dst.shape == (nghost, width)
            dst.copy_(src)
        return copy

    data = SimpleNamespace(
        nlocal=0, ntotal=nghost, npairs=0, nlistatoms=0,
        energy=123., clear_uncertainties=scalars.clear, clear_uncertainty_arrays=arrays.clear,
    )
    if exchange:
        data.forward_exchange = communicate("forward")
        data.reverse_exchange = communicate("reverse")
    adapter.compute_forces(data)
    assert data.energy == 0.
    assert not scalars and not arrays
    assert calls == (["forward", "forward", "reverse"] if exchange else [])


def test_eatoms_follow_neighbor_list_and_detect_short_force_buffer():
    adapter = LAMMPS_MLIAP(potential(), ["Li", "O"])
    captured = []
    data = BorrowedData(
        nlocal=2, ntotal=2, npairs=1, nlistatoms=2,
        iatoms=np.array([1, 0]), buffer=np.full(2, np.nan),
        update_pair_forces=captured.append,
    )
    out = {p.atomic_energy: torch.tensor([3., 4.]), p.edge_forces: torch.zeros(1, 3)}
    adapter._write_core_outputs(data, out, 2)
    np.testing.assert_array_equal(data.eatoms, [4., 3.])
    data.npairs = 2
    with pytest.raises(ValueError, match="edge_forces"):
        adapter._write_core_outputs(data, out, 2)
    assert len(captured) == 1


def test_dtype_and_selected_domain_survive_deployment():
    adapter = LAMMPS_MLIAP(potential().double(), ["Li", "O"], head=1)
    data = SimpleNamespace(
        nlocal=2, ntotal=2, npairs=1, elems=np.array([0, 1]),
        pair_i=np.array([0]), pair_j=np.array([1]), rij=np.ones((1, 3)),
    )
    batch = adapter._prepare_batch(data, use_ghost_exchange=False)
    assert batch[p.edge_diff].dtype == torch.float64
    assert batch[p.domain].tolist() == [1]
    assert batch[p.domain_atom].tolist() == [1, 1]
