"""Compare host and Kokkos-style halo graphs with the same owned-cell graph."""
import numpy as np
import pytest
import torch

from curator.data import properties as p
from curator.layer import GradientOutput, PairwiseDistance
from curator.model import EnsembleModel, NeuralNetworkPotential, Painn
from curator.simulate.lammps_mliap_interface import LAMMPS_MLIAP
from test_descriptor_mliap import descriptor
from test_mliap_boundaries import periodic_graph


def make_ensemble(family, per_atom=True):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(505)
        models = [
            NeuralNetworkPotential(
                Painn(2, 8, 4., num_basis=4) if family == "painn" else descriptor(family),
                [PairwiseDistance()], [GradientOutput()],
            ).double().eval()
            for _ in range(2)
        ]
    return EnsembleModel(models, per_atom_uncertainty=per_atom).eval()


@pytest.mark.parametrize("family", ["painn", "mtp", "nep"])
@pytest.mark.parametrize("halo", [False, True], ids=["host-tags", "kokkos-owners"])
def test_ensemble_force_uncertainty_includes_ghost_endpoints(family, halo):
    adapter = LAMMPS_MLIAP(make_ensemble(family), ["Si", "O"])
    owners = np.array([0, 1, 1, 0], dtype=np.int32)
    data = periodic_graph(owners, exchange=halo)
    scalars, arrays = {}, {}
    data.clear_uncertainties = scalars.clear
    data.set_uncertainty = scalars.__setitem__
    data.clear_uncertainty_arrays = arrays.clear
    data.set_uncertainty_array = arrays.__setitem__
    for step in range(2):
        if step:
            # Same storage dimensions, different ghost owners after a sort.
            owners[:] = [0, 1, 0, 1]
            data.elems[2:] = [0, 1]
            if not halo:
                data.tags[2:] = [71, 15]
        raw_j = data.pair_j.copy()
        expected = adapter.model({
            p.n_atoms: torch.tensor([2]), p.Z: torch.tensor([14, 8]),
            p.n_pairs: torch.tensor([data.npairs]),
            p.edge_idx: torch.tensor(np.stack([data.pair_i, owners[raw_j]], axis=1)),
            p.edge_diff: torch.tensor(data.rij),
        })
        adapter.compute_forces(data)
        assert expected[p.f_sd].item() > 1e-8
        for key in (p.f_sd, p.f_var):
            assert scalars[key] == pytest.approx(expected[key].item(), abs=1e-12, rel=1e-10)
        np.testing.assert_allclose(arrays[p.force_sd_per_atom], expected[p.force_sd_per_atom],
                                   atol=1e-12, rtol=1e-10)
        np.testing.assert_allclose(data.forces[-1], expected[p.edge_forces], atol=1e-12, rtol=1e-10)
        np.testing.assert_array_equal(data.pair_j, raw_j)


@pytest.mark.parametrize("nprocs,reason", [(1, "owner"), (2, "single MPI rank")])
def test_ensemble_refuses_unresolved_force_uncertainty(nprocs, reason):
    adapter = LAMMPS_MLIAP(make_ensemble("painn", per_atom=False), ["Si", "O"])
    data = periodic_graph(np.array([0, 1, 1, 0]), nprocs=nprocs)
    del data.single_rank_owner_map
    with pytest.raises(ValueError, match=reason):
        adapter.compute_forces(data)
    assert not data.forces and not data.calls


@pytest.mark.parametrize("count", [0, 2])
def test_unused_halo_does_not_require_owner_map(count):
    adapter = LAMMPS_MLIAP(make_ensemble("painn"), ["Si", "O"])
    data = periodic_graph(np.array([0, 1, 1, 0]))
    del data.single_rank_owner_map
    data.npairs = count
    data.pair_i = data.pair_i[:count]
    data.pair_j = np.array([1, 0])[:count]
    data.rij = data.rij[:count]
    adapter.compute_forces(data)
    assert np.isfinite(data.energy)


def test_ensemble_cannot_silently_discard_unmapped_endpoint():
    adapter = LAMMPS_MLIAP(make_ensemble("mtp"), ["Si", "O"])
    data = periodic_graph(np.array([0, 1, 1, 0]))
    batch = adapter._prepare_batch(data, use_ghost_exchange=True)
    with pytest.raises(ValueError, match="owned edge endpoints"):
        adapter.model.forward_with_lammps(batch, n_local=2, n_ghost=2)
