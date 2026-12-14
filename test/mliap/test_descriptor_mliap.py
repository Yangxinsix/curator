"""No running LAMMPS required. Exercise the Python ML-IAP adapter on CPU."""
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from curator.data import properties as p
from curator.data.properties import HeadConfig
from curator.layer import GlobalRescaleShift, GradientOutput, PairwiseDistance
from curator.model.base import NeuralNetworkPotential
from curator.model.ace import ACE
from curator.model.cace import CACE
from curator.model.dpa4c import DPA4C
from curator.model.mtp import MTP
from curator.model.nep import NEP
from curator.simulate.lammps_mliap_interface import LAMMPS_MLIAP


def descriptor(model):
    if model == "ace":
        return ACE(species=["O", "Si"], n_max=2, l_max=1, correlation=2, avg_num_neighbors=2.)
    if model == "cace":
        return CACE(species=["O", "Si"], embedding_dim=2, num_raw_radial=2, num_radial=2,
                    readout_hidden_features=[6], avg_num_neighbors=2.)
    if model == "dpa4c":
        return DPA4C(species=["O", "Si"], channels=8, n_radial=4, readout_hidden_features=[96] * 3)
    if model == "mtp":
        return MTP(species=["O", "Si"], n_max=2, avg_num_neighbors=2.)
    return NEP(species=["O", "Si"], l_max=2, n_max_radial=1, n_max_angular=1,
               basis_size_radial=1, basis_size_angular=1, avg_num_neighbors=2.)


@pytest.mark.parametrize("name", ["mtp", "nep", "ace", "cace", "dpa4c"])
@pytest.mark.parametrize("count", [0, 1, 2])
def test_descriptor_mliap_keeps_ghost_species_but_only_local_energy(name, count):
    torch.manual_seed(32)
    representation = descriptor(name)
    with torch.no_grad():
        representation.atomic_bias.fill_(1.3)
    calibration = GlobalRescaleShift([
        HeadConfig(key=p.energy, is_atomwise=True, atomwise_key=p.atomic_energy,
                   scale_by=1.7, shift_by=None, per_species_shift={"Si": -.5, "O": 1.2})
    ])
    model = NeuralNetworkPotential(
        representation, [PairwiseDistance()],
        [GradientOutput(model_outputs=[p.forces, p.virial]), calibration],
        model_outputs=[p.energy, p.atomic_energy]
    ).eval()
    diff = torch.tensor([[1.1, .3, -.1], [-.1, 1.4, .5]])[:count].clone().requires_grad_()
    batch = {
        p.n_atoms: torch.tensor([1]), p.Z: torch.tensor([14, 8, 14]),
        p.edge_idx: torch.tensor([[0, 1], [0, 2]])[:count], p.edge_diff: diff,
        p.positions: torch.zeros(3, 3), p.image_idx: torch.tensor([0, 0, 0]),
    }
    # Use the unconverted energy derivative as an independent oracle.
    original = model.forward_with_lammps(batch, n_local=1, n_ghost=2)
    grad, = torch.autograd.grad(original[p.energy].sum(), diff)
    captured = []
    data = SimpleNamespace(
        nlocal=1, ntotal=3, npairs=count, elems=np.array([0, 1, 0]),
        pair_i=np.zeros(count, dtype=int), pair_j=np.array([1, 2])[:count],
        rij=diff.detach().numpy(), update_pair_forces=captured.append,
    )
    deployed = LAMMPS_MLIAP(model, ["Si", "O"])
    deployed.compute_forces(data)
    assert data.eatoms.shape == (1,)
    assert data.energy == pytest.approx(original[p.energy].item())
    if count:
        np.testing.assert_allclose(captured[0], grad.detach().numpy(), atol=1e-6, rtol=1e-5)
    else:
        assert not captured and grad.shape == (0, 3)
    data.elems = data.elems[:1]
    with pytest.raises(ValueError, match="ghost atoms"):
        deployed.compute_forces(data)
