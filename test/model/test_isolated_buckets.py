"""Zero directed edges are valid for both training and validation."""

import pytest
import torch
from ase import Atoms
from ase.calculators.singlepoint import SinglePointCalculator
from ase.io import write

from curator.data import AtomsDataModule, properties as p
from curator.data.datamodule import MultiDomainDataModule
from curator.layer import GradientOutput, PairwiseDistance
from curator.model.base import NeuralNetworkPotential
from curator.model.mace import MACE
from curator.model.mtp import MTP
from curator.model.nep import NEP
from curator.model.nequip import Nequip
from curator.model.painn import Painn
from curator.train import ModelOutput
from curator.train.reduction import loss_fn


def _data(tmp_path, *, pair=False):
    hydrogen = Atoms("H")
    hydrogen.calc = SinglePointCalculator(hydrogen, forces=[[.1, float("nan"), -.1]])
    oxygen = Atoms("OO", positions=[[0., 0., 0.], [1., 0., 0.]]) if pair else Atoms("O")
    oxygen.calc = SinglePointCalculator(oxygen, energy=.2)
    path = tmp_path / ("pair.traj" if pair else "isolated.traj")
    write(path, [hydrogen, oxygen] * 2)
    dm = AtomsDataModule(
        datapath=str(path), cutoff=2., batch_size=2, val_batch_size=2, num_workers=0,
        num_train=2, num_val=2, train_val_split="sequential", shuffle=False, batching="auto",
        default_dtype=torch.float64, pin_memory=False,
    )
    dm.setup()
    return dm


@pytest.mark.parametrize("name", ["painn", "mace", "nequip", "mtp", "nep"])
def test_isolated_auto_buckets_have_finite_objectives(tmp_path, name):
    dm = _data(tmp_path)
    assert dm._statistics().avg_num_neighbors == 0.
    assert dm._get_avg_num_neighbors() == 1.
    common = dict(species=["H", "O"], cutoff=2.)
    layers = dict(num_interactions=2, num_features=4, num_basis=3, lmax=1)
    if name == "painn":
        rep = Painn(cutoff=2., num_interactions=2, num_features=4, num_basis=3)
    elif name == "mace":
        rep = MACE(**common, **layers, correlation=2, radial_MLP=[6])
    elif name == "nequip":
        rep = Nequip(**common, **layers, radial_mlp_width=6)
    elif name == "mtp":
        rep = MTP(**common, avg_num_neighbors="auto", n_max=2)
    else:
        rep = NEP(**common, avg_num_neighbors="auto", l_max=2, num_neurons=4)
    model = NeuralNetworkPotential(
        rep, [PairwiseDistance()], [GradientOutput(model_outputs=[p.energy, p.forces])],
    ).double()
    model.initialize_modules(dm)
    outputs = [ModelOutput(key, torch.nn.MSELoss()) for key in (p.energy, p.forces)]
    for stage, loader in [("train", dm.train_dataloader()), ("val", dm.val_dataloader())]:
        batch = next(iter(loader))
        assert batch["edge_mask"].numel() == 0
        pred = model.train(stage == "train")(batch)
        losses, counts = loss_fn(outputs, pred, batch, stage)
        assert counts[f"{stage}_energy_loss"] == 1
        assert counts[f"{stage}_forces_loss"] == 2
        assert torch.isfinite(pred[p.energy]).all()
        assert not pred[p.forces].count_nonzero()
        loss = losses[f"{stage}_total_loss"]
        assert torch.isfinite(loss)
        if stage == "train":
            gradients = torch.autograd.grad(loss, tuple(model.parameters()))
            assert all(torch.isfinite(g).all() for g in gradients)


def test_isolated_domain_does_not_raise_fractional_neighbor_mean(tmp_path):
    isolated = _data(tmp_path)
    mixed = _data(tmp_path, pair=True)
    assert mixed._get_avg_num_neighbors() == pytest.approx(2 / 3)
    for dm, expected in [(isolated, 1.), (mixed, 2 / 3)]:
        domains = MultiDomainDataModule({"isolated": isolated, "second": dm})
        assert domains._get_avg_num_neighbors() == pytest.approx(expected)
        assert domains.build_contexts(["energy"])["global"].avg_num_neighbors == pytest.approx(expected)
    assert isolated._statistics().avg_num_neighbors == 0.
