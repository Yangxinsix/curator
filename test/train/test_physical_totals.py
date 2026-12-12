"""Validation statistics in physical units, independent of training weights."""

from datetime import timedelta
from unittest.mock import patch

import pytest
import torch
from torch import distributed as dist, nn

from curator.data import properties as p
from curator.layer import GlobalRescaleShift
from curator.model.lit_module import LitNNP
from curator.train import ModelOutput, PerAtomMAE, PerSpeciesMAE, SpeciesBalancedLoss
from curator.train.model_output import DistillOutput
from curator.train.reduction import EpochSummary


def _task(outputs):
    task = LitNNP(nn.Linear(1, 1), outputs, torch.optim.Adam)
    task.rescale_layers = []
    return task.eval()


def test_physical_values_match_metrics_ignore_weights_and_keep_domains_separate():
    outputs = [
        ModelOutput("E", nn.MSELoss(), prediction_property=p.energy, target_property=p.energy),
        ModelOutput("F", nn.MSELoss(), prediction_property=p.forces, target_property="reference_forces",
                    metrics={"mae": PerSpeciesMAE(p.Z, "F")}, loss_weight=100.),
        ModelOutput("V", nn.MSELoss(), prediction_property=p.virial, target_property=p.virial,
                    metrics={"mae": PerAtomMAE(p.n_atoms, "V")}),
        DistillOutput("teacher", None, p.energy, "teacher_energy", only_train=True),
    ]
    task = _task(outputs)
    head = p.HeadConfig(key=p.energy, scale_by=2., shift_by=0.5, atomwise_normalization=False)
    task.rescale_layers = [GlobalRescaleShift([head])]
    batch = {
        p.n_atoms: torch.tensor([2, 1, 2, 1]), p.Z: torch.tensor([1, 8, 1, 6, 0, 0]),
        p.image_idx: torch.tensor([0, 0, 1, 2, 2, 3]),
        "graph_mask": torch.tensor([True, True, False, True]),
        "node_mask": torch.tensor([True, True, True, True, False, False]),
        "weight": torch.tensor([0.5, 0., 10., 10.]), "domain_weight": torch.full((4,), 0.25),
        "masks": {
            p.energy: torch.tensor([True, False, True, False]),
            p.virial: torch.tensor([True, True, True, False]),
            "reference_forces": torch.tensor([True, True, True, False]),
            p.forces: torch.zeros(4, dtype=torch.bool),
        },
        p.energy: torch.tensor([3., 99., 99., 99.]),
        "reference_forces": torch.zeros(6, 3),
        p.virial: torch.full((4, 6), float("nan")),
    }
    batch["reference_forces"][0, 1] = float("nan")
    batch[p.virial][0, :2] = torch.tensor([2., 4.])
    batch[p.virial][1, 3] = 3.
    pred = {
        p.energy: torch.tensor([7., 0., 0., 0.], requires_grad=True),
        p.forces: torch.tensor([[1., 99., -3.], [2., 4., 0.], [2., 0., -1.]] + [[99.] * 3] * 3),
        p.virial: torch.zeros(4, 6),
    }
    expected = {
        "E": (4., 16., 1), ("E", "pa"): (2., 4., 1),
        "F": (13., 35., 8), ("F", 1): (7., 15., 5), ("F", 8): (6., 20., 3),
        "V": (9., 29., 3), ("V", "pa"): (6., 14., 3),
    }
    for domain in (0, 0, 1):
        losses, counts, metrics = task._step(dict(pred), batch, "val", domain)
        assert losses["val_E_loss"].item() == pytest.approx(0.5 * 0.25 * (4. / 2.)**2)
        assert counts["val_F_loss"] == 8
        assert metrics["val_F_mae_H"].item() == pytest.approx(7 / 5)
        assert metrics["val_V_mae_pa"].item() == pytest.approx(2.)
    assert task._summary("val", 1).physical_totals() == expected
    assert task._summary("val", 0).physical_totals() == {
        key: tuple(2 * x for x in values) for key, values in expected.items()
    }


def test_no_metrics_no_training_work_and_no_valid_observations():
    output = ModelOutput(p.energy, nn.MSELoss(), loss_weight=0.)
    task = _task([output])
    batch = {p.n_atoms: torch.tensor([1, 3]), p.energy: torch.tensor([float("nan"), 8.]),
             "graph_mask": torch.tensor([True, False])}
    task._step({p.energy: torch.ones(2)}, batch, "train", None)
    training = task._summary("train", None)
    assert training.physical is None and training.physical_totals() == {}
    task._step({p.energy: torch.ones(2)}, batch, "val", None)
    summary = task._summary("val", None)
    assert summary.physical_totals() == {p.energy: (0., 0., 0), (p.energy, "pa"): (0., 0., 0)}
    # Weights of zero do not remove measured values from physical metrics.
    task._step({p.energy: torch.ones(2)}, {**batch, "graph_mask": torch.ones(2, dtype=torch.bool)}, "val", None)
    assert summary.physical_totals()[p.energy] == (7., 49., 1)


def _distributed_totals(rank, rendezvous):
    dist.init_process_group("gloo", rank=rank, world_size=2, init_method=rendezvous,
                            timeout=timedelta(seconds=30))
    try:
        outputs = [
            ModelOutput(p.forces, SpeciesBalancedLoss()),
            ModelOutput(p.energy, nn.MSELoss()),
            ModelOutput(p.virial, nn.MSELoss(), per_atom_loss=True),
        ]
        batch = {p.n_atoms: torch.tensor([1]), p.Z: torch.tensor([1 if rank == 0 else 8]),
                 p.image_idx: torch.tensor([0]), p.forces: torch.zeros(1, 3)}
        if rank == 0:
            batch[p.energy] = torch.tensor([3.])
        pred = {p.energy: torch.tensor([5.]), p.forces: torch.full((1, 3), rank + 1.),
                p.virial: torch.zeros(1, 6)}
        summary = EpochSummary(outputs, "val")
        with patch.object(dist, "all_reduce", wraps=dist.all_reduce) as reduce:
            for output in outputs:
                output.calculate_metrics(pred, batch, "val", physical=summary.physical)
            assert reduce.call_count == 0
            totals = summary.physical_totals()
            assert totals == summary.physical_totals()
            assert reduce.call_count == 1
        assert totals == {
            p.energy: (2., 4., 1), (p.energy, "pa"): (2., 4., 1),
            p.forces: (9., 15., 6), (p.forces, 1): (3., 3., 3), (p.forces, 8): (6., 12., 3),
            p.virial: (0., 0., 0), (p.virial, "pa"): (0., 0., 0),
        }
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_gloo_available(), reason="CPU Gloo not installed")
def test_two_ranks_use_one_collective_for_disjoint_elements_and_missing_targets(tmp_path):
    torch.multiprocessing.spawn(_distributed_totals, args=((tmp_path / "gloo").as_uri(),), nprocs=2)
