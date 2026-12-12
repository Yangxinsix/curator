import pytest
import torch
from torch import nn
from torchmetrics.regression import MeanAbsoluteError, MeanSquaredError

from curator.data import properties as p
from curator.data.atoms_data import AtomsData
from curator.data.collate_atoms_data import collate_atoms_data
from curator.train import PerAtomMAE, PerSpeciesMAE, StructureBalancedLoss, VectorHuberLoss
from curator.train.model_output import DistillOutput, ModelOutput
from curator.train.reduction import combine_losses
from curator.train.train import loss_fn, move_batch


def samples():
    return [
        AtomsData({p.n_atoms: torch.tensor([2]), p.Z: torch.tensor([1, 8])},
                  {p.energy: torch.tensor([3.]), p.forces: torch.ones(2, 3)}, "A", weight=0.5),
        AtomsData({p.n_atoms: torch.tensor([1]), p.Z: torch.tensor([1])},
                  {p.forces: torch.tensor([[2., 2., 2.]])}, "A", weight=2.),
        AtomsData({p.n_atoms: torch.tensor([3]), p.Z: torch.tensor([1, 1, 1])},
                  {p.energy: torch.tensor([-1.])}, "A", weight=3.),
    ]


def outputs():
    return [
        ModelOutput(p.energy, nn.MSELoss(), per_atom_loss=True,
                    metrics={"mae": MeanAbsoluteError(), "rmse": MeanSquaredError(squared=False)}),
        ModelOutput(p.forces, nn.MSELoss(), loss_weight=100., metrics={"mae": MeanAbsoluteError()}),
    ]


def predict(batch, x):
    return {p.energy: x * batch[p.n_atoms], p.forces: x * batch[p.Z][:, None].expand(-1, 3)}


def test_missing_graph_label_is_not_a_zero_label():
    target = collate_atoms_data(samples()[:2])
    output = ModelOutput(p.energy, nn.MSELoss())
    loss, count = output.calculate_loss({p.energy: torch.tensor([3., 4.])}, target)
    assert count == 1 and loss == 0
    assert move_batch(target, "cpu")["targets"][p.energy] is target[p.energy]


def test_missing_target_zero_weights_padding_and_nonfinite_components():
    batch = collate_atoms_data(samples())
    batch["domain_weight"] = torch.full((3,), 0.25)
    batch["graph_mask"] = torch.tensor([True, True, False])
    batch["node_mask"] = torch.tensor([True, False, True, False, False, False])
    batch[p.forces][0, 1] = float("nan")
    x = torch.tensor(1., requires_grad=True)
    out = outputs()
    losses, counts = loss_fn(out, predict(batch, x), batch, "train")
    assert counts["train_energy_loss"] == 1
    assert counts["train_forces_loss"] == 5
    assert losses["train_energy_loss"].item() == pytest.approx(.25 * .5 * .5**2)
    assert losses["train_forces_loss"].item() == pytest.approx(100 * .25 * 2 * 3 / 5)
    losses["train_total_loss"].backward()
    assert x.grad.item() == pytest.approx(-60.125)
    batch["weight"].zero_()
    loss, count = out[1].calculate_loss(predict(batch, x), batch)
    assert loss == 0 and count == 5


def test_different_label_patterns_and_padded_microbatches_preserve_loss_and_gradient():
    def compute(parts):
        x = torch.tensor(1.1, dtype=torch.float64, requires_grad=True)
        out = outputs()
        reduced = []
        for part in parts:
            batch = collate_atoms_data(part)
            reduced.append(loss_fn(out, predict(batch, x), batch, "train"))
        losses, counts = combine_losses(reduced, "train")
        assert counts["train_energy_loss"] == 2 and counts["train_forces_loss"] == 9
        losses["train_total_loss"].backward()
        return losses, x.grad

    full, grad = compute([samples()])
    split, split_grad = compute([[s] for s in samples()])
    torch.testing.assert_close(split, full)
    torch.testing.assert_close(split_grad, grad)


@pytest.mark.parametrize("loss_fn", [nn.MSELoss(), nn.HuberLoss(), VectorHuberLoss(), StructureBalancedLoss()])
def test_empty_objectives_keep_zero_gradient(loss_fn):
    batch = collate_atoms_data(samples())
    batch["graph_mask"] = torch.zeros(3, dtype=torch.bool)
    x = torch.tensor(1., requires_grad=True)
    out = ModelOutput(p.forces, loss_fn)
    loss, count = out.calculate_loss(predict(batch, x), batch)
    assert count == 0 and loss == 0
    assert out.accumulate_loss() == 0
    loss.backward()
    assert x.grad == 0


def test_metrics_ignore_padding_and_sample_weights():
    batch = collate_atoms_data(samples())
    batch["graph_mask"] = torch.tensor([True, True, False])
    batch["weight"].zero_()
    pred = predict(batch, torch.tensor(1.))
    out = outputs()
    assert out[0].calculate_metrics(pred, batch, "val")["val_energy_mae"] == 1.
    assert out[1].calculate_metrics(pred, batch, "val")["val_forces_mae"].item() == pytest.approx(8/3)
    pa = ModelOutput(p.energy, metrics={"mae": PerAtomMAE(p.n_atoms, p.energy)})
    species = ModelOutput(p.forces, metrics={"mae": PerSpeciesMAE(p.Z, p.forces)})
    assert pa.calculate_metrics(pred, batch, "val")["val_energy_mae_pa"] == .5
    assert species.calculate_metrics(pred, batch, "val")["val_forces_mae_H"] == .5


def test_teacher_labels_do_not_inherit_experimental_masks():
    batch = collate_atoms_data(samples())
    batch["teacher_energy"] = batch[p.energy].clone()
    teacher = DistillOutput("distill", None, p.energy, "teacher_energy")
    loss, count = teacher.calculate_loss(predict(batch, torch.tensor(1.)), batch)
    assert count == 3
    assert loss.item() == pytest.approx((.5 + 2 + 3 * 16) / 3)


def test_sample_indices_select_weights_masks_and_normalization():
    batch = collate_atoms_data(samples())
    out = ModelOutput(p.energy, nn.MSELoss(), per_atom_loss=True, sample_indices=[2, 1])
    loss, count = out.calculate_loss(predict(batch, torch.tensor(1.)), batch)
    assert count == 1 and loss.item() == pytest.approx(3 * (4/3)**2)
