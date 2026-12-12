"""Only physical observations contribute to validation scores and training."""
import pytest
import torch
from torch import nn
from torchmetrics.regression import MeanAbsoluteError

from curator.core.validation import summarize
from curator.data import properties as p
from curator.data.collate_atoms_data import _collate_tensor_property
from curator.train import ModelOutput, StructureBalancedLoss
from curator.train.reduction import EpochSummary


@pytest.mark.parametrize("sizes", [(1,), (1, 1, 1, 1), (2, 1)])
def test_hessian_counts_and_gradient_are_independent_of_batch_packing(sizes):
    blocks = [torch.ones(n, 3, n, 3) for n in sizes]
    reference = _collate_tensor_property(p.energy_hessian, blocks)
    batch = {p.n_atoms: torch.tensor(sizes), p.energy_hessian: reference}
    pred = {p.energy_hessian: torch.zeros_like(reference, requires_grad=True)}
    out = ModelOutput(p.energy_hessian, nn.MSELoss(), metrics={"mae": MeanAbsoluteError()})
    loss, count = out.calculate_loss(pred, batch)
    expected = 9 * sum(n ** 2 for n in sizes)
    assert count == expected and loss.item() == 1.
    loss.backward()
    torch.testing.assert_close(pred[p.energy_hessian].grad, -2 * reference / expected)
    summary = EpochSummary([out], "val")
    metrics = out.calculate_metrics(pred, batch, "val", physical=summary.physical)
    assert metrics["val_energy_hessian_mae"] == 1.
    scores = summarize({"default": summary.physical_totals()})
    assert scores["val_energy_hessian_component_count_global"] == expected
    assert scores["val_energy_hessian_mae_global"] == scores["val_energy_hessian_rmse_global"] == 1.


def test_dense_hessian_masks_both_axes_and_keeps_valid_components():
    # Two real atoms, a masked atom within the same graph, a missing label,
    # and one dummy graph. Invalid entries have deliberately large errors.
    y = torch.full((5, 3, 5, 3), 100.)
    y[:2, :, :2] = 2.
    y[1, 0, 0, 1] = torch.nan
    batch = {
        "reference": y, "masks": {"reference": torch.tensor([True, False, True])},
        p.n_atoms: torch.tensor([3, 1, 1]), p.image_idx: torch.tensor([0, 0, 0, 1, 2]),
        "graph_mask": torch.tensor([True, True, False]),
        "node_mask": torch.tensor([True, True, False, True, True]),
        "weight": torch.tensor([.5, 1., 1.]),
    }
    pred = {p.energy_hessian: torch.zeros_like(y, requires_grad=True)}
    out = ModelOutput("H", nn.MSELoss(), prediction_property=p.energy_hessian, target_property="reference")
    loss, count = out.calculate_loss(pred, batch)
    assert count == 35 and loss.item() == 2.
    loss.backward()
    grad = pred[p.energy_hessian].grad
    assert torch.isfinite(grad).all()
    assert torch.equal(grad != 0, y == 2.)
    summary = EpochSummary([out], "val")
    out.calculate_metrics(pred, batch, "val", physical=summary.physical)
    assert summary.physical_totals()["H"] == (70., 140., 35)


def test_dense_hessian_row_sampling_preserves_column_graphs():
    y = torch.ones(3, 3, 3, 3)
    y[2, :, 2, :] = 2.
    batch = {p.n_atoms: torch.tensor([2, 1]), p.energy_hessian: y}
    pred = {p.energy_hessian: torch.zeros_like(y)}
    out = ModelOutput(p.energy_hessian, nn.MSELoss(), sample_indices=[2, 0])
    loss, count = out.calculate_loss(pred, batch)
    assert count == 27 and loss.item() == 2.
    balanced = ModelOutput(p.energy_hessian, StructureBalancedLoss(nn.MSELoss(reduction="none")))
    loss, count = balanced.calculate_loss(pred, batch)
    assert count == 2 and loss.item() == 2.5


def test_hessian_without_graph_metadata_is_one_structure():
    y = torch.ones(2, 3, 2, 3)
    out = ModelOutput(p.energy_hessian, nn.MSELoss())
    loss, count = out.calculate_loss({p.energy_hessian: torch.zeros_like(y)}, {p.energy_hessian: y})
    assert count == 36 and loss.item() == 1.


@pytest.mark.parametrize("options", [
    {"loss_fn": nn.MSELoss(), "loss_weight": 0.},
    {"loss_fn": None},
    {"loss_fn": nn.MSELoss(), "sample_indices": [0]},
])
@pytest.mark.parametrize("cell", [torch.zeros(3, 3), torch.full((3, 3), torch.nan)])
def test_stress_validation_rejects_invalid_volume_even_when_loss_skips_it(options, cell):
    out = ModelOutput("S", prediction_property=p.stress, target_property="reference", **options)
    pred = {p.stress: torch.zeros(2, 6)}
    batch = {p.n_atoms: torch.tensor([2, 1]), "reference": torch.ones(2, 6),
             p.cell: torch.cat([torch.eye(3), cell])}
    out.calculate_loss(pred, batch)
    summary = EpochSummary([out], "val")
    with pytest.raises(ValueError, match="nonzero cell volume"):
        out.calculate_metrics(pred, batch, "val", physical=summary.physical)
    assert summary.physical_totals()["S"] == (0., 0., 0)


def test_stress_validation_rejects_missing_cell_for_real_labels():
    out = ModelOutput(p.stress, loss_weight=0.)
    batch = {p.n_atoms: torch.tensor([2]), p.stress: torch.ones(1, 6)}
    summary = EpochSummary([out], "val")
    with pytest.raises(ValueError, match="nonzero cell volume"):
        out.calculate_metrics({p.stress: torch.zeros(1, 6)}, batch, "val", physical=summary.physical)


@pytest.mark.parametrize("mask", ["label", "graph", "nan"])
def test_zero_volume_without_valid_stress_does_not_block_physical_metrics(mask):
    out = ModelOutput(p.stress, nn.MSELoss(), loss_weight=0.)
    batch = {p.n_atoms: torch.tensor([2, 1]), p.stress: torch.ones(2, 6),
             p.cell: torch.stack([torch.eye(3), torch.zeros(3, 3)])}
    if mask == "label":
        batch["masks"] = {p.stress: torch.tensor([True, False])}
    elif mask == "graph":
        batch["graph_mask"] = torch.tensor([True, False])
    else:
        batch[p.stress][1] = torch.nan
    summary = EpochSummary([out], "val")
    out.calculate_metrics({p.stress: torch.zeros(2, 6)}, batch, "val", physical=summary.physical)
    assert summary.physical_totals()[p.stress] == (6., 6., 6)


@pytest.mark.parametrize("online", [False, True])
def test_sampled_hessian_validation_reuses_student_rows_in_physical_units(online):
    from curator.data import collate_atoms_data
    from curator.layer import EnergyHessianOutput, GlobalRescaleShift
    from curator.layer._energy_hessian import EnergyHessianSample
    from curator.model.lit_module import LitNNP
    from curator.train.model_output import DistillOutput

    # The first graph samples four of six allowed Cartesian rows. The
    # second is missing its offline teacher, and the last has just three rows.
    def label(n):
        return 4. * torch.eye(n * 3).reshape(n, 3, n, 3)

    key = "teacher_energy_hessian"
    batch = collate_atoms_data([
        {p.n_atoms: torch.tensor([3]), key: label(3)},
        {p.n_atoms: torch.tensor([2])},
        {p.n_atoms: torch.tensor([1]), key: label(1)},
    ])
    batch["keep"] = torch.tensor([True, False, True, True, True, True])
    x = torch.arange(18.).reshape(6, 3).requires_grad_()
    student = EnergyHessianOutput(
        num_samples=4, mask_key="keep", vectorize=False,
        model_outputs=[p.energy_hessian_sampled, p.energy_hessian_sample_indices],
    ).eval()
    pred = student({p.positions: x, p.forces: -6. * x, p.n_atoms: batch[p.n_atoms], "keep": batch["keep"]})
    out = DistillOutput(
        "sampled", "in_memory" if online else None,
        student_property=p.energy_hessian_sampled, teacher_property=key, teacher_output_property=p.energy_hessian,
        sample_index_key=p.energy_hessian_sample_indices, sample_fn=EnergyHessianSample(mask_key="keep"),
        metrics={"mae": MeanAbsoluteError()}, only_train=False,
    )
    task = LitNNP(nn.Linear(1, 1), [out], torch.optim.Adam).eval()
    if online:
        class Teacher(nn.Module):
            def forward(self, data):
                return {p.energy_hessian: label(6)}
        out._teacher_state["model"] = Teacher()
        task.rescale_layers = []
    else:
        scale = GlobalRescaleShift([p.HeadConfig(key=p.energy, scale_by=2.)])
        scale.energy_derivatives = [p.energy_hessian_sampled]
        task.rescale_layers = [scale]
        out.bind_rescale_layers(task.rescale_layers)
    rng = torch.get_rng_state()
    losses, counts, metrics = task._step(pred, batch, "val", None)
    assert torch.equal(torch.get_rng_state(), rng)
    count = 57 if online else 33
    rows = 11 if online else 7
    assert counts["val_sampled_loss"] == count
    assert losses["val_sampled_loss"].item() == pytest.approx(rows * (4 if online else 1) / count)
    assert metrics["val_sampled_mae"].item() == pytest.approx(2 * rows / count)
    assert task._summary("val", None).physical_totals()["sampled"] == (2 * rows, 4 * rows, count)
