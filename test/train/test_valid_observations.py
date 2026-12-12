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


class LinearModel(nn.Module):
    """Minimal shared parameter so objective and optimizer updates are explicit."""
    def __init__(self):
        super().__init__()
        self.x = nn.Parameter(torch.tensor(1.))

    def forward(self, batch):
        return predict(batch, self.x)


def model():
    from curator.model.base import NeuralNetworkPotential

    result = NeuralNetworkPotential(LinearModel(), model_outputs=[p.energy, p.forces])
    result._initialized = True
    return result


def fit(batch_size, accumulation, *, graph_mask=None):
    from functools import partial
    from torch.utils.data import DataLoader
    from pytorch_lightning import Trainer
    from curator.model.lit_module import LitNNP
    from curator.train import ExponentialMovingAverage

    def collate(samples):
        batch = collate_atoms_data(samples)
        if graph_mask is not None:
            batch["graph_mask"] = graph_mask
        return batch

    data = DataLoader(samples(), batch_size=batch_size, collate_fn=collate)
    task = LitNNP(model(), outputs(), partial(torch.optim.AdamW, lr=.001, weight_decay=.2))
    ema = ExponentialMovingAverage(decay=0.5)
    trainer = Trainer(
        accelerator="cpu", devices=1, logger=False, enable_checkpointing=False,
        enable_progress_bar=False, enable_model_summary=False, max_epochs=1,
        num_sanity_val_steps=0, accumulate_grad_batches=accumulation, callbacks=[ema],
    )
    trainer.fit(task, data, data)
    return task.model.representation.x, trainer.callback_metrics, ema.ema.num_updates


@pytest.mark.parametrize("batch_size,accumulation", [(1, 3), (2, 3)])
def test_lightning_accumulation_and_epoch_metrics_match_full_batch(batch_size, accumulation):
    full, full_metrics, updates = fit(3, 1)
    split, split_metrics, split_updates = fit(batch_size, accumulation)
    assert updates == split_updates == 1
    assert full != 1.
    torch.testing.assert_close(full, split)
    for stage in ("train", "val"):
        for suffix in ("energy_loss", "forces_loss", "energy_mae", "energy_rmse", "forces_mae", "total_loss"):
            key = f"{stage}_{suffix}"
            torch.testing.assert_close(full_metrics[key], split_metrics[key])
        assert split_metrics[f"{stage}_energy_count"] == 2
        assert split_metrics[f"{stage}_forces_count"] == 9


@pytest.mark.parametrize("interval", [1, 2])
def test_managed_empty_window_and_short_tail_count_only_real_updates(tmp_path, interval):
    from functools import partial
    from torch.utils.data import DataLoader
    from curator.config_utils import read_user_config
    from curator.model.lit_module import LitNNP
    from curator.train import ExponentialMovingAverage
    from curator.train.management import make_trainer

    def train_batch(items):
        batch = collate_atoms_data(items)
        batch["graph_mask"] = batch[p.n_atoms] == 3
        return batch

    def val_batch(items):
        batch = collate_atoms_data(items)
        # First completed window leaves x = 1, an exact match. The short
        # final window updates x and must not replace the earlier best.
        batch[p.forces].copy_(predict(batch, torch.tensor(1.))[p.forces])
        return batch

    config = read_user_config({
        "run_path": str(tmp_path), "device": "cpu", "monitor": "val_forces_rmse_global",
        "trainer": {"accelerator": "cpu", "logger": False, "max_epochs": 1,
                    "enable_progress_bar": False, "enable_model_summary": False,
                    "num_sanity_val_steps": 1, "accumulate_grad_batches": 2, "val_check_interval": interval},
    })
    task = LitNNP(model(), outputs(), partial(torch.optim.AdamW, lr=.001, weight_decay=.2))
    task.save_configuration(config)
    trainer, run = make_trainer(config.trainer)
    trainer.fit(task, DataLoader(samples(), batch_size=1, collate_fn=train_batch),
                DataLoader(samples(), batch_size=3, collate_fn=val_batch))
    ema = next(c for c in trainer.callbacks if isinstance(c, ExponentialMovingAverage))
    assert (run.batches, trainer.global_step, run.updates, ema.ema.num_updates) == (3, 2, 1, 1)
    checks = 2 if interval == 1 else 1
    assert run.state.last_validation == checks and run.state.best_validation == 1
    assert run.state.best == 0 and run.state.bad_epochs == checks - 1
    checkpoint = trainer.checkpoint_callback
    best = torch.load(checkpoint.best_model_path, map_location="cpu", weights_only=False)
    last = torch.load(checkpoint.last_model_path, map_location="cpu", weights_only=False)
    assert best["global_step"] == 1 and last["global_step"] == 2
    assert best["callbacks"][run.state_key]["updates"] == 0
    assert last["callbacks"][run.state_key]["updates"] == 1


def test_lightning_no_observations_no_adamw_decay_or_ema_step():
    x, metrics, updates = fit(3, 1, graph_mask=torch.zeros(3, dtype=torch.bool))
    assert x == 1. and updates == 0
    assert metrics["train_total_loss"] == 0


def test_tmptrain_callback_and_missing_validation():
    from curator.train import train

    network = model()
    data = [collate_atoms_data(samples())]
    records = []
    for validation in (None, [], data):
        train(network, outputs(), torch.optim.SGD(network.parameters(), lr=1e-5),
              train_loader=data, val_loader=validation, device="cpu", num_epochs=1,
              on_validation_end=lambda m, i, loss: records.append((m, i, loss)))
    assert len(records) == 1
    network_at_validation, epoch, losses = records[0]
    assert network_at_validation is network and epoch == 0
    assert losses["num_obs"] == 11
    assert losses["Total_loss"] == losses["energy_loss"] + losses["forces_loss"]


def _ddp_worker(rank, rendezvous):
    import torch.distributed as dist

    dist.init_process_group("gloo", rank=rank, world_size=2, init_method=rendezvous)
    try:
        distributed = torch.nn.parallel.DistributedDataParallel(LinearModel())
        local = collate_atoms_data(samples()[:1] if rank == 0 else samples()[1:])
        # One rank has no valid forces. All ranks must still participate.
        local["masks"][p.forces].fill_(rank == 0)
        losses, count = loss_fn(outputs(), distributed(local), local, "train")
        losses["train_total_loss"].backward()
        assert count["train_energy_loss"] == 2
        assert count["train_forces_loss"] == 6
        batch = collate_atoms_data(samples())
        batch["masks"][p.forces][1:] = False
        reference = LinearModel()
        expected, _ = loss_fn(outputs(), reference(batch), batch, "train", sync=False)
        expected["train_total_loss"].backward()
        torch.testing.assert_close(losses, expected)
        torch.testing.assert_close(distributed.module.x.grad, reference.x.grad)
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not torch.distributed.is_available() or not torch.distributed.is_gloo_available(),
                    reason="CPU distributed backend unavailable")
def test_ddp_means_and_gradients_match_serial(tmp_path):
    torch.multiprocessing.spawn(
        _ddp_worker, args=((tmp_path / "gloo").as_uri(),), nprocs=2,
    )


def test_combined_cycle_domains_sum_objectives_and_keep_validation_sizes():
    from functools import partial
    from types import SimpleNamespace

    from pytorch_lightning import LightningDataModule, Trainer
    from pytorch_lightning.utilities.combined_loader import CombinedLoader
    from torch.utils.data import DataLoader

    from curator.model.lit_module import LitNNP

    def collate_domain(items, weight):
        batch = collate_atoms_data(items)
        batch["domain_weight"] = torch.full((len(items),), weight)
        return batch

    class Domains(LightningDataModule):
        def __init__(self):
            super().__init__()
            self.domain_modules = {
                "A": SimpleNamespace(val_dataset=samples()[:1]),
                "B": SimpleNamespace(val_dataset=samples()[1:]),
            }
            self.consumed = 0

        def mark_consumed(self):
            self.consumed += 1

        def train_dataloader(self):
            return CombinedLoader(dict(zip(self.domain_modules, self.val_dataloader())), mode="max_size_cycle")

        def val_dataloader(self):
            return [
                DataLoader(dm.val_dataset, batch_size=1, collate_fn=partial(collate_domain, weight=w))
                for w, dm in zip((.2, 2.), self.domain_modules.values())
            ]

    dm = Domains()
    task = LitNNP(model(), outputs(), partial(torch.optim.SGD, lr=1e-5))
    trainer = Trainer(
        accelerator="cpu", devices=1, logger=False, enable_checkpointing=False,
        enable_progress_bar=False, enable_model_summary=False, max_epochs=1,
        num_sanity_val_steps=0, accumulate_grad_batches=2,
    )
    trainer.fit(task, datamodule=dm)
    metrics = trainer.callback_metrics
    assert dm.consumed == 2
    assert metrics["train_forces_count/dataloader_idx_0"] == 12
    assert metrics["train_forces_count/dataloader_idx_1"] == 3
    assert metrics["train_total_loss"].item() == pytest.approx(245.025 + 400 + 2 * 3 * (4/3)**2)
    expected = (metrics["val_total_loss/dataloader_idx_0"] + 2 * metrics["val_total_loss/dataloader_idx_1"]) / 3
    torch.testing.assert_close(metrics["val_total_loss"], expected)


def test_partial_accumulation_snapshot_is_inference_only():
    from types import SimpleNamespace
    from omegaconf import OmegaConf
    from curator.model.lit_module import LitNNP

    task = LitNNP(model(), outputs(), torch.optim.Adam)
    task.save_configuration(OmegaConf.create({"model": {}, "data": {}}))
    task.trainer = SimpleNamespace(accumulate_grad_batches=2, is_last_batch=False,
                                   state=SimpleNamespace(fn="fit"))
    task.training_step(collate_atoms_data(samples()[:1]), 0)
    state = {}
    task.on_save_checkpoint(state)
    assert state["pending_microbatches"] == 1
    assert "model" in state
    with pytest.raises(ValueError, match="optimizer-step boundary"):
        task.on_load_checkpoint(state)
