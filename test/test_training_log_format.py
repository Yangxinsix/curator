from functools import partial

import torch
from pytorch_lightning import Trainer
from torch import nn
from torch.utils.data import DataLoader

from curator.model.base import NeuralNetworkPotential
from curator.model.lit_module import LitNNP
from curator.train.model_output import ModelOutput


def test_long_metric_names_keep_headers_and_values_aligned():
    task = LitNNP(NeuralNetworkPotential(nn.Linear(1, 1)), [], partial(torch.optim.SGD, lr=0.1))
    task.metric_names = ["total_loss", "energy_hessian_distill_loss", "energy_hessian_projected_distill_loss"]
    header = task._metric_cells()
    row = task._metric_cells([1.25, 2.5, None])
    assert len(header) == len(row)
    for name, value in zip(["Loss", *task.metric_names[1:]], ["1.25", "2.5", "--"]):
        assert header.index(name) + len(name) == row.index(value) + len(value)


def test_mid_epoch_validation_log_with_accumulation(monkeypatch):
    class Energy(nn.Linear):
        def forward(self, batch):
            return {"energy": super().forward(batch["feature"])}

    task = LitNNP(
        NeuralNetworkPotential(Energy(1, 1), model_outputs=["energy"]),
        [ModelOutput("energy", nn.MSELoss())], partial(torch.optim.SGD, lr=0.1),
    )
    lines = []
    monkeypatch.setattr(task, "_write_log_only", lambda message, **kwargs: lines.append(message))
    batch = {"energy": torch.ones(1), "feature": torch.ones(1)}
    train = DataLoader([batch] * 6, batch_size=None)
    val = DataLoader([batch], batch_size=None)
    trainer = Trainer(
        accelerator="cpu", devices=1, max_steps=6, accumulate_grad_batches=2,
        val_check_interval=4, check_val_every_n_epoch=None, log_every_n_steps=2,
        num_sanity_val_steps=1, logger=False, enable_checkpointing=False,
        enable_progress_bar=False, enable_model_summary=False,
    )
    trainer.fit(task, train, val)

    positions = [i for i, line in enumerate(lines) if line.endswith("  Validation summary")]
    assert [lines[i+1].split() for i in positions] == [
        ["Step", "2/6", "Epoch", "0", "Train", "batch", "4/6", "LR", "1.00e-01"],
        ["Step", "4/6", "Epoch", "1", "Train", "batch", "2/6", "LR", "1.00e-01"],
        ["Step", "6/6", "Epoch", "1", "Train", "batch", "6/6", "LR", "1.00e-01"],
    ]
    train_rows = [line for line in lines if line.lstrip().startswith("Train (")]
    assert "Train (epoch 0, batch 4/6)" in train_rows[0]
    assert train_rows[1] == train_rows[2] and "Train (epoch 0)" in train_rows[1]
    for index, next_batch in zip(positions[:2], ["5/6", "3/6"]):
        heading = next(i for i in range(index, len(lines)) if lines[i].endswith("  Training"))
        assert lines[heading + 1].split()[:2] == ["Epoch", "Batch"]
        assert lines[heading + 2].split()[1] == next_batch
    assert not any(line.endswith("  Training") for line in lines[positions[-1]:])
    assert not any("Domain" in line for line in lines)

    lines.clear()
    trainer.validate(task, val, verbose=False)
    assert sum(line.endswith("  Validation summary") for line in lines) == 1
    assert not any("Train (" in line for line in lines)
