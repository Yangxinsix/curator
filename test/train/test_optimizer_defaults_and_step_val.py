from functools import partial
from pathlib import Path

import pytest
import torch
from hydra import compose, initialize_config_dir
from hydra.utils import instantiate
from omegaconf import OmegaConf
from pytorch_lightning import Callback, Trainer
from pytorch_lightning.callbacks import EarlyStopping, LearningRateMonitor
from pytorch_lightning.loggers import CSVLogger
from torch import nn
from torch.utils.data import DataLoader

from curator._torch_compat import trusted_checkpoint_kwargs
from curator.config_utils import normalize_config_sequences, prune_config_targets
from curator.model.base import NeuralNetworkPotential
from curator.model.lit_module import LitNNP
from curator.train.callbacks import ExponentialMovingAverage, ModelCheckpoint, ValidationScheduler


@pytest.mark.parametrize("representation", ["painn", "nequip", "mace"])
def test_composed_optimizer_weight_decay(representation):
    config_dir = Path(__file__).resolve().parents[2] / "curator" / "configs"
    overrides = [f"model/representation={representation}", "data.species=[C]"]
    if representation == "mace":
        overrides += ["model.representation.avg_num_neighbors=3", "model.representation.lmax=1",
                      "model.representation.num_features=4"]
    with initialize_config_dir(config_dir=str(config_dir), version_base=None):
        cfg = compose(config_name="train", overrides=overrides)
    normalize_config_sequences(cfg)
    prune_config_targets(cfg)
    task = instantiate(cfg.task, model=instantiate(cfg.model))
    optimizer = task.configure_optimizers()
    if isinstance(optimizer, dict):
        optimizer = optimizer["optimizer"]
    actual = {group["name"]: group["weight_decay"] for group in optimizer.param_groups}
    if representation == "mace":
        assert cfg.task.optimizer.weight_decay == 5e-7
        assert actual == {
            "embeddings": 0.0, "interactions_decay": 5e-7, "interactions_no_decay": 0.0,
            "products": 5e-7, "readout": 0.0,
        }
    else:
        assert cfg.task.optimizer.weight_decay == 0.0
        assert actual and set(actual.values()) == {0.0}


class ProbeTask(LitNNP):
    def __init__(self):
        representation = nn.Linear(1, 1, bias=False)
        nn.init.ones_(representation.weight)
        super().__init__(
            NeuralNetworkPotential(representation), [], partial(torch.optim.SGD, lr=0.1, momentum=0.5),
            scheduler=partial(torch.optim.lr_scheduler.ReduceLROnPlateau, factor=0.5, patience=0),
            scheduler_monitor="val_total_loss",
        )
        self.save_configuration(OmegaConf.create({"data": {}, "model": {}}))

    def setup(self, stage=None):
        pass

    def training_step(self, batch, batch_idx):
        return self.model.representation(batch).square().mean()

    def validation_step(self, batch, batch_idx):
        self.log("val_total_loss", 1.0, on_step=False, on_epoch=True)

    def test_step(self, batch, batch_idx):
        pass

    def predict_step(self, batch, batch_idx):
        return self.model.representation(batch)


class WeightsProbe(Callback):
    def __init__(self, ema, raw=1.0, shadow=1.0):
        self.ema = ema
        self.raw = torch.full((1, 1), raw)
        self.shadow = torch.full((1, 1), shadow)
        self.validation_steps = []
        self.test_weights = []

    def on_train_batch_start(self, trainer, task, batch, batch_idx):
        torch.testing.assert_close(task.model.representation.weight, self.raw)
        assert self.ema.ema.collected_params is None

    def on_train_batch_end(self, trainer, task, outputs, batch, batch_idx):
        self.raw = task.model.representation.weight.detach().clone()
        self.shadow = 0.5 * self.shadow + 0.5 * self.raw
        torch.testing.assert_close(self.ema.ema.shadow_params[0], self.shadow)

    def on_validation_batch_start(self, trainer, task, batch, batch_idx, dataloader_idx=0):
        torch.testing.assert_close(task.model.representation.weight, self.shadow)
        torch.testing.assert_close(self.ema.ema.collected_params[0], self.raw)
        if not trainer.sanity_checking:
            self.validation_steps.append(trainer.global_step)

    def on_test_batch_start(self, trainer, task, batch, batch_idx, dataloader_idx=0):
        self.test_weights.append(task.model.representation.weight.detach().clone())


def make_fit(path, interval, max_steps, *, raw=1.0, shadow=1.0):
    ema = ExponentialMovingAverage(decay=0.5, use_num_updates=False)
    probe = WeightsProbe(ema, raw, shadow)
    stop = EarlyStopping("val_total_loss", patience=2, check_on_train_epoch_end=False)
    checkpoint = ModelCheckpoint(dirpath=path / "checkpoints", monitor="val_total_loss", save_last=True)
    trainer = Trainer(
        default_root_dir=path, accelerator="cpu", devices=1, max_steps=max_steps,
        val_check_interval=interval, check_val_every_n_epoch=None if isinstance(interval, int) else 1,
        max_epochs=-1, enable_model_summary=False, enable_progress_bar=False, log_every_n_steps=1,
        num_sanity_val_steps=1, logger=CSVLogger(path),
        callbacks=[ema, probe, stop, LearningRateMonitor(logging_interval="step"), checkpoint],
    )
    task = ProbeTask()
    return trainer, task, probe, stop, checkpoint


def load_and_check_ema_checkpoint(path, ema):
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    saved = checkpoint["callbacks"][ema.state_key]["ema"]
    shadow = saved["shadow_params"][0]
    raw = saved["collected_params"][0]
    assert not torch.equal(raw, shadow)
    torch.testing.assert_close(checkpoint["state_dict"]["model.representation.weight"], shadow)
    torch.testing.assert_close(checkpoint["model"].representation.weight, shadow)
    return checkpoint, raw, shadow


@pytest.mark.parametrize("batches,interval", [(3, 2), (2, 3), (2, 1.0)])
def test_ema_tracks_raw_updates_and_checkpoints_the_evaluated_weights(tmp_path, batches, interval):
    cadence = interval if isinstance(interval, int) else batches
    train = DataLoader(torch.ones(batches, 1), batch_size=1)
    val = DataLoader(torch.ones(1, 1), batch_size=1)
    trainer, task, probe, stop, checkpoint = make_fit(tmp_path / "initial", interval, 30)
    trainer.fit(task, train, val)
    assert trainer.global_step == cadence * 3
    assert probe.validation_steps == [cadence, cadence * 2, cadence * 3]
    assert stop.wait_count == 2
    assert probe.ema.ema.collected_params is None
    torch.testing.assert_close(task.model.representation.weight, probe.raw)
    trainer.test(task, val, verbose=False)
    torch.testing.assert_close(probe.test_weights[-1], probe.shadow)
    torch.testing.assert_close(trainer.predict(task, val)[0], probe.shadow)
    torch.testing.assert_close(task.model.representation.weight, probe.raw)

    best, raw, shadow = load_and_check_ema_checkpoint(checkpoint.best_model_path, probe.ema)
    assert best["global_step"] == cadence
    last, _, _ = load_and_check_ema_checkpoint(checkpoint.last_model_path, probe.ema)
    assert last["global_step"] == cadence * 3

    trainer.test(task, val, verbose=False, **trusted_checkpoint_kwargs(trainer.test, checkpoint.best_model_path))
    torch.testing.assert_close(probe.test_weights[-1], shadow)
    torch.testing.assert_close(trainer.predict(task, val)[0], shadow)

    # Main's epoch-based scheduling is still owned by Lightning. Its scheduler
    # updates after the epoch checkpoint. Resume parity below targets step mode.
    if not isinstance(interval, int):
        assert last["lr_schedulers"][0]["last_epoch"] == 2
        return
    assert last["optimizer_states"][0]["param_groups"][0]["lr"] == pytest.approx(0.025)
    scheduler = next(cb for cb in trainer.callbacks if isinstance(cb, ValidationScheduler))
    assert last["callbacks"][scheduler.state_key]["scheduler"]["last_epoch"] == 3

    resumed, resumed_task, resumed_probe, resumed_stop, resumed_checkpoint = make_fit(
        tmp_path / "resumed", interval, cadence * 3, raw=raw.item(), shadow=shadow.item(),
    )
    resumed.fit(resumed_task, train, val, **trusted_checkpoint_kwargs(resumed.fit, checkpoint.best_model_path))
    assert resumed_probe.validation_steps == [cadence * 2, cadence * 3]
    assert resumed_stop.wait_count == 2
    torch.testing.assert_close(resumed_probe.raw, probe.raw)
    torch.testing.assert_close(resumed_probe.shadow, probe.shadow)
    restored, _, _ = load_and_check_ema_checkpoint(resumed_checkpoint.last_model_path, resumed_probe.ema)
    assert restored["optimizer_states"][0]["param_groups"][0]["lr"] == pytest.approx(0.025)
