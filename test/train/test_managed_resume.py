"""Epoch checkpoints must contain the LR for the next optimizer update."""

import json
import logging
from pathlib import Path

from ase import Atoms
from ase.calculators.singlepoint import SinglePointCalculator
from ase.io import write
import pytest
from pytorch_lightning.callbacks import EarlyStopping, ModelCheckpoint
import torch

from curator._torch_compat import trusted_checkpoint_kwargs
from curator.commands.train import run_train_config
from curator.config_utils import read_user_config
from curator.train.callbacks import ValidationScheduler
from curator.utils import find_best_model


def test_only_explicit_lightning_restores_load_full_objects():
    def legacy(*, ckpt_path=None):
        pass

    def current(*, ckpt_path=None, weights_only=None):
        pass

    path = Path("last.ckpt")
    assert trusted_checkpoint_kwargs(legacy, path) == {"ckpt_path": path}
    assert trusted_checkpoint_kwargs(current, None) == {"ckpt_path": None}
    assert trusted_checkpoint_kwargs(current, path) == {"ckpt_path": path, "weights_only": False}


def test_custom_lightning_policies_keep_their_own_hooks(tmp_path):
    from curator.train.management import make_trainer

    cfg = read_user_config({"run_path": str(tmp_path), "trainer": {"accelerator": "cpu", "callbacks": {
        "model_checkpoint": {"save_top_k": 2}, "early_stopping": {"stopping_threshold": .05},
    }}})
    trainer, run = make_trainer(cfg.trainer)
    assert type(trainer.checkpoint_callback) is ModelCheckpoint
    assert type(trainer.early_stopping_callback) is EarlyStopping
    assert run.policy.checkpoint is None and run.policy.early_stopping is None


@pytest.mark.parametrize("interval", [1.0, 2])
def test_plateau_and_ranking_survive_epoch_resume(tmp_path, monkeypatch, interval):
    # The validation bonds are outside PaiNN's cutoff. The model learns on
    # short bonds, but its validation forces stay zero, giving an exact tie.
    frames = []
    for d in (.7, .8, .9, 1., 6., 7.):
        atoms = Atoms("H2", positions=[[0, 0, 0], [0, 0, d]])
        atoms.calc = SinglePointCalculator(atoms, energy=d ** 2 / 2, forces=[[0, 0, d], [0, 0, -d]])
        frames.append(atoms)
    dataset = tmp_path / "bonds.traj"
    write(dataset, frames)
    logger = logging.getLogger("curator")
    monkeypatch.setattr(logger, "handlers", [])
    monkeypatch.setattr(logger, "propagate", False)
    monitor = "val_forces_rmse_global"

    def fit(name, epochs, resume=None, *, cadence=interval, lr=.001):
        run = tmp_path / name
        config = read_user_config({
            "run_path": str(run), "device": "cpu", "deploy_model": False, "monitor": monitor,
            "data": {"datapath": str(dataset), "num_train": 4, "num_val": 2, "batch_size": 2,
                     "train_val_split": "sequential", "bucket_seed": 3407, "max_atoms_per_batch": 4},
            "model": {"representation": {"num_interactions": 1, "num_features": 8, "num_basis": 4}},
            "task": {"optimizer": {"lr": lr}, "scheduler": {"patience": 0, "factor": .5}},
            "trainer": {"accelerator": "cpu", "max_epochs": epochs, "val_check_interval": cadence,
                        "enable_progress_bar": False,
                        "enable_model_summary": False},
            "model_path": {"mode": "resume", "path": str(resume)} if resume else None,
        })
        try:
            run_train_config(config)
        finally:
            while logger.handlers:
                logger.handlers.pop().close()
        manifest = json.loads((run / "manifest.json").read_text())
        best, last = (Path(manifest[f"{key}_model_path"]) for key in ("best", "last"))
        assert best.is_file() and last.is_file() and best != last
        ranked = torch.load(best, map_location="cpu", weights_only=False)
        saved = torch.load(last, map_location="cpu", weights_only=False)
        assert ranked["global_step"] == 2 and saved["global_step"] == 2 * epochs
        assert any(not torch.equal(w, saved["state_dict"][k]) for k, w in ranked["state_dict"].items())
        groups = saved["optimizer_states"][0]["param_groups"]
        assert {group["lr"] for group in groups} == {.001 * .5 ** (epochs - 1)}
        callbacks = saved["callbacks"]
        schedule = callbacks[ValidationScheduler(monitor).state_key]
        assert schedule["last_validation_step"] == 2 * epochs
        assert schedule["scheduler"]["last_epoch"] == epochs
        assert schedule["scheduler"]["_last_lr"] == [group["lr"] for group in groups]
        record = manifest["training"]
        assert record["resumable"]
        assert record["artifacts"]["last_checkpoint"] == "model_path/last.ckpt"
        assert find_best_model(run, resume=True) == (last, None)
        assert record["progress"]["validation"] == epochs
        assert record["monitor"]["best_validation"] == 1
        assert record["monitor"]["best"] == record["monitor"]["value"]
        assert schedule["scheduler"]["best"] == record["monitor"]["best"]
        early = callbacks[EarlyStopping(monitor).state_key]
        assert early["wait_count"] == record["early_stopping"]["wait_count"] == epochs - 1
        return best, last, saved

    _, _, full = fit("full", 4)
    first_best, restart, _ = fit("split", 2)
    resumed_best, _, resumed = fit("resumed", 4, tmp_path / "split")
    assert full["AtomsDataModule"] == resumed["AtomsDataModule"]
    torch.testing.assert_close(full["state_dict"], resumed["state_dict"], rtol=0, atol=0)
    opt, restored = full["optimizer_states"][0], resumed["optimizer_states"][0]
    assert opt["param_groups"] == restored["param_groups"]
    torch.testing.assert_close(opt["state"], restored["state"], rtol=0, atol=0)
    for key in ("TrainingManager", ValidationScheduler(monitor).state_key):
        assert full["callbacks"][key] == resumed["callbacks"][key]
    ema = "ExponentialMovingAverage"
    torch.testing.assert_close(full["callbacks"][ema], resumed["callbacks"][ema], rtol=0, atol=0)

    # The first validation still ranks highest. The resumed run must carry
    # its own copy so directory loading cannot silently choose last.ckpt.
    new_run = tmp_path / "resumed"
    assert find_best_model(new_run) == (resumed_best, full["callbacks"]["TrainingManager"]["state"]["best"])
    assert resumed_best.resolve().parent == new_run / "model_path"
    assert resumed_best.read_bytes() == first_best.read_bytes()

    # Integer 1 means every batch, while 1.0 means once per epoch.
    with pytest.raises(ValueError, match="validation schedule changed"):
        fit("wrong-cadence", 4, restart, cadence=1)
    with pytest.raises(ValueError, match="optimizer changed"):
        fit("wrong-lr", 4, restart, lr=.002)
    # The same indices and file name can refer to different observations.
    write(dataset, frames[::-1])
    with pytest.raises(ValueError, match="dataset changed"):
        fit("wrong-data", 4, restart)
