"""Check exact CPU PaiNN continuation from a mid-epoch Lightning checkpoint.

From a source checkout run python -m benchmarks.torch_resume --output resume.json.
The fixed LiFePO4 split, bucket, EMA and validation cadence are shared by both runs.
"""
import argparse
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import pytorch_lightning as pl
import torch
from hydra import compose, initialize_config_dir
from hydra.utils import instantiate

import curator
from curator.config_utils import normalize_config_sequences, prune_config_targets
from curator.train import ExponentialMovingAverage
from curator.utils import update_config_from_datamodule


ROOT = Path(curator.__file__).resolve().parents[1]


class Trace(pl.Callback):
    def __init__(self):
        self.samples = []
        self.validation = []

    def on_train_batch_start(self, trainer, pl_module, batch, batch_idx):
        ids = [m["index"] for m in batch["meta"] if m]
        self.samples.append((trainer.global_step, trainer.current_epoch, ids))
        assert batch["targets"]["energy"] is batch["energy"]

    def on_validation_end(self, trainer, pl_module):
        score = trainer.callback_metrics["val_total_loss"].item()
        self.validation.append((trainer.global_step, score))


def fit(workdir, split, *, resume=None):
    pl.seed_everything(3407)
    with initialize_config_dir(config_dir=str(ROOT / "curator/configs"), version_base=None):
        cfg = compose(config_name="train", overrides=[
            "device=cpu", "trainer.accelerator=cpu", "data.batch_size=2", "data.bucket_seed=34",
            "data.max_edges_per_batch=2560", "data.cache_topology=true",
            "data.micro_padding={buckets:[{graphs:3,atoms:64,edges:2560}]}",
        ])
    cfg.data.cache_dir = str(workdir / "cache")
    cfg.data.split_file = str(split)
    cfg.data.datapath = str(ROOT / "example/LiFePO4.traj")
    normalize_config_sequences(cfg)
    prune_config_targets(cfg)
    dm = instantiate(cfg.data)
    dm.setup()
    update_config_from_datamodule(cfg, dm)
    model = instantiate(cfg.model)
    task = instantiate(cfg.task, model=model)
    task.save_configuration(cfg)
    trace = Trace()
    ema = ExponentialMovingAverage(decay=0.995)
    callbacks = [ema, trace]
    if resume is None:
        # Save during the continuous run. Stopping at step 10 artificially
        # closes an epoch and can change validation or scheduler timing.
        callbacks.append(pl.callbacks.ModelCheckpoint(
            dirpath=workdir / "checkpoints", every_n_train_steps=10,
            filename="step-{step}", auto_insert_metric_name=False, save_top_k=-1,
        ))
    trainer = pl.Trainer(
        accelerator="cpu", devices=1, max_steps=20, logger=False,
        enable_progress_bar=False, enable_model_summary=False,
        enable_checkpointing=resume is None, callbacks=callbacks,
        gradient_clip_val=10., check_val_every_n_epoch=None, val_check_interval=4,
        num_sanity_val_steps=0, inference_mode=False, reload_dataloaders_every_n_epochs=1,
        use_distributed_sampler=False,
    )
    trainer.fit(task, datamodule=dm, ckpt_path=resume)
    return {
        "steps": trainer.global_step, "samples": trace.samples, "validation": trace.validation,
        "ema_updates": ema.ema.num_updates, "raw": [p.detach().clone() for p in model.parameters()],
        "ema": [p.clone() for p in ema.ema.shadow_params],
        "scheduler": task._validation_scheduler.state_dict(),
        "optimizer": trainer.optimizers[0].state_dict(),
    }


def verify(workdir, split):
    full = fit(workdir, split)
    archive = workdir / "checkpoints/step-10.ckpt"
    state = torch.load(archive, weights_only=False, map_location="cpu")
    restored = fit(workdir, split, resume=archive)
    assert state["global_step"] == state["callbacks"]["ExponentialMovingAverage"]["ema"]["num_updates"] == 10
    assert restored["steps"] == restored["ema_updates"] == 20
    assert full["samples"][10:] == restored["samples"]
    assert [row for row in full["validation"] if row[0] > 10] == restored["validation"]
    assert full["scheduler"] == restored["scheduler"]
    assert full["optimizer"]["param_groups"] == restored["optimizer"]["param_groups"]
    torch.testing.assert_close(full["optimizer"]["state"], restored["optimizer"]["state"], rtol=0, atol=0)
    for key in ["raw", "ema", "ema_updates", "steps"]:
        torch.testing.assert_close(full[key], restored[key], rtol=0, atol=0)
    return {
        "checkpoint_step": state["global_step"], "checkpoint_epoch": state["epoch"],
        "steps": restored["steps"], "ema_updates": restored["ema_updates"],
        "samples": full["samples"], "validation": full["validation"],
        "scheduler_validations": restored["scheduler"]["last_epoch"],
        "exact_matches": ["raw", "ema", "optimizer", "scheduler", "samples", "validation"],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split-file", type=Path, default=ROOT / "benchmarks/lifepo4_split.json")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    with TemporaryDirectory() as directory:
        report = verify(Path(directory), args.split_file)
    result = json.dumps(report, indent=2, allow_nan=False)
    if args.output:
        args.output.write_text(result + "\n")
    print(result)
