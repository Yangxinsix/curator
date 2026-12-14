"""Exercise real CPU PaiNN training, padded shapes and Lightning checkpoint replay."""

import json
from math import isfinite
from pathlib import Path

import numpy as np
import pytest
import torch
from ase import Atoms
from ase.calculators.singlepoint import SinglePointCalculator
from ase.io import write

from curator.api import train
from curator.model.lit_module import LitNNP
from curator.train.callbacks import ValidationScheduler


MANUAL = {"batching": None, "micro_padding": {"buckets": [dict(graphs=3, atoms=15, edges=84)]}}


@pytest.fixture
def fit(tmp_path):
    frames = []
    # All pairs within each structure are neighbors. Validation has larger graphs.
    for i, size in enumerate((2, 6, 2, 6, 3, 7, 3, 7)):
        atoms = Atoms("H" * size)
        atoms.positions[:, 0] = np.arange(size) * (.45 + .01 * i)
        atoms.calc = SinglePointCalculator(
            atoms, energy=float(np.square(atoms.positions).sum() / 2), forces=-atoms.positions,
        )
        frames.append(atoms)
    source = tmp_path / "chains.traj"
    write(source, frames)

    def run(name, *, epochs=2, steps=-1, resume=None, interval=1.0, validation_every=1, **data):
        result = train({
            "run_path": str(tmp_path / name), "device": "cpu", "deploy_model": False,
            "model_path": {"mode": "resume", "path": resume} if resume else None,
            "data": {
                "datapath": str(source), "num_train": 4, "num_val": 4, "train_val_split": "sequential",
                "batch_size": 2, "val_batch_size": 2, "num_workers": 0, "bucket_seed": 17,
                "batching": "auto", "bucketing": {"max_buckets": 2}, **data,
            },
            "model": {"representation": {"num_interactions": 1, "num_features": 8, "num_basis": 4}},
            "trainer": {
                "accelerator": "cpu", "devices": 1, "max_epochs": epochs, "max_steps": steps,
                "enable_progress_bar": False, "enable_model_summary": False, "logger": False,
                "num_sanity_val_steps": 0, "val_check_interval": interval, "check_val_every_n_epoch": validation_every,
            },
        })
        assert result["ok"] and result["status"] == "completed"
        manifest = json.loads(Path(result["artifacts"]["manifest"]).read_text())
        assert result["epoch_seconds"] == manifest["epoch_seconds"]
        assert manifest["epoch_seconds"] and all(isfinite(t) and t > 0 for t in manifest["epoch_seconds"])
        for key in ("training", "bucketing", "bucket_utilization"):
            assert result.get(key) == manifest.get(key)
        return manifest

    return run


def _checkpoint(manifest):
    assert manifest["training"]["resumable"]
    saved = torch.load(manifest["last_model_path"], map_location="cpu", weights_only=False)
    assert saved["global_step"] == manifest["training"]["progress"]["updates"]
    assert saved["callbacks"]["TrainingManager"]["bucket_usage"] == manifest.get("bucket_usage", {})
    return saved


def _assert_same_training_state(full, resumed):
    assert full["global_step"] == resumed["global_step"]
    torch.testing.assert_close(full["state_dict"], resumed["state_dict"], atol=0, rtol=0)
    opt, restored = full["optimizer_states"][0], resumed["optimizer_states"][0]
    assert opt["param_groups"] == restored["param_groups"]
    torch.testing.assert_close(opt["state"], restored["state"], atol=0, rtol=0)
    for key in ("TrainingManager", ValidationScheduler("val_total_loss").state_key):
        assert full["callbacks"][key] == resumed["callbacks"][key]
    ema = "ExponentialMovingAverage"
    torch.testing.assert_close(full["callbacks"][ema], resumed["callbacks"][ema], atol=0, rtol=0)


def _check_report(manifest, *, epochs_run, total_epochs):
    report = manifest["bucketing"]
    assert report["mode"] == "auto" and report["scope"] == "epoch_0_plan"
    assert len(manifest["epoch_seconds"]) == epochs_run
    plans = report["domains"]["default"]
    assert set(plans) == {"train", "validation"}
    for split, atoms, edges in (("train", 16, 64), ("validation", 20, 96)):
        plan = plans[split]
        assert plan["batches"] == 2 and len(plan["buckets"]) == 2
        assert plan["real"] == dict(graphs=4, atoms=atoms, edges=edges)
        assert plan["allocated"] == dict(graphs=6, atoms=atoms + 2, edges=edges)

    observed = manifest["bucket_utilization"]
    assert observed["scope"] == "training"
    assert observed["batches"] == manifest["training"]["progress"]["updates"] == 2 * total_epochs
    assert observed["frames"] == 4 * total_epochs
    for key in ("real", "allocated"):
        assert observed[key] == {k: total_epochs * n for k, n in plans["train"][key].items()}
    assert observed["utilization"] == pytest.approx(dict(graphs=4 / 6, atoms=16 / 18, edges=1.))
    assert observed["padding_fraction"] == pytest.approx(dict(graphs=2 / 6, atoms=2 / 18, edges=0.))
    assert manifest["bucket_usage"] == {
        shape: {key: total_epochs * count for key, count in row.items()}
        for shape, row in plans["train"]["usage"].items()
    }


def test_auto_bucket_training_resume_and_policy_identity(fit):
    full = fit("continuous")
    _check_report(full, epochs_run=2, total_epochs=2)
    first = fit("first", epochs=1)
    _check_report(first, epochs_run=1, total_epochs=1)
    last = first["last_model_path"]
    resumed = fit("resumed", resume=last)
    _check_report(resumed, epochs_run=1, total_epochs=2)
    assert resumed["bucket_utilization"] == full["bucket_utilization"]
    assert resumed["bucketing"]["domains"] == first["bucketing"]["domains"]
    _assert_same_training_state(_checkpoint(full), _checkpoint(resumed))

    # Both plans can yield identical capacities. Their policies must still match.
    with pytest.raises(ValueError, match="sampler changed"):
        fit("policy", resume=last, bucketing={"max_buckets": 2, "target_utilization": .9})
    with pytest.raises(ValueError, match="sampler changed"):
        fit("validation", resume=last, val_batch_size=1)


def test_partial_epoch_counts_only_observed_batches(fit):
    partial = fit("partial", steps=3, shuffle=False)
    assert partial["bucketing"]["domains"]["default"]["train"]["frames"] == 4
    observed = partial["bucket_utilization"]
    # One complete pass, then one two-frame batch of H2 structures.
    assert observed["batches"] == 3 and observed["frames"] == 6
    assert observed["real"] == dict(graphs=6, atoms=20, edges=68)
    assert observed["allocated"] == dict(graphs=9, atoms=23, edges=68)


@pytest.mark.parametrize("options", [{}, {"interval": 1}, {"batching": None}, MANUAL],
                         ids=["auto", "auto-validation-due", "plain", "manual"])
def test_step_limit_replays_the_remaining_batches(fit, monkeypatch, options):
    seen = []
    step = LitNNP.training_step

    def record(self, batch, batch_idx):
        # Each frame has a distinct label. Record real data order as well as
        # the counters that control learning rate and validation cadence.
        seen.append((self.global_step, self.current_epoch, batch_idx, batch["energy"].tolist()))
        return step(self, batch, batch_idx)

    monkeypatch.setattr(LitNNP, "training_step", record)
    full = fit("full", epochs=3, **options)
    expected = seen.copy()
    seen.clear()
    partial = fit("interrupted", epochs=3, steps=3, **options)
    assert _checkpoint(partial)["global_step"] == 3
    assert seen == expected[:3]
    resumed = fit("continued", epochs=3, resume=partial["last_model_path"], **options)
    assert [row[:3] for row in seen] == [(i, i // 2, i % 2) for i in range(6)]
    assert seen == expected
    assert len(partial["epoch_seconds"]) == len(resumed["epoch_seconds"]) == 2
    assert resumed.get("bucket_utilization") == full.get("bucket_utilization")
    _assert_same_training_state(_checkpoint(full), _checkpoint(resumed))


@pytest.mark.parametrize("validation_every", [1, 2])
def test_extending_step_limit_at_an_epoch_boundary(fit, validation_every):
    # The second batch completes epoch one, with or without validation.
    # A step-limited restart must advance the shuffle seed exactly once.
    full = fit("full", epochs=3, steps=6, validation_every=validation_every)
    first = fit("first", epochs=3, steps=2, validation_every=validation_every)
    resumed = fit("resumed", epochs=3, steps=6, validation_every=validation_every,
                  resume=first["last_model_path"])
    _check_report(resumed, epochs_run=2, total_epochs=3)
    _assert_same_training_state(_checkpoint(full), _checkpoint(resumed))


@pytest.mark.parametrize("options", [
    {"validation_every": 2}, {"interval": 3, "validation_every": None},
    {"batching": None, "validation_every": 2}, {**MANUAL, "interval": 3, "validation_every": None},
], ids=["auto", "auto-across-epochs", "plain", "manual"])
def test_repeated_resume_through_epoch_end_without_validation(fit, monkeypatch, options):
    seen = []
    step = LitNNP.training_step

    def record(self, batch, batch_idx):
        loop = self.trainer.fit_loop.epoch_loop
        seen.append((self.global_step, self.current_epoch, batch_idx, batch["energy"].tolist(),
                     getattr(loop, "_batches_that_stepped", None)))
        return step(self, batch, batch_idx)

    monkeypatch.setattr(LitNNP, "training_step", record)
    full = fit("full", epochs=3, **options)
    expected = seen.copy()
    seen.clear()
    # The second checkpoint is on a true epoch boundary. The third is
    # halfway through the next epoch, before removing the step limit.
    resume = None
    for limit in (1, 2, 3, -1):
        part = fit(f"step-{limit}", epochs=3, steps=limit, resume=resume, **options)
        resume = part["last_model_path"]
    assert seen == expected
    _assert_same_training_state(_checkpoint(full), _checkpoint(part))


def test_plain_and_manual_padding_do_not_publish_automatic_plans(fit):
    plain = fit("plain", epochs=1, batching=None)
    assert not {"bucketing", "bucket_usage", "bucket_utilization"}.intersection(plain)
    manual = fit("manual", epochs=1, **MANUAL)
    assert "bucketing" not in manual
    assert manual["bucket_utilization"]["real"] == dict(graphs=4, atoms=16, edges=64)
    assert manual["bucket_utilization"]["allocated"] == dict(graphs=6, atoms=30, edges=168)
