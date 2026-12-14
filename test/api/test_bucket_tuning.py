"""Trial selection, isolation and a minimal end-to-end CPU run."""

import json
from pathlib import Path
from statistics import median

import pytest

from curator import api
from curator.api import tuning
from curator.commands.tools import _configured


def test_cli_plan_is_side_effect_free(tmp_path, capsys):
    cfg = tmp_path / "file with spaces.yaml"
    cfg.write_text("data:\n  datapath: missing.traj\n  batch_size: 6\n")
    out = tmp_path / "trials"
    assert _configured("train", [
        "--tune-buckets", f"cfg={cfg}", "--dry-run", "--out", str(out), "--json", "--include-baseline",
        "--max-buckets", "4,1,4", "data.batch_size=7",
    ]) == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["status"] == "preview" and plan["trials"] == []
    assert plan["candidates"] == [dict(batch_size=7, max_buckets=k) for k in (1, 4, None)]
    assert not out.exists()


@pytest.mark.parametrize("invalid", [["--epochs", "invalid"], ["--unknown"]])
def test_cli_option_error_is_json(invalid, tmp_path, capsys):
    with pytest.raises(SystemExit) as exc:
        _configured("train", ["--tune-buckets", "--out", str(tmp_path), "--json", *invalid])
    assert exc.value.code == 2
    assert json.loads(capsys.readouterr().out)["error"]["type"] == "ArgumentError"


def test_input_interpolations_are_preserved_and_checkpoint_paths_isolated(tmp_path):
    original = tmp_path / "train"
    cfg = api.prepare_config("train", {
        "run_path": str(original), "data": {"datapath": ["${run_path}/train.traj"]},
        "model_path": {"mode": "weights", "path": "${run_path}/source.ckpt"},
        "trainer": {"callbacks": {"model_checkpoint": {"filename": "../../shared"}}},
    })
    tuning._pilot_config(cfg, "cpu", 3)
    cfg.run_path = str(tmp_path / "pilot")
    assert cfg.data.datapath == [str(original / "train.traj")]
    assert cfg.model_path.path == str(original / "source.ckpt")
    assert cfg.trainer.callbacks[0].dirpath == str(tmp_path / "pilot/model_path")
    assert cfg.trainer.callbacks[0].filename is None


@pytest.mark.parametrize("extra,match", [
    ({"epochs": 1}, "epochs"), ({"device": "tpu"}, "device"),
    ({"batch_sizes": (0,)}, "batch_sizes"), ({"batch_sizes": "1,2"}, "batch_sizes"),
    ({"max_buckets": []}, "max_buckets"), ({"max_peak_mib": 200}, "requires device"),
    ({"overrides": ["jax.resume=old"]}, "fresh runs"),
    ({"overrides": ["+model_path.mode=resume"]}, "fresh runs"),
    ({"overrides": ["+model_path.mode=RESUME"]}, "fresh runs"),
    ({"overrides": ["task/distill=offline", "task.distill.teacher_model_path=teacher.pt",
                    "task.distill.teacher_labels_path=shared.sqlite", "task.distill.overwrite=true"]},
     "shared teacher_labels_path"),
    ({"overrides": ["jax.buckets=[{graphs:2,atoms:5,edges:7}]"]}, "conflicts"),
    ({"overrides": ["data.micro_padding={atom_multiple:4}"]}, "conflicts"),
    ({"overrides": ["data.datapath={A:a.traj,B:b.traj}"]}, "one data domain"),
    ({"overrides": ["data.train_path=train.traj"]}, "separate train"),
    ({"overrides": ["data.datapath=null", "data.train_path=train.traj"]}, "val_path"),
])
def test_invalid_options_do_not_launch_workers(tmp_path, extra, match):
    with pytest.raises(ValueError, match=match):
        api.tune_buckets({"data": {"datapath": "missing.traj"}}, out=tmp_path / "t", **extra)
    assert not list(tmp_path.iterdir())


def test_trial_ranking_under_memory_budget(monkeypatch, tmp_path):
    calls = []

    def fake_trial(cfg, folder):
        calls.append((cfg.data.batch_size, cfg.data.batching))
        rate = cfg.data.batch_size + (10 if cfg.data.batching is None else 0)
        assert not cfg.trainer.logger and cfg.trainer.devices == 1
        assert cfg.trainer.max_epochs == 4 and cfg.trainer.max_steps == -1
        assert not cfg.deploy_model
        return dict(peak_mib=cfg.data.batch_size * 100, frames_per_second=rate,
                    frames_per_epoch=123, split_hash="a", wall_seconds=1 / rate)

    monkeypatch.setattr(tuning, "_trial", fake_trial)
    cfg = {"data": {"datapath": "train.traj", "bucketing": {"mode": "auto"}}}
    flags = dict(batch_sizes=[4, 2], epochs=4, device="cuda", max_buckets=[1], include_baseline=True)
    report = api.tune_buckets(cfg, out=tmp_path / "good", max_peak_mib=300, **flags)
    assert calls == [(2, "auto"), (2, None), (4, "auto"), (4, None)]
    assert report["recommended_overrides"] == [
        "data.batch_size=2", "data.batching=null", "++data.bucketing.mode=null",
    ]
    assert [row["eligible"] for row in report["trials"]] == [True, True, False, False]
    assert cfg["data"]["bucketing"]["mode"] == "auto"
    for base in [cfg, {"data": {"bucketing": None}}]:
        restored = api.prepare_config("train", base, report["recommended_overrides"])
        assert restored.data.batching is None and restored.data.bucketing.mode is None
    failure = api.tune_buckets(cfg, out=tmp_path / "low", max_peak_mib=10, **flags)
    assert not failure["ok"] and failure["status"] == "no_eligible_trial"
    assert failure["recommended_overrides"] == []


def test_different_splits_and_failed_workers_stop_the_sweep(monkeypatch, tmp_path):
    cfg = {"data": {"datapath": "train.traj"}}
    calls = []

    def fake_trial(config, folder):
        calls.append(folder)
        return dict(peak_mib=None, frames_per_epoch=4, split_hash=folder.name)

    with monkeypatch.context() as mock:
        mock.setattr(tuning, "_trial", fake_trial)
        with pytest.raises(RuntimeError, match="splits changed"):
            api.tune_buckets(cfg, out=tmp_path / "split", max_buckets=[1, 2, 3])
    assert len(calls) == 2
    calls.clear()

    def fail(command, *, env, **kwargs):
        calls.append(command)
        assert env["CUDA_VISIBLE_DEVICES"] == "" and env["JAX_PLATFORMS"] == "cpu"
        return tuning.subprocess.CompletedProcess(command, 1)

    monkeypatch.setattr(tuning.subprocess, "run", fail)
    with pytest.raises(RuntimeError, match="trial.log"):
        api.tune_buckets(cfg, out=tmp_path / "fail")
    assert len(calls) == 1


@pytest.mark.parametrize("backend", ["torch", "jax"])
def test_real_serial_cpu_trial(tmp_path, backend):
    if backend == "jax":
        pytest.importorskip("jax")
        pytest.importorskip("optax")
    data = Path(__file__).resolve().parents[2] / "example" / "LiFePO4.traj"
    out = tmp_path / "trials"
    cfg = {
        "training_backend": backend, "run_path": str(tmp_path / "original"),
        "data": {"datapath": f"{data}@0:8", "num_train": 6, "num_val": 2,
                 "batch_size": 2, "train_val_split": "sequential"},
        "model": {"representation": {"num_features": 8, "num_basis": 4, "num_interactions": 1}},
    }
    result = api.tune_buckets(cfg, out=out, max_buckets=[2], epochs=3)
    assert result == json.loads((out / "tuning.json").read_text())
    assert result["ok"] and len(result["trials"]) == 1
    trial = result["trials"][0]
    assert trial["peak_mib"] is None and trial["frames_per_epoch"] == 6
    assert trial["updates"] == trial["global_step"] == 9
    assert trial["eligible"] and trial["actual_buckets"] in (1, 2)
    assert trial["frames_per_second"] == 6 / median(trial["epoch_seconds"][1:])
    assert Path(trial["manifest"]).is_file() and not Path(cfg["run_path"]).exists()
    assert api.prepare_config("train", cfg, result["recommended_overrides"]).data.batching == "auto"
    with pytest.raises(FileExistsError):
        api.tune_buckets(cfg, out=out)
