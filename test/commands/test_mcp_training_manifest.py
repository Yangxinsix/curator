"""Read both training result formats without starting a training process."""

import json

import pytest

from curator_mcp.runners import train


def _run(tmp_path, engine="lightning", status="completed", *, selected=True, save_last=False):
    backend = "jax" if engine == "jax" else "torch"
    suffix = {"lightning": ".ckpt", "temporary": ".pth", "jax": ".npz"}[engine]
    training = dict(
        schema=1,
        engine=engine,
        status=status,
        progress={"epoch": 3 if selected else 1, "global_step": 15, "eligible": False},
        monitor={"name": "val_energy", "mode": "min", "best": 0.0 if selected else None, "unit": "eV"},
        metrics={"val_energy": 0.25},
        artifacts=dict(
            best_checkpoint=f"selected{suffix}" if selected else None,
            last_checkpoint=None if engine == "temporary" else str(tmp_path / f"last{suffix}"),
            config="settings.yaml",
            training_log="logs/experiment.log",
            metrics_csv=None,
            metrics_json="metrics.json" if backend == "jax" else None,
        ),
    )
    train.write_json(tmp_path / "manifest.json", dict(
        backend=backend, training=training, best_model_path="stale", last_model_path="old",
    ))
    if selected:
        (tmp_path / training["artifacts"]["best_checkpoint"]).touch()
    if save_last:
        (tmp_path / f"last{suffix}").touch()
    return training


@pytest.mark.parametrize("engine", ["lightning", "jax", "temporary"])
def test_training_record_is_authoritative(tmp_path, monkeypatch, engine):
    training = _run(tmp_path, engine)
    monkeypatch.setattr(train, "_safe_best_model", lambda *_: pytest.fail("scanned undeclared checkpoints"))
    monkeypatch.chdir(tmp_path.parent)
    result = train.collect_train_result(str(tmp_path))
    assert result["ok"] and result["status"] == "completed"
    assert result["training"] == training
    best = str(tmp_path / training["artifacts"]["best_checkpoint"])
    assert result["best_checkpoint"] == best
    assert result["best_metric"] == 0.0
    assert result["last_metrics"] == training["metrics"]
    assert result["model_artifact"]["primary_model_path"] == best
    assert "resume" not in result["model_artifact"]["load_as"]
    assert result["artifacts"]["training_log"] == str(tmp_path / "logs" / "experiment.log")
    assert result["artifacts"]["last_checkpoint"] == training["artifacts"]["last_checkpoint"]
    assert not result["artifact_status"]["config"]["exists"]
    if engine == "temporary":
        assert result["model_artifact"]["load_as"]["base_model"]["mode"] == "model"


@pytest.mark.parametrize("engine", ["jax", "lightning"])
def test_first_epoch_step_limit_leaves_only_a_last_checkpoint(tmp_path, engine):
    training = _run(tmp_path, engine, selected=False, save_last=True)
    last = training["artifacts"]["last_checkpoint"]
    result = train.collect_train_result(str(tmp_path))
    assert result["ok"] and result["status"] == "completed"
    model = result["model_artifact"]
    assert model["primary_model_path"] == last
    assert result["best_metric"] is result["best_checkpoint"] is model["best_checkpoint"] is None
    load_as = model["load_as"]
    if engine == "jax":
        assert load_as["evaluate"] == {"training_backend": "jax", "model_path": last}
        assert load_as["resume"] == {"jax": {"resume": last}}
    else:
        assert load_as["base_model"] == {"model_path": last, "mode": "weights"}
        assert load_as["teacher_model"] == {"teacher_model_path": last}
        assert load_as["predict_model"] == {"model_path": last}
        cfg = train.build_train_config({"config_patch": load_as["resume"], "device": "cpu"})
        assert cfg.model_path == {"path": last, "mode": "resume"}

    _run(tmp_path, engine, "running", selected=False, save_last=True)
    partial = train.collect_train_result(str(tmp_path))
    assert not partial["ok"]
    assert partial["model_artifact"]["primary_model_path"] is None


@pytest.mark.parametrize("engine", ["jax", "lightning"])
def test_last_cannot_replace_a_declared_best(tmp_path, engine):
    training = _run(tmp_path, engine, save_last=True)
    best = tmp_path / training["artifacts"]["best_checkpoint"]
    result = train.collect_train_result(str(tmp_path))
    assert result["ok"] and result["model_artifact"]["primary_model_path"] == str(best)
    assert "resume" in result["model_artifact"]["load_as"]
    best.unlink()
    (tmp_path / "compiled_model.pt").touch()
    missing = train.collect_train_result(str(tmp_path))
    assert not missing["ok"]
    assert missing["model_artifact"]["primary_model_path"] is None


@pytest.mark.parametrize("engine", ["lightning", "temporary"])
def test_model_without_optimizer_state_is_loadable_only(tmp_path, engine):
    training = _run(tmp_path, engine, save_last=True)
    if engine == "temporary":
        training["artifacts"]["last_checkpoint"] = "last.pth"
    else:
        training["resumable"] = False
    train.write_json(tmp_path / "manifest.json", {"backend": "torch", "training": training})
    result = train.collect_train_result(str(tmp_path))
    assert result["ok"]
    assert "resume" not in result["model_artifact"]["load_as"]


def test_jax_preserves_detailed_metrics_and_workflow_resume(tmp_path):
    training = _run(tmp_path, "jax")
    last = tmp_path / "last.npz"
    last.touch()
    detailed = {"energy": {"mae": 0.5, "count": 2}}
    train.write_json(tmp_path / "metrics.json", detailed)
    result = train.collect_train_result(str(tmp_path))
    assert result["last_metrics"] == detailed
    assert result["training"]["metrics"] == training["metrics"]
    load_as = train._ensure_model_artifact(result)["model_artifact"]["load_as"]
    assert load_as["resume"] == {"jax": {"resume": str(last)}}
    assert load_as["evaluate"]["model_path"] == str(tmp_path / "selected.npz")


@pytest.mark.parametrize("status", ["running", "cancel_requested", "cancelled", "timeout", "failed"])
def test_job_status_precedes_both_manifests(tmp_path, status):
    training = _run(tmp_path)
    train.write_json(tmp_path / "training_manifest.json", {
        "ok": True, "status": "completed", "artifacts": {"request": "mine"},
    })
    train.write_json(tmp_path / "training_job.json", {"status": status})
    job = train.get_train_job(str(tmp_path))
    assert job["status"] == status
    assert job["training"] == training
    assert job["artifacts"]["training_log"] == str(tmp_path / "logs" / "experiment.log")
    result = train.collect_train_result(str(tmp_path))
    assert not result["ok"] and result["status"] == status
    assert result["artifacts"]["request"] == "mine"
    assert result["training"] == training


@pytest.mark.parametrize("engine", ["lightning", "jax"])
def test_partial_or_deleted_run_is_not_a_success(tmp_path, engine):
    _run(tmp_path, engine, "running")
    result = train.collect_train_result(str(tmp_path))
    assert not result["ok"] and result["status"] == "running"
    training = _run(tmp_path, engine)
    completed = train.collect_train_result(str(tmp_path))
    train.write_json(tmp_path / "training_manifest.json", completed)
    (tmp_path / training["artifacts"]["best_checkpoint"]).unlink()
    (tmp_path / "stale").touch()
    missing = train.collect_train_result(str(tmp_path))
    assert not missing["ok"]
    assert not missing["artifact_status"]["best_checkpoint"]["exists"]
    assert missing["model_artifact"]["primary_model_path"] is None


def test_legacy_backend_outputs_without_completion_signal(tmp_path, monkeypatch):
    best = tmp_path / "best.ckpt"
    best.touch()
    monkeypatch.setattr(train, "_safe_best_model", lambda path: (str(best), 1.25))
    data = tmp_path / "lightning_logs" / "experiment"
    data.mkdir(parents=True)
    (data / "metrics.csv").write_text("epoch,loss\n0,3\n1,2\n")
    result = train.collect_train_result(str(tmp_path))
    assert result["status"] == "unknown" and not result["ok"]
    assert result["best_metric"] == 1.25 and result["last_metrics"] == {"epoch": 1, "loss": 2}

    (tmp_path / "best.npz").touch()
    train.write_json(tmp_path / "manifest.json", {"backend": "jax", "best_model_path": "best.npz"})
    train.write_json(tmp_path / "metrics.json", {"energy": {"count": 5}})
    result = train.collect_train_result(str(tmp_path))
    assert result["best_checkpoint"] == str(tmp_path / "best.npz")
    assert result["last_metrics"] == {"energy": {"count": 5}}
    assert result["status"] == "unknown" and not result["ok"]


@pytest.mark.parametrize("directory", ["lightning_logs", "logs/curator-train"])
def test_legacy_csv_uses_newest_version_without_inferring_completion(tmp_path, directory):
    for version in (9, 10):
        root = tmp_path / directory / f"version_{version}"
        root.mkdir(parents=True)
        (root / "metrics.csv").write_text(f"step,loss\n{version},1.2\n")
    (tmp_path / "compiled_model.pt").touch()
    result = train.collect_train_result(str(tmp_path))
    assert result["artifacts"]["metrics_csv"] == str(root / "metrics.csv")
    assert result["last_metrics"] == {"step": 10, "loss": 1.2}
    assert result["status"] == "unknown" and not result["ok"]


@pytest.mark.parametrize("selected", [True, False])
def test_worker_checks_artifact_while_job_is_still_running(tmp_path, monkeypatch, selected):
    from curator.commands import train as commands

    request = tmp_path / "train_model_request.json"
    train.write_json(request, {"device": "cpu", "out": str(tmp_path)})
    monkeypatch.setattr(
        commands, "run_train_config", lambda _: _run(tmp_path, "jax", selected=selected, save_last=True)
    )
    assert train._run_worker(str(request)) == 0
    summary = json.loads((tmp_path / "training_manifest.json").read_text())
    assert summary["ok"] and summary["status"] == "completed"
    assert summary["training"]["engine"] == "jax"
    assert train.collect_train_result(str(tmp_path))["artifacts"]["request"] == str(request)


def test_legacy_mcp_summary_retains_worker_diagnostics(tmp_path):
    train.write_json(tmp_path / "training_manifest.json", {
        "ok": False, "status": "failed", "error_info": {"type": "BadInput"},
    })
    result = train.collect_train_result(str(tmp_path))
    assert result["error_info"]["type"] == "BadInput"
    assert not result["ok"] and result["status"] == "failed"


def test_declared_null_does_not_pick_stale_model_and_uses_csv_if_present(tmp_path):
    training = _run(tmp_path)
    training["artifacts"].update(best_checkpoint=None, metrics_csv="my-values.csv")
    training["metrics"] = {}
    train.write_json(tmp_path / "manifest.json", {
        "backend": "torch", "training": training, "best_model_path": "selected.ckpt",
    })
    (tmp_path / "my-values.csv").write_text("step,mae\n9,0.1\n")
    result = train.collect_train_result(str(tmp_path))
    assert result["best_checkpoint"] is None
    assert result["last_metrics"] == {"step": 9, "mae": 0.1}
    assert not result["ok"]


def test_worker_does_not_publish_success_after_cancellation(tmp_path, monkeypatch):
    from curator.commands import train as commands

    def cancel(_):
        _run(tmp_path)
        train.write_json(tmp_path / "training_job.json", {"status": "cancel_requested"})

    request = tmp_path / "train_model_request.json"
    train.write_json(request, {"device": "cpu", "out": str(tmp_path)})
    monkeypatch.setattr(commands, "run_train_config", cancel)
    assert train._run_worker(str(request)) == 1
    result = train.collect_train_result(str(tmp_path))
    assert not result["ok"] and result["status"] == "cancel_requested"
    assert not (tmp_path / "training_manifest.json").exists()


def test_standalone_summary_can_be_relocated(tmp_path):
    _run(tmp_path, "jax")
    saved = train.collect_train_result(str(tmp_path))
    copied = tmp_path / "copy"
    copied.mkdir()
    train.write_json(copied / "training_manifest.json", saved)
    assert not train.collect_train_result(str(copied))["ok"]
    (copied / "selected.npz").touch()
    result = train.collect_train_result(str(copied))
    assert result["ok"] and result["best_checkpoint"] == str(copied / "selected.npz")
