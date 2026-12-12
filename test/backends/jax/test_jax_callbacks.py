"""Reporting policies can be validated without importing the training stack."""

import pytest

from curator.backends.jax import runner
from curator.backends.jax.train import callbacks, loggers


def test_no_implicit_early_stop_or_scheduler_when_disabled():
    cfg = runner.validate_config({"data": {"datapath": "sample.traj"}, "task": {"scheduler": None}, "trainer": {"callbacks": None}})
    settings = callbacks.settings(cfg, callbacks.resolve(cfg["trainer"]))
    assert not settings["step"]["decay"]
    assert settings["patience"] is None
    state = dict(lr=.01, bad_epochs=0, best=None)
    for index in range(60):
        assert callbacks.advance(state, settings, {"val_total_loss": 1.}) == (index == 0)
    assert state == dict(lr=.01, bad_epochs=0, best=1.)


def test_max_monitor_and_missing_value():
    policies = {"_target_": "pytorch_lightning.callbacks.ModelCheckpoint",
                "mode": "max", "monitor": "val_energy_score"}
    cfg = runner.validate_config({"data": {"datapath": "sample.traj"}, "trainer": {"callbacks": {"checkpoint": policies}}})
    settings = callbacks.settings(cfg, callbacks.resolve(cfg["trainer"]))
    state = dict(best=None, lr_best=None, lr_bad_epochs=0)
    for score, improved in ((.6, True), (.9, True), (.8, False)):
        assert callbacks.advance(state, settings, {"val_total_loss": 1., "val_energy_score": score}) == improved
    assert state["best"] == .9
    with pytest.raises(ValueError, match="val_energy_score"):
        callbacks.advance(state, settings, {"val_total_loss": 1.})


@pytest.mark.parametrize("entry,reason", [
    ({"_target_": "curator.train.FreezeSchedule"}, "FreezeSchedule"),
    ({"_target_": "pytorch_lightning.callbacks.ModelCheckpoint", "save_top_k": 3}, "save_top_k"),
    ({"_target_": "other.EarlyStopping"}, "other.EarlyStopping"),
    ({"_target_": "pytorch_lightning.callbacks.EarlyStopping", "mode": "auto"}, "mode"),
    ({"_target_": "pytorch_lightning.callbacks.ModelCheckpoint", "monitor": 2}, "monitor"),
])
def test_unsupported_callbacks_fail_during_preflight(entry, reason):
    with pytest.raises(ValueError, match=reason):
        runner.validate_config({"trainer": {"callbacks": [entry]}})


@pytest.mark.parametrize("field", ["val_check_interval", "limit_train_batches", "limit_val_batches"])
def test_one_batch_is_distinct_from_a_full_epoch(field):
    cfg = {"data": {"datapath": "sample.traj"}, "trainer": {field: 1}}
    with pytest.raises(ValueError, match=field):
        runner.validate_config(cfg)
    cfg["trainer"][field] = 1.0
    runner.validate_config(cfg)


def test_failed_run_finalizes_logger(tmp_path, monkeypatch):
    from pytorch_lightning.loggers import CSVLogger
    events = []
    monkeypatch.setattr(CSVLogger, "finalize", lambda self, status: events.append(status))
    cfg = runner.validate_config({"data": {"datapath": "sample.traj"}, "jax": {"lightning_logger": True}})
    with pytest.raises(RuntimeError, match="interrupted"):
        with loggers.lightning_logger(cfg, tmp_path, "painn", 1):
            raise RuntimeError("interrupted")
    assert events == ["failed"]


def _monitor_cfg(*overrides, monitor="val_forces_rmse"):
    from curator.config_utils import read_user_config

    cfg = read_user_config(
        {"training_backend": "jax", "data": {"datapath": "sample.traj"}},
        overrides=[f"trainer.callbacks.model_checkpoint.monitor={monitor}", *overrides],
    )
    return runner.validate_config(cfg)


def _settings(cfg):
    return callbacks.settings(cfg, callbacks.resolve(cfg["trainer"]))


@pytest.mark.parametrize("flag", [None, False])
def test_resume_legacy_custom_monitor_keeps_native_definition(flag):
    from curator.backends.jax.tasks import torchmetrics

    cfg = _monitor_cfg()
    cfg["jax"]["torchmetrics"] = flag
    saved = {"settings": {"best": {"monitor": "val_forces_rmse", "mode": "min"}}}
    callbacks.restore_reporting(cfg, saved)
    assert not torchmetrics.enabled(cfg)
    assert "metrics" not in _settings(cfg)
    assert _settings(cfg)["best"] == saved["settings"]["best"]


def test_resume_rejects_switching_custom_metric_to_native_by_explicit_opt_out():
    pytest.importorskip("jax")
    from curator.backends.jax import checkpoint

    cfg = _monitor_cfg()
    saved = dict(format=checkpoint.FORMAT, progress={}, sampler={"batch_size": 1}, settings=_settings(cfg))
    assert saved["settings"]["metrics"]
    cfg["jax"].update(torchmetrics=False, lightning_logger=False)
    callbacks.restore_reporting(cfg, saved)
    assert loggers.logger_spec(cfg) is None
    assert "metrics" not in _settings(cfg)
    with pytest.raises(ValueError, match="settings changed"):
        checkpoint.verify_resume(saved, {"settings": _settings(cfg)})


@pytest.mark.parametrize("name", ["val_forces_rmse_global", "val_energy_mae_pa/domain/target"])
def test_physical_monitor_is_independent_of_reporting_on_resume(name):
    from curator.backends.jax.tasks import torchmetrics

    cfg = _monitor_cfg(monitor=name)
    saved = {"settings": _settings(cfg), "reporting": {"torchmetrics": True}}
    assert "metrics" not in saved["settings"]
    callbacks.restore_reporting(cfg, saved)
    assert torchmetrics.enabled(cfg)
    cfg["jax"].update(torchmetrics=False, lightning_logger=False)
    assert _settings(cfg) == saved["settings"]


@pytest.mark.parametrize("flag", [None, True])
def test_resume_old_explicit_torchmetrics_with_only_native_metrics(flag):
    pytest.importorskip("jax")
    from curator.backends.jax import checkpoint

    cfg = _monitor_cfg("task/outputs=energy_force_virial_per_species", "jax.torchmetrics=true")
    # Legacy v2 saved the configured metric specs on explicit opt-in, even
    # when all configured metrics were Curator per-atom or per-species scores.
    old = _settings(cfg)
    old["metrics"] = [out["metrics"] for out in cfg["task"]["outputs"]]
    saved = dict(format=checkpoint.FORMAT, progress={}, sampler={"batch_size": 1}, settings=old)
    cfg["jax"]["torchmetrics"] = flag
    callbacks.restore_reporting(cfg, saved)
    checkpoint.verify_resume(saved, {"settings": _settings(cfg)})


def test_resume_modern_python_config_retains_automatic_metric_reporting():
    from curator.backends.jax.tasks import torchmetrics

    cfg = runner.validate_config({
        "data": {"datapath": "sample.traj"},
        "task": {"outputs": [{"name": "forces", "metrics": {
            "mae": {"_target_": "torchmetrics.regression.MeanAbsoluteError"},
        }}]},
    })
    assert "torchmetrics" not in cfg["jax"] and torchmetrics.enabled(cfg)
    saved = {"settings": _settings(cfg), "reporting": {"logger": None, "torchmetrics": True}}
    callbacks.restore_reporting(cfg, saved)
    assert torchmetrics.enabled(cfg)


def test_resume_automatic_defaults_respect_previous_explicit_metric_opt_out():
    from curator.backends.jax.tasks import torchmetrics

    cfg = _monitor_cfg(monitor="val_total_loss")
    assert torchmetrics.enabled(cfg)
    saved = {"settings": _settings(cfg), "reporting": {"logger": None, "torchmetrics": False}}
    callbacks.restore_reporting(cfg, saved)
    assert not torchmetrics.enabled(cfg)


def test_plain_python_monitor_drives_checkpoint_stop_and_plateau():
    monitor = "val_forces_rmse_global"
    cfg = runner.validate_config({"monitor": monitor, "data": {"datapath": "sample.traj"}})
    settings = _settings(cfg)
    progress = dict(best=None, stop_best=None, bad_epochs=0, lr_best=None, lr_bad_epochs=0)
    assert callbacks.advance(progress, settings, {"val_total_loss": 10., monitor: .25})
    assert progress["best"] == progress["stop_best"] == progress["lr_best"] == .25
