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
])
def test_unsupported_callbacks_fail_during_preflight(entry, reason):
    with pytest.raises(ValueError, match=reason):
        runner.validate_config({"trainer": {"callbacks": [entry]}})


def test_failed_run_finalizes_logger(tmp_path, monkeypatch):
    from pytorch_lightning.loggers import CSVLogger
    events = []
    monkeypatch.setattr(CSVLogger, "finalize", lambda self, status: events.append(status))
    cfg = runner.validate_config({"data": {"datapath": "sample.traj"}, "jax": {"lightning_logger": True}})
    with pytest.raises(RuntimeError, match="interrupted"):
        with loggers.lightning_logger(cfg, tmp_path, "painn", 1):
            raise RuntimeError("interrupted")
    assert events == ["failed"]
