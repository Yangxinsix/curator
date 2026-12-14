"""Auxiliary weights change only on complete validation windows."""

from types import SimpleNamespace

import pytest

from curator.train import DistillLossWeightSchedule


def test_distillation_weight_uses_current_metrics_and_restores_once():
    schedule = DistillLossWeightSchedule("feature", "val_forces_mae", 1., factor=.2)
    output = SimpleNamespace(name="feature", loss_weight=10.)
    model = SimpleNamespace(outputs=[output], validation_metrics={})
    trainer = SimpleNamespace(
        sanity_checking=False, fast_dev_run=False, state=SimpleNamespace(fn="fit"),
        current_epoch=2, global_step=10, callback_metrics={"val_forces_mae": .5},
        is_global_zero=True, loggers=[],
    )
    schedule.on_fit_start(trainer, model)
    for value in [None, 2., float("nan"), 1.05]:
        if value is not None:
            model.validation_metrics["val_forces_mae"] = value
        schedule.on_validation_end(trainer, model)
    assert output.loss_weight == 10.
    model.validation_metrics["val_forces_mae"] = .99
    trainer.sanity_checking = True
    schedule.on_validation_end(trainer, model)
    trainer.sanity_checking = False
    model._pending_batches = [1]
    schedule.on_validation_end(trainer, model)
    assert output.loss_weight == 10.
    model._pending_batches = []
    schedule.on_validation_end(trainer, model)
    assert output.loss_weight == 2.
    state = schedule.state_dict()
    assert state == dict(original_weight=10., reduced=True, reduced_epoch=2, reduced_step=10)

    restored = DistillLossWeightSchedule("feature", "val_forces_mae", 1., factor=.2)
    output.loss_weight = 10.
    restored.on_fit_start(trainer, model)
    restored.load_state_dict(state)
    restored.on_train_start(trainer, model)
    trainer.global_step = 12
    restored.on_validation_end(trainer, model)
    assert output.loss_weight == 2.
    assert restored.state_dict() == state


@pytest.mark.parametrize("options", [
    {"factor": 0}, {"factor": 1.1}, {"reference_value": -1}, {"relative_tolerance": float("inf")},
])
def test_schedule_rejects_invalid_thresholds(options):
    with pytest.raises(ValueError):
        DistillLossWeightSchedule("feature", "val_forces_mae", **{"reference_value": 1., **options})


def test_offline_feature_schedule_survives_a_lightning_restart(tmp_path, monkeypatch):
    import json
    import logging
    from pathlib import Path

    apsw = pytest.importorskip("apsw")
    import torch
    from curator.commands.train import run_train_config
    from curator.config_utils import read_user_config
    from curator.data import properties as p
    from curator.data.sql_database import QMDatabase, STANDARD_COLUMN_SPECS

    labels = tmp_path / "labels.sqlite"
    db = QMDatabase(
        labels, flags=apsw.SQLITE_OPEN_READWRITE | apsw.SQLITE_OPEN_CREATE,
        extra_columns={p.teacher_node_features: STANDARD_COLUMN_SPECS[p.node_final_feature]},
    )
    for d in [.7, .8, .9, 1.]:
        db.add_data({
            p.Z: [1, 1], p.positions: [[0., 0., 0.], [0., 0., d]],
            p.energy: d * d / 2, p.forces: [[0., 0., d], [0., 0., -d]],
            p.teacher_node_features: torch.ones(2, 3),
        })
    db.close()
    logger = logging.getLogger("curator")
    monkeypatch.setattr(logger, "handlers", [])
    monkeypatch.setattr(logger, "propagate", False)

    def fit(name, epochs, *, resume=None, factor=.5):
        run = tmp_path / name
        config = read_user_config({
            "device": "cpu", "deploy_model": False, "run_path": str(run),
            "data": {"datapath": str(labels), "num_train": 2, "num_val": 2,
                     "batch_size": 2, "pin_memory": False, "train_val_split": "sequential"},
            "model": {"representation": {"num_interactions": 1, "num_features": 8, "num_basis": 4}},
            "trainer": {"accelerator": "cpu", "max_epochs": epochs,
                        "enable_progress_bar": False, "enable_model_summary": False},
            "model_path": {"mode": "resume", "path": str(resume)} if resume else None,
        }, overrides=[
            "task/outputs=energy_force_node_feature_distill", "task.teacher_node_features=3",
            "+task.loss_weights.node_feature_distill=2.", "task/distill=offline",
            f"task.distill.teacher_labels_path={labels}",
            "+trainer/callbacks@trainer.callbacks.feature_schedule=distill_loss_weight_schedule",
            "trainer.callbacks.feature_schedule.output_name=node_feature_distill",
            "trainer.callbacks.feature_schedule.reference_value=1000000.",
            f"trainer.callbacks.feature_schedule.factor={factor}",
        ])
        try:
            run_train_config(config)
        finally:
            while logger.handlers:
                logger.handlers.pop().close()
        manifest = json.loads((run / "manifest.json").read_text())
        saved = torch.load(Path(manifest["last_model_path"]), map_location="cpu", weights_only=False)
        schedule = DistillLossWeightSchedule("node_feature_distill", "val_forces_mae", 1e6)
        state = saved["callbacks"][schedule.state_key]
        assert state == dict(original_weight=2., reduced=True, reduced_epoch=0, reduced_step=1)
        assert next(o for o in saved["outputs"] if o.name == "node_feature_distill").loss_weight == 1.
        return saved["state_dict"]

    full = fit("full", 2)
    fit("split", 1)
    resumed = fit("restarted", 2, resume=tmp_path / "split")
    torch.testing.assert_close(full, resumed, rtol=0., atol=0.)
    with pytest.raises(ValueError, match="objective changed"):
        fit("new-factor", 2, resume=tmp_path / "split", factor=.75)
