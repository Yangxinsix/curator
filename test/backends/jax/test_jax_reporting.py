"""JAX training inherits reporting configuration from trainer and task."""

import csv
from pathlib import Path
import subprocess
import sys

import pytest

from curator.backends.jax import runner
from curator.backends.jax.tasks import torchmetrics
from curator.backends.jax.train import loggers
from curator.config_utils import read_user_config


EXAMPLE = Path(__file__).resolve().parents[3] / "example/train/jax.yaml"


def test_preflight_evaluation_and_unconfigured_runs_do_not_import_training_frameworks():
    subprocess.run([sys.executable, "-c", """
import sys
from curator.backends.jax import runner
from curator.backends.jax.tasks import torchmetrics
from curator.backends.jax.train import loggers
from curator.config_utils import read_user_config
cfg = runner.validate_config(read_user_config(sys.argv[1]))
assert loggers.logger_spec(cfg)["_target_"].endswith(".CSVLogger")
assert torchmetrics.enabled(cfg)
runner.validate_config(dict(model_path="best.npz", datapath="sample.traj"), evaluate=True)
plain = runner.validate_config({"data": {"datapath": "sample.traj"}})
with loggers.lightning_logger(plain, None, "painn", 1) as logger:
    assert logger is None
assert torchmetrics.from_config(plain) == {}
native = {"mae": {"_target_": "curator.train.PerAtomMAE"}}
score = {"mae": {"_target_": "torchmetrics.regression.MeanAbsoluteError"}}
outputs = {"energy": {"metrics": native}, "forces": {"metrics": score, "only_train": True},
           "energy_distill": {"metrics": score}}
assert torchmetrics.from_config({"task": {"outputs": outputs}}) == {}
assert not {"jax", "torch", "torchmetrics", "lightning", "pytorch_lightning"} & set(sys.modules)
""", str(EXAMPLE)], check=True)


@pytest.mark.parametrize("trainer, jax, expected", [
    ({}, {}, None),
    ({}, {"lightning_logger": True}, True),
    ({"logger": None}, {"lightning_logger": True}, None),
    ({"logger": False}, {"lightning_logger": True}, None),
    ({"logger": True}, {}, True),
    ({"logger": True}, {"lightning_logger": None}, True),
    ({"logger": True}, {"lightning_logger": False}, None),
])
def test_logger_precedence(trainer, jax, expected):
    assert loggers.logger_spec({"trainer": trainer, "jax": jax}) is expected


@pytest.mark.parametrize("options, reason", [
    ({"jax": {"lightning_logger": 1}}, "jax.lightning_logger"),
    ({"jax": {"torchmetrics": "false"}}, "jax.torchmetrics"),
    ({"trainer": {"logger": ["logger"]}}, "trainer.logger"),
    ({"trainer": {"logger": {}}}, "trainer.logger"),
    ({"task": {"outputs": {"energy": {"metrics": ["mae"]}}}}, "task.outputs.energy.metrics"),
    ({"task": {"outputs": {"energy": {"metrics": {"other": {"_target_": "unsupported.Metric"}}}}}},
     "task.outputs.energy.metrics.other"),
])
def test_preflight_rejects_unsupported_reporting_options(options, reason):
    with pytest.raises(ValueError, match=reason):
        runner.validate_config({"data": {"datapath": "sample.traj"}, **options})


@pytest.mark.parametrize("overrides", [[], ["jax.lightning_logger=true", "jax.torchmetrics=true"]])
def test_automatic_and_explicit_reporting_use_the_same_metrics_and_csv(tmp_path, overrides):
    import numpy as np

    cfg = runner.validate_config(read_user_config(EXAMPLE, overrides=[*overrides, f"run_path={tmp_path}"]))
    if not overrides:
        assert cfg["jax"]["lightning_logger"] is cfg["jax"]["torchmetrics"] is None
    templates = torchmetrics.from_config(cfg)
    assert set(templates) == {"energy", "forces"}
    group = templates["energy"]
    torchmetrics.update(group, "energy", np.array([3., 4.]), np.array([0., 0.]))
    configured = torchmetrics.compute(group, "energy")
    assert configured == pytest.approx({"mae": 3.5, "rmse": np.sqrt(12.5)})
    # Keep the native result available, but give the requested metric the monitor name.
    result = {"energy": {"mae": 9., "torchmetrics": configured}, "total_loss": 1.}
    scalars = loggers.validation_scalars(result, {"energy_sum": 2., "energy_count": 2}, {"energy": 1.})
    assert result["energy"]["mae"] == 9.
    with loggers.lightning_logger(cfg, tmp_path, "painn", 1) as logger:
        logger.log_metrics(scalars, step=1)
        logger.save()
    with (tmp_path / "logs/curator-train/version_0/metrics.csv").open() as f:
        rows = csv.DictReader(f)
        assert rows.fieldnames.count("val_energy_mae") == 1
        assert float(next(rows)["val_energy_mae"]) == configured["mae"]


def test_cli_legacy_opt_out_overrides_public_defaults():
    cfg = runner.validate_config(read_user_config(
        EXAMPLE, overrides=["jax.lightning_logger=false", "jax.torchmetrics=false"],
    ))
    assert cfg["trainer"]["logger"]["_target_"].endswith(".CSVLogger")
    assert loggers.logger_spec(cfg) is None
    assert not torchmetrics.enabled(cfg)
    assert torchmetrics.from_config(cfg) == {}


def test_disabled_public_logger_keeps_configured_validation_metrics():
    cfg = runner.validate_config(read_user_config(EXAMPLE, overrides=["trainer.logger=false"]))
    assert loggers.logger_spec(cfg) is None
    assert torchmetrics.enabled(cfg)


@pytest.mark.parametrize("target", ["pytorch_lightning.loggers.MissingLogger", "builtins.dict"])
def test_unknown_or_incompatible_logger_names_the_setting(tmp_path, target):
    cfg = {"trainer": {"logger": {"_target_": target}}}
    with pytest.raises(ValueError, match="trainer.logger"):
        with loggers.lightning_logger(cfg, tmp_path, "painn", 1):
            pytest.fail("Invalid loggers must fail before the first update")
