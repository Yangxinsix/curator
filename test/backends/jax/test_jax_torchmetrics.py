"""Check optional TorchMetrics on host observations after JAX validation."""

import subprocess
import sys

import numpy as np
import pytest

from curator.backends.jax.tasks import torchmetrics


def test_disabled_does_not_import_torch():
    subprocess.run([sys.executable, "-c", """
import sys
from curator.backends.jax.tasks.torchmetrics import from_config
assert not from_config({})
assert not from_config({"jax": {"torchmetrics": False}, "task": {"outputs": ["energy"]}})
assert "torch" not in sys.modules and "torchmetrics" not in sys.modules
"""], check=True)


def _cfg(metrics):
    return {"jax": {"torchmetrics": True}, "task": {"outputs": {"forces": {"metrics": metrics}}}}


def test_invalid_metric_configuration():
    with pytest.raises(ValueError, match="jax.torchmetrics"):
        torchmetrics.from_config({"jax": {"torchmetrics": "true"}})
    with pytest.raises(ValueError, match="task.outputs.forces.metrics.bad"):
        torchmetrics.from_config(_cfg({"bad": {"_target_": "torchmetrics.classification.Accuracy"}}))
    pytest.importorskip("torchmetrics")
    with pytest.raises(ValueError, match="Unknown task.outputs.forces.metrics.bad"):
        torchmetrics.from_config(_cfg({"bad": {"_target_": "torchmetrics.regression.Missing"}}))
    with pytest.raises(ValueError, match="num_outputs"):
        torchmetrics.from_config(_cfg({"bad": {"_target_": "torchmetrics.regression.MeanSquaredError",
                                               "num_outputs": 2}}))


def test_cpu_metrics_filter_components_accumulate_and_reset_by_domain(monkeypatch):
    pytest.importorskip("jax")
    torch = pytest.importorskip("torch")
    regression = pytest.importorskip("torchmetrics.regression")
    import jax.numpy as jnp

    from curator.backends.jax.tasks import objectives, observables
    from curator.backends.jax.tasks.calibration import Calibration
    from curator.backends.jax.tasks.metrics import measure_batches

    cfg = _cfg({
        "mae": {"_target_": "torchmetrics.regression.MeanAbsoluteError"},
        "mse": {"_target_": "torchmetrics.regression.MeanSquaredError"},
        "rmse": {"_target_": "torchmetrics.regression.MeanSquaredError", "squared": False},
        "by_element": {"_target_": "curator.train.PerSpeciesMAE"},
    })
    targets, weights = objectives.from_config(cfg)
    cal = Calibration(scale=2.)
    sizes = []
    real_update = regression.MeanAbsoluteError.update

    def check(self, pred, truth):
        assert pred.device.type == truth.device.type == self.device.type == "cpu"
        assert pred.ndim == truth.ndim == 1 and torch.isfinite(truth).all()
        sizes.append(truth.numel())
        return real_update(self, pred, truth)

    monkeypatch.setattr(regression.MeanAbsoluteError, "update", check)
    templates = torchmetrics.from_config(cfg)
    assert set(templates["forces"]) == {"mae", "mse", "rmse"}

    def predict(k, batch):
        raw = {"forces": jnp.full_like(batch["positions"], k)}
        return observables.physical(raw, batch, cal), objectives.errors(raw, batch, cal, targets)

    def batch(y, labeled=True):
        return {
            "_image_index": np.array([0, 1, 2]), "n_atoms": np.array([1, 1, 0]),
            "graph_mask": np.array([True, True, False]), "node_mask": np.array([True, True, False]),
            "atomic_numbers": np.array([1, 6, 0]), "positions": np.zeros((3, 3), np.float32),
            "targets": {"forces": np.array([y, [99.] * 3, [99.] * 3], np.float32)},
            "masks": {"forces": np.array([labeled, False, True])},
            "weight": np.array([0.5, 1., 1.]),
        }

    first, second = batch([1., np.nan, -1.]), batch([6., np.nan, np.nan])
    missing = batch([99., 99., 99.], labeled=False)

    def evaluate(batches, extra):
        return measure_batches(predict, 1., batches, targets, weights, torchmetrics=extra)[0]

    batches = [missing, first, second]
    result = evaluate(batches, templates)
    assert sizes == [2, 1]
    expected = {"mae": 8 / 3, "mse": 26 / 3, "rmse": np.sqrt(26 / 3)}
    assert result["forces"].pop("torchmetrics") == pytest.approx(expected)
    assert result == evaluate(batches, None)
    assert "per_species" in result["forces"]
    other = evaluate([second], templates)
    assert other["forces"]["torchmetrics"] == {"mae": 4., "mse": 16., "rmse": 4.}
    assert "forces" not in evaluate([missing], templates)
    assert all(not metric.update_called for metric in templates["forces"].values())


def test_hydra_list_preserves_output_alias_and_native_metrics():
    pytest.importorskip("torchmetrics")
    outputs = [
        {"name": "custom", "prediction_property": "energy",
         "metrics": {"my_error": {"_target_": "torchmetrics.regression.MeanAbsoluteError"}}},
        {"name": "energy", "metrics": {"mae": {"_target_": "curator.train.PerAtomMAE"}}},
    ]
    cfg = {"jax": {"torchmetrics": True}, "task": {"outputs": outputs}}
    templates = torchmetrics.from_config(cfg)
    assert list(templates) == ["custom"]
    assert list(templates["custom"]) == ["my_error"]
