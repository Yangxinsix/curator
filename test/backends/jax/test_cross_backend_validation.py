"""Checkpoint ranking must agree on physical force components across domains."""

from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("jax")
pytest.importorskip("optax")
torch = pytest.importorskip("torch")
regression = pytest.importorskip("torchmetrics.regression")
pytest.importorskip("pytorch_lightning")

from curator.backends.jax.tasks.calibration import Calibration
from curator.backends.jax.tasks.metrics import evaluator
from curator.backends.jax.tasks.objectives import Target
from curator.backends.jax.train.engine import _validate
from curator.data import properties as p
from curator.layer import GlobalRescaleShift, GradientOutput
from curator.model import LitNNP, NeuralNetworkPotential
from curator.train.model_output import ModelOutput


class _Harmonic(torch.nn.Module):
    """Both backends differentiate the same energy, one structure per batch."""

    @staticmethod
    def energy(params, batch, positions):
        return (positions ** 2).sum().reshape(1) / 2

    def forward(self, batch):
        batch[p.energy] = self.energy(None, batch, batch[p.positions])
        return batch


def _frame(residual, domain, scale):
    n = len(residual) if residual is not None else 2
    positions = np.arange(1, 3 * n + 1, dtype=np.float32).reshape(n, 3) / 4
    targets = {} if residual is None else {p.forces: -scale * positions - np.asarray(residual, np.float32)}
    return {
        p.positions: positions, p.n_atoms: np.array([n]), p.Z: np.ones(n, np.int32),
        p.image_idx: np.zeros(n, np.int32), p.domain: np.array([domain]),
        "graph_mask": np.array([True]), "node_mask": np.ones(n, bool), "targets": targets,
    }


def _validate_both(domains, scale=1.0):
    frames = {str(i): [_frame(error, i, scale) for error in domain] for i, domain in enumerate(domains)}
    potential = _Harmonic()
    model = NeuralNetworkPotential(potential, output_modules=[
        GradientOutput(grad_on_positions=True, grad_on_edge_diff=False),
        GlobalRescaleShift([p.HeadConfig(key=p.energy, scale_by=scale, shift_by=0.)]),
    ])
    output = ModelOutput(p.forces, torch.nn.MSELoss(), metrics={
        "rmse": regression.MeanSquaredError(squared=False), "mae": regression.MeanAbsoluteError(),
    })
    task = LitNNP(model, [output], torch.optim.Adam).eval()
    modules = {name: SimpleNamespace(val_dataset=data) for name, data in frames.items()}
    task.trainer = SimpleNamespace(datamodule=SimpleNamespace(domain_modules=modules), log_every_n_steps=100)
    logged = {}
    task.log = lambda name, value, **kwargs: logged.update({name: float(value)})
    task.setup("validate")
    for index, batches in enumerate(frames.values()):
        for step, frame in enumerate(batches, start=1):
            batch = {key: torch.from_numpy(value) for key, value in frame.items() if key != "targets"}
            batch.update({key: torch.from_numpy(value) for key, value in frame["targets"].items()})
            batch[p.positions].requires_grad_()
            task.validation_step(batch, step, dataloader_idx=index)
    task._log_epoch("val")

    streams = {
        name: SimpleNamespace(validation=lambda targets, step, data=batches: data)
        for name, batches in frames.items()
    }
    targets = (Target(p.forces),)
    predict = evaluator(potential, Calibration(scale=scale), targets)
    _, scalars = _validate(predict, None, streams, targets, {p.forces: 1.}, 1, {})
    return {"torch": logged, "jax": scalars}


def test_global_force_rmse_ranks_checkpoints_by_component_count():
    # One frame per domain, with one atom in the first and three in the second.
    a = _validate_both(([np.ones((1, 3))], [np.full((3, 3), 3.)]))
    b = _validate_both(([np.full((1, 3), 2.5)], [np.full((3, 3), 2.5)]))
    assert a["torch"]["val_total_loss"] == pytest.approx(5.)
    assert a["jax"]["val_total_loss"] == pytest.approx(7.)
    assert b["torch"]["val_total_loss"] == b["jax"]["val_total_loss"] == pytest.approx(6.25)
    for backend in ("torch", "jax"):
        for run, rmse in ((a, np.sqrt(7.)), (b, 2.5)):
            scores = run[backend]
            assert scores["val_forces_component_count_global"] == 12
            assert scores["val_forces_mae_global"] == pytest.approx(2.5)
            assert scores["val_forces_rmse_global"] == pytest.approx(rmse)
        assert b[backend]["val_forces_rmse_global"] < a[backend]["val_forces_rmse_global"]


def test_global_force_metrics_skip_unlabeled_domain_and_partial_nan():
    # Two batches in the first domain, no forces in the second. Physical
    # absolute errors 0 through 7 must survive the normalization used for loss.
    results = _validate_both((
        [[[1., np.nan, -2.]], [[0., -3., 4.], [np.nan, np.nan, 5.]]],
        [None],
        [[[6., -7., np.nan]]],
    ), scale=2.)
    for scores in results.values():
        for i, count in enumerate((6, 0, 2)):
            assert scores[f"val_forces_count/dataloader_idx_{i}"] == count
            assert scores[f"val_forces_component_count/domain/{i}"] == count
        assert "val_forces_rmse/domain/1" not in scores
        assert scores["val_forces_rmse/domain/2"] == pytest.approx(np.sqrt(42.5))
        assert scores["val_forces_loss/dataloader_idx_0"] == pytest.approx(55 / (6 * 4))
        assert scores["val_forces_component_count_global"] == 8
        assert scores["val_forces_mae_global"] == pytest.approx(3.5)
        assert scores["val_forces_rmse_global"] == pytest.approx(np.sqrt(17.5))
