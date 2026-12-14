"""Host reporting must preserve validation, archive and monitor precision."""

import numpy as np
import pytest

jax = pytest.importorskip("jax")
import jax.numpy as jnp

from curator.backends.jax.models import enable_x64
from curator.backends.jax.tasks import metrics, objectives


@pytest.mark.parametrize("x64", [False, True])
def test_host_scalar_loss_matches_monitor_precision(x64):
    weights = {"energy": .314, "forces": 87.3, "stress": 1.}
    totals = dict(energy_count=3, energy_sum=.7629375, forces_count=77, forces_sum=64.3891,
                  stress_count=0, stress_sum=0.)
    with enable_x64(x64):
        tiny = float(np.finfo(np.float64 if x64 else np.float32).tiny)
        for values in (totals, dict(totals, forces_sum=tiny, energy_sum=0.),
                       dict(totals, forces_count=[0, 65, 12], forces_sum=[0., 44., 20.3891])):
            assert metrics.reported_loss(values, weights) == float(objectives.reduce_loss(values, weights))


@pytest.mark.parametrize("source", ["host", "device", "downcast"])
def test_partial_species_scores_and_archives_match_device_labels(tmp_path, monkeypatch, source):
    labels = np.array([[1., np.nan, -1.], [3., 4., 0.], [1., 2., 3.], [9.] * 3], np.float32)
    batch = {
        "_image_index": np.array([0, 0, 1, 2]), "n_atoms": np.array([2, 1, 0]),
        "graph_mask": np.array([True, True, False]), "node_mask": np.array([True, True, True, False]),
        "atomic_numbers": np.array([1, 8, 1, 0]), "masks": {"teacher_forces": np.array([True, False, True])},
    }
    target = objectives.Target("aux", "forces", "teacher_forces", per_species_metrics=True)

    def predict(_, batch):
        return {"forces": jnp.zeros_like(batch["targets"]["teacher_forces"])}, {
            "aux_sum": jnp.asarray(27.), "aux_count": jnp.asarray(5),
        }

    transferred = []
    original = jax.device_get

    def capture(tree):
        observations, _ = tree
        transferred.append(observations["aux"][1] is not None)
        return original(tree)

    archive = tmp_path / "outputs.npz"
    with enable_x64(False):
        if source == "downcast":
            y = labels.astype(np.float64)
            y[0, 0] += 1e-10
        else:
            y = jax.device_put(labels) if source == "device" else labels
        batch["targets"] = {"teacher_forces": y}
        monkeypatch.setattr(jax, "device_get", capture)
        result, _ = metrics.measure_batches(predict, None, [batch], (target,), {"aux": 1.}, save_to=archive)
    assert transferred == [source != "host"]
    score = result["aux"]
    assert score["norm_mae_by_element"] == {8: 5.}
    assert score["per_species"][1] == dict(count=1, component_count=2, vector_count=0, mae=1., rmse=1.)
    assert score["per_species"][8]["count"] == 1
    assert score["per_species"][8]["vector_count"] == 1
    with np.load(archive) as saved:
        np.testing.assert_array_equal(saved["aux_mask"], [True, True, False])
        np.testing.assert_array_equal(saved["aux_true"], [[1., 0., -1.], [3., 4., 0.], [0.] * 3])
        assert saved["aux_true"].dtype == np.float32


def test_unused_step_is_skipped_before_checking_finite_loss(tmp_path, monkeypatch):
    pytest.importorskip("optax")
    from ase import Atoms
    from ase.calculators.singlepoint import SinglePointCalculator
    from ase.io import write
    from curator.backends.jax import runner
    from curator.backends.jax.train import engine

    frames = []
    for i in range(4):
        atoms = Atoms("H2", positions=[[0., 0., 0.], [0., 0., .7 + .05 * i]])
        atoms.calc = SinglePointCalculator(atoms, energy=float(i), forces=np.array([[i, 0, 0], [-i, 0, 0]]))
        frames.append(atoms)
    dataset = tmp_path / "frames.traj"
    write(dataset, frames)
    steps = []

    def update(params, ema, state, batches, lr, step):
        steps.append(step)
        used = len(steps) > 1
        return params, ema, state, jnp.asarray(np.nan), {}, jnp.asarray(used)

    monkeypatch.setattr(engine, "make_update", lambda *args, **kwargs: update)
    with pytest.raises(FloatingPointError, match="Non-finite JAX training loss"):
        runner.train({
            "device": "cpu", "run_path": str(tmp_path / "training"),
            "data": {"datapath": str(dataset), "num_train": 3, "num_val": 1, "batch_size": 1},
            "model": {"representation": {"num_interactions": 1, "num_features": 8, "num_basis": 4}},
            "trainer": {"max_epochs": 1},
        })
    assert steps == [0, 0]


def test_sampled_and_penalty_targets_keep_generated_references(tmp_path):
    targets = (objectives.Target("energy_hessian_sampled"), objectives.Target("residual_forces"))
    hessian = np.arange(36, dtype=np.float32).reshape(2, 3, 2, 3)
    batch = {
        "_image_index": np.array([0, 0]), "n_atoms": np.array([2]),
        "graph_mask": np.array([True]), "node_mask": np.array([True, True]),
        "atomic_numbers": np.array([1, 8]), "positions": np.zeros((2, 3), np.float32),
        "targets": {"energy_hessian": hessian, "residual_forces": np.ones((2, 3), np.float32)},
        "energy_hessian_sample_indices": np.array([[[1, 2]]]),
    }

    def predict(_, batch):
        zeros = jnp.zeros_like(batch["positions"])
        return {"energy_hessian_sampled": zeros[None], "residual_forces": zeros}, {
            "energy_hessian_sampled_sum": jnp.asarray(1.), "energy_hessian_sampled_count": jnp.asarray(6),
            "residual_forces_sum": jnp.asarray(0.), "residual_forces_count": jnp.asarray(6),
        }

    archive = tmp_path / "sampled.npz"
    metrics.measure_batches(predict, None, [batch], targets, [1., 1.], save_to=archive)
    with np.load(archive) as saved:
        np.testing.assert_array_equal(saved["energy_hessian_sampled_true"], hessian[1, 2])
        np.testing.assert_array_equal(saved["residual_forces_true"], np.zeros((2, 3)))
