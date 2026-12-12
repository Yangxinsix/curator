"""Validation metrics over variable-size, partly labelled and padded JAX batches."""

from types import SimpleNamespace

import numpy as np
import pytest
from ase import Atoms

jax = pytest.importorskip("jax")
import jax.numpy as jnp

from curator.backends.jax.data import Frame, collate
from curator.backends.jax.tasks.metrics import evaluator, measure, measure_batches
from curator.backends.jax.tasks.objectives import Target, reduce_loss
from curator.core.batching import Bucket


class Harmonic:
    def atomic_energy(self, k, batch, positions):
        return 0.5 * k * jnp.sum(positions**2, axis=1)

    def energy(self, k, batch, positions):
        atomic = self.atomic_energy(k, batch, positions)
        return jax.ops.segment_sum(atomic, batch["_image_index"], len(batch["graph_mask"]))

    def atomic_charge(self, k, batch, positions):
        return batch["atomic_numbers"] / 8.


_BUCKETS = [Bucket(4, 6, 4)]
_CAL = SimpleNamespace(shift=0.5, scale=2.0)


def _frames():
    first = Frame.from_atoms(
        Atoms("HO", positions=[[1, 0, 0], [0, 2, 0]], cell=[2, 2, 2]), 1., index=7,
    )
    second = Frame.from_atoms(Atoms("H", positions=[[0, 0, 1]]), 1., index=11, domain_weight=0.5)
    second.weight = 2.0
    first.targets = dict(
        energy=4., forces=[[-1., np.nan, 0.], [0., -2., 1.]],
        atomic_energy=[1.5, np.nan], atomic_charge=[0.125, 0.],
        stress=[0., 1., np.nan, 0., 0., 0.], virial=[-2., -8., 0., 0., 0., 0.],
    )
    second.targets = dict(forces=[[0., 0., 1.]], atomic_energy=[0.5], atomic_charge=[0.125],
                          stress=[1.] * 6)  # No volume, so stress is invalid.
    return [first, second]


def test_metrics_merge_species_and_weighted_loss_across_batches(tmp_path):
    targets = (
        Target("energy", per_atom=True), Target("forces", reduction="per_species"),
        Target("atomic_energy"), Target("atomic_charge"), Target("stress"), Target("virial"),
        Target("teacher", prediction="energy_hessian_projected", only_train=True),
    )
    weights = {target.name: 1. for target in targets}
    weights.update(forces=3., teacher=100.)
    predict = evaluator(Harmonic(), _CAL, targets)
    frames = _frames()
    batch = collate(frames, _BUCKETS, "float32")
    path = tmp_path / "predictions.npz"
    result, totals = measure_batches(predict, 1., [batch], targets, weights, save_to=path)
    separate = (collate([frame], _BUCKETS, "float32") for frame in frames)
    split_result, split_totals = measure_batches(predict, 1., separate, targets[:-1], weights)
    assert result == split_result
    for key, value in totals.items():
        np.testing.assert_allclose(value, split_totals[key])

    assert "teacher" not in result and "teacher_sum" not in totals
    assert result["num_structures"] == 2
    assert result["energy"]["mae_per_atom"] == 1.
    assert result["atomic_energy"]["mae"] == 0.5
    assert result["atomic_charge"]["mae"] == pytest.approx(1 / 3)
    assert result["units"]["atomic_charge"] == "e"
    assert result["stress"]["component_count"] == 5
    assert result["stress"]["count"] == 1
    assert result["stress"]["mae"] == 0.05
    assert result["virial"]["mae"] == 0.
    forces = result["forces"]
    assert forces["count"] == 3 and forces["component_count"] == 8
    assert forces["vector_count"] == 2 and forces["mae"] == 7 / 8
    assert forces["norm_mae_by_element"] == pytest.approx({1: 3., 8: np.sqrt(5)})
    assert forces["per_species"][1]["mae"] == 4 / 5
    assert totals["forces_count"].shape == (119,)
    np.testing.assert_allclose(totals["forces_count"][[1, 8]], [5, 3])
    np.testing.assert_allclose(totals["forces_sum"][[1, 8]], [2.5, 1.25])
    expected = .25 + 3. * (.5 + 1.25/3.) / 2 + .125 + 1/3 + .25**2 / 4 / 5
    assert result["total_loss"] == pytest.approx(expected)
    assert float(reduce_loss(totals, {t.name: weights[t.name] for t in targets[:-1]})) == pytest.approx(expected)

    with np.load(path, allow_pickle=False) as saved:
        assert "teacher_pred" not in saved
        np.testing.assert_array_equal(saved["frame_index"], [7, 11])
        np.testing.assert_array_equal(saved["energy_pred"], [6., 1.5])
        np.testing.assert_array_equal(saved["energy_mask"], [True, False])
        np.testing.assert_array_equal(saved["atomic_energy_true"], [1.5, 0., .5])
        np.testing.assert_array_equal(saved["atomic_energy_mask"], [True, False, True])
        np.testing.assert_array_equal(saved["stress_mask"], [True, False])
        assert saved["stress_pred"].shape == (2, 6)
        assert saved["forces_component_mask"].sum() == 8
        assert np.isfinite(saved["forces_true"]).all()


def test_legacy_predictions_unlabelled_batch_and_empty_input(tmp_path):
    predict = evaluator(Harmonic(), _CAL)
    frames = _frames()
    for frame in frames:
        frame.targets = {}
    (energy, forces), parts = predict(1., collate(frames, _BUCKETS, "float32"))
    assert energy.shape == (4,) and forces.shape == (6, 3)
    assert int(parts["energy_count"]) == int(parts["forces_count"]) == 0
    path = tmp_path / "results.npz"
    scores = measure(predict, 1., frames, [[0], [1]], _BUCKETS, "float32", [1., 100.], save_to=path)
    assert scores == {"num_structures": 2, "units": {"energy": "eV", "forces": "eV/Angstrom"}}
    with np.load(path) as saved:
        assert saved["forces_pred"].shape == (3, 3)
        assert not saved["forces_mask"].any()
    with pytest.raises(ValueError, match="No evaluation frames"):
        measure(predict, 1., frames, [], _BUCKETS, "float32", [1., 1.])


def test_full_hessian_archive_excludes_cross_graph_pairs(tmp_path):
    targets = (Target("energy_hessian"),)
    frames = _frames()
    for frame in frames:
        n = len(frame.numbers)
        frame.targets["energy_hessian"] = np.zeros((n, 3, n, 3))
    batch = collate(frames, _BUCKETS, "float32")
    path = tmp_path / "hessian.npz"
    scores, parts = measure_batches(
        evaluator(Harmonic(), _CAL, targets), 1., [batch], targets, {"energy_hessian": 1.}, save_to=path,
    )
    assert parts["energy_hessian_count"] == 45
    assert scores["energy_hessian"]["mae"] == pytest.approx(18 / 45)
    with np.load(path) as saved:
        assert saved["energy_hessian_pred"].shape == (5, 3, 3)
        assert saved["energy_hessian_component_mask"].all()


def test_configured_per_atom_virial_and_per_species_forces_do_not_change_loss():
    from curator.backends.jax.tasks.objectives import from_config

    hydra = pytest.importorskip("hydra")

    frames = _frames()
    frames[0].targets["virial"] = [-4., -4., 0., np.nan, 0., 0.]
    frames[1].targets["virial"] = [0., 0., 0., 0., np.nan, 0.]
    batch = collate(frames, _BUCKETS, "float32")

    def evaluate(name):
        cfg = hydra.compose(config_name="train", overrides=[f"task/outputs={name}"])
        targets, weights = from_config(cfg)
        assert all(t.reduction == "mean" for t in targets)
        return measure_batches(evaluator(Harmonic(), _CAL, targets), 1., [batch], targets, weights)[0]

    with hydra.initialize_config_module(config_module="curator.configs", version_base=None):
        plain = evaluate("energy_force_virial")
        metrics = evaluate("energy_force_virial_per_species")
    assert plain["energy"] == metrics["energy"]
    assert plain["total_loss"] == metrics["total_loss"]
    assert "mae_per_atom" not in plain["virial"]
    assert "per_species" not in plain["forces"]
    virial = metrics["virial"]
    assert virial["component_count"] == 10
    assert virial["mae"] == 0.8
    assert virial["mae_per_atom"] == 0.5
    assert virial["rmse_per_atom"] == pytest.approx(np.sqrt(9/10))
    by_z = metrics["forces"]["per_species"]
    assert by_z[1]["mae"] == 4/5
    assert by_z[1]["rmse"] == pytest.approx(np.sqrt(10/5))
    assert by_z[8]["mae"] == 1.
    assert by_z[8]["rmse"] == pytest.approx(np.sqrt(5/3))
