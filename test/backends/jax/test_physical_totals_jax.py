"""Physical error sums for combining JAX validation domains."""

import numpy as np
import pytest

pytest.importorskip("jax")
import jax.numpy as jnp

from curator.backends.jax.data import Frame, collate
from curator.backends.jax.tasks.calibration import Calibration
from curator.backends.jax.tasks.metrics import evaluator, measure_batches
from curator.backends.jax.tasks.objectives import Target
from curator.core.batching import Bucket


class ZeroEnergy:
    def energy(self, params, batch, positions):
        return jnp.zeros_like(batch["n_atoms"], dtype=positions.dtype)


def _frame(numbers, *, weight=1., domain_weight=1., **labels):
    return Frame(
        np.array(numbers), np.zeros((len(numbers), 3)), np.eye(3), np.zeros(3, bool),
        np.empty((0, 2), int), np.empty((0, 3), int), labels, weight, domain_weight=domain_weight,
    )


def _pack(*frames):
    return collate(frames, [Bucket(4, 6, 0)], "float32")


@pytest.mark.parametrize("options", [{"per_species_metrics": True}, {"reduction": "per_species"}])
def test_unweighted_physical_totals_over_padded_batches(options):
    targets = (
        Target("energy", label="teacher_energy"), Target("energy_pa", prediction="energy"),
        Target("F", prediction="forces", loss="vector_mae", **options),
        Target("virial", per_atom_metrics=True), Target("stress", per_atom_metrics=True),
        Target("train_only", prediction="energy", only_train=True),
    )
    weights = {t.name: 3. for t in targets}
    # The physical prediction is 0.5 eV per atom with zero forces and virial.
    predict = evaluator(ZeroEnergy(), Calibration(shift=.5, scale=2.), targets)
    first = _frame(
        [1, 8], weight=3., energy=-2., teacher_energy=5.,
        forces=[[-3., np.nan, 0.], [0., -2., 1.]], virial=[2., -4., np.nan, 0., 0., 0.],
    )
    second = _frame([1], domain_weight=0., teacher_energy=-.5, forces=[[0., 0., 4.]])
    batches = [_pack(first, _frame([6])), _pack(second)]
    before, loss_before = measure_batches(predict, None, batches, targets, weights)
    physical = {}
    result, loss = measure_batches(
        predict, None, iter(batches), targets, weights, physical_totals=physical,
    )
    assert result == before
    assert loss.keys() == loss_before.keys()
    for key in loss:
        np.testing.assert_array_equal(loss[key], loss_before[key])
    assert "stress" not in result
    assert result["F"]["vector_count"] == 2
    assert physical == {
        "energy": (5., 17., 2), ("energy", "pa"): (3., 5., 2),
        "energy_pa": (3., 9., 1), ("energy_pa", "pa"): (1.5, 2.25, 1),
        "F": (10., 30., 8), ("F", 1): (7., 25., 5), ("F", 8): (3., 5., 3),
        "virial": (6., 20., 5), ("virial", "pa"): (3., 5., 5),
        "stress": (0., 0., 0), ("stress", "pa"): (0., 0., 0),
    }
    for values in physical.values():
        assert tuple(map(type, values)) == (float, float, int)


def test_unlabeled_energy_and_legacy_prediction_tuple():
    predict = evaluator(ZeroEnergy(), Calibration())
    physical = {}
    result, _ = measure_batches(
        predict, None, [_pack(_frame([1], forces=[[1., -1., np.nan]]))],
        (Target("energy"), Target("forces")), [1., 100.], physical_totals=physical,
    )
    assert "energy" not in result
    assert physical == {
        "energy": (0., 0., 0), ("energy", "pa"): (0., 0., 0), "forces": (2., 2., 2),
    }
