"""Validation ranking and physical summaries without either training framework."""

from dataclasses import asdict
import json
from math import sqrt

import pytest

from curator.core.training import Decision, Monitor, Policy, TrainingState, Validation, decide, training_record
from curator.core.validation import metric_info, summarize


def _event(sequence, metrics, *, epoch=1, eligible=True):
    # Validation can run more than once between optimizer updates.
    return Validation(sequence=sequence, epoch=epoch, batches=8, updates=4, global_step=4,
                      metrics=metrics, eligible=eligible)


def test_independent_monitors_count_only_new_eligible_validations_after_resume():
    policy = Policy(Monitor("quality", "max"), Monitor("loss"), patience=2, min_delta=.25)
    state = TrainingState()
    assert decide(policy, state, _event(1, {}, eligible=False)) == (state, Decision())
    state, decision = decide(policy, state, _event(1, {"quality": .5, "loss": 1.}))
    assert decision == Decision(save_best=True)
    state, decision = decide(policy, state, _event(2, {"quality": .75, "loss": .75}))
    assert decision == Decision(save_best=True)
    assert state.best_validation == 2 and state.stop_best == 1. and state.bad_epochs == 1

    restored = TrainingState(**json.loads(json.dumps(asdict(state))))
    for ignored in (_event(1, {}), _event(2, {}), _event(3, {}, eligible=False)):
        assert decide(policy, restored, ignored) == (state, Decision())
    final, decision = decide(policy, restored, _event(3, {"quality": .75, "loss": 1.}))
    assert decision == Decision(should_stop=True)
    assert final.last_validation == 3 and final.best_validation == 2 and final.bad_epochs == 2


@pytest.mark.parametrize("mode,first,current", [("min", 1.1, 1.), ("max", 1., 1.1)])
def test_min_delta_boundary_matches_lightning_strict_comparison(mode, first, current):
    # Subtracting the two scores first rounds this difference above 0.1.
    monitor = Monitor("score", mode)
    policy = Policy(monitor, monitor, patience=0, min_delta=.1)
    state, _ = decide(policy, TrainingState(), _event(1, {"score": first}))
    state, decision = decide(policy, state, _event(2, {"score": current}))
    assert decision == Decision(save_best=True, should_stop=True)
    assert state.best == current and state.stop_best == first


def test_improvement_resets_patience_at_min_epochs():
    policy = Policy(checkpoint=None, early_stopping=Monitor(), patience=1, min_epochs=3)
    state = TrainingState()
    for epoch, (loss, wait, stop) in enumerate([(1., 0, False), (1., 1, False),
                                               (.5, 0, False), (.6, 1, True)], start=1):
        state, decision = decide(policy, state, _event(epoch, {"val_total_loss": loss}, epoch=epoch))
        assert decision == Decision(should_stop=stop)
        assert state.bad_epochs == wait and state.best is None


def test_empty_and_nonfinite_observations_cannot_rank():
    with pytest.raises(ValueError, match="no valid observations"):
        Monitor().value({"val_total_loss": 0., "val_total_count": 0})
    with pytest.raises(ValueError, match="no valid observations"):
        Monitor("val_forces_loss/dataloader_idx_1").value(
            {"val_forces_loss/dataloader_idx_1": 0., "val_forces_count/dataloader_idx_1": 0}
        )
    name = "val_forces_rmse_global"
    empty = summarize({"unlabeled": {"forces": (0., 0., 0)}})
    assert empty == {"val_forces_component_count_global": 0}
    for metrics in (empty, {name: float("nan")}, {name: float("inf")}):
        for policy in (Policy(Monitor(name)), Policy(checkpoint=None, early_stopping=Monitor(name))):
            with pytest.raises(ValueError, match=name):
                decide(policy, TrainingState(), _event(1, metrics))


def test_named_domains_pool_components_and_report_monitor_units():
    domains = {
        "water": {"forces": (3., 5., 2), ("forces", 1): (1., 1., 1), ("forces", 8): (2., 4., 1),
                  ("energy", "pa"): (1., 1., 1)},
        "hydrogen": {"forces": (6., 12., 3), ("forces", 1): (6., 12., 3), ("energy", "pa"): (5., 13., 2)},
    }
    metrics = summarize(domains)
    assert metrics == summarize(dict(reversed(domains.items())))
    assert metrics["val_forces_component_count_global"] == 5
    assert metrics["val_forces_rmse_global"] == pytest.approx(sqrt(17 / 5))
    assert metrics["val_forces_mae_H_global"] == pytest.approx(7 / 4)
    assert metrics["val_forces_component_count_H_global"] == 4
    assert metrics["val_forces_component_count_O_global"] == 1
    assert metrics["val_energy_rmse_pa_global"] == pytest.approx(sqrt(14 / 3))

    properties = {"energy": "energy", "forces": "forces"}
    info = metric_info("val_forces_rmse_O/domain/water", metrics, properties, engine="jax", domains=domains)
    assert info == {"aggregation": "valid_components", "unit": "eV/Angstrom", "count": 1}
    policy = Policy(Monitor("val_energy_mae_pa_global"))
    event = _event(1, {**metrics, "unused": float("nan")})
    state, _ = decide(policy, TrainingState(), event)
    record = training_record("lightning", policy, state, event, artifacts={}, properties=properties,
                             domains={"water": 1., "hydrogen": 1.})
    monitor = json.loads(json.dumps(record, allow_nan=False))["monitor"]
    assert monitor["unit"] == "eV/atom" and monitor["count"] == 3
    assert monitor["best"] == monitor["value"] == 2.
    assert record["metrics"]["unused"] is None
