"""Budget control independent of selection strategies and subset evaluators."""

import math
import operator
from itertools import islice


def _tolerance(value):
    if value is None:
        return None
    value = float(value)
    if not math.isfinite(value) or not 0 <= value <= 1:
        raise ValueError("residual_tol must be finite and between zero and one.")
    return value


def select_until(steps, evaluator, *, residual_tol, max_points):
    """Consume a nested stream until a residual target or a hard cap is reached.

    Each step is ``(pool_index, raw_kernel_column)``. Conditioning on an existing
    training set, if desired, must be done on the evaluator before this call.
    ``residual_tol=None`` records a fixed-budget trajectory without early stopping.
    The evaluator's floating-point rank tolerance is separate from this target.
    """
    residual_tol = _tolerance(residual_tol)
    max_points = operator.index(max_points)
    if max_points < 0:
        raise ValueError("max_points must be nonnegative.")
    indices, gains = [], []
    history = [evaluator.error]
    threshold_met = residual_tol is not None and history[-1] <= residual_tol
    reason = "threshold_met" if threshold_met else "sequence_exhausted"
    if not threshold_met:
        seen = set(evaluator.selected_indices)
        for index, column in islice(steps, max_points):
            index = operator.index(index)
            if not 0 <= index < evaluator.n_pool:
                raise ValueError("Selection steps must contain candidate-pool indices, not training indices.")
            if index in seen:
                raise ValueError("Selection steps must not repeat or reselect conditioned indices.")
            seen.add(index)
            state = evaluator.update(index, column)
            indices.append(index)
            gains.append(state["gain"])
            history.append(state["error"])
            if residual_tol is not None and state["error"] <= residual_tol:
                threshold_met, reason = True, "threshold_met"
                break
        if not threshold_met and len(indices) == max_points:
            reason = "max_points"
    return {
        "indices": indices,
        "selected_count": len(indices),
        "error": history[-1],
        "represented_fraction": 1.0 - history[-1],
        "residual_history": history,
        "gains": gains,
        "rank": evaluator.rank,
        "max_relative_residual": evaluator.max_relative_residual,
        "residual_tol": residual_tol,
        "max_points": max_points,
        "threshold_met": threshold_met,
        "stop_reason": reason,
        "evaluation": "nested_prefix",
    }


def evaluate_budget_grid(select_batch, budgets, evaluate, *, residual_tol=None):
    """Evaluate complete, potentially non-nested subsets at declared budgets.

    Suitable for DIRECT and other set-valued selectors. Selection is invoked
    exactly once per budget and evaluation once per returned set. No early
    stopping, binary search, or monotonic interpolation is performed. The first
    passing budget is only the first among the budgets actually tested.
    Prepared selectors may cache all budget-independent preprocessing.
    """
    residual_tol = _tolerance(residual_tol)
    budgets = sorted({operator.index(budget) for budget in budgets})
    if not budgets or budgets[0] < 0:
        raise ValueError("budgets must be a nonempty sequence of nonnegative integers.")
    rows = []
    for budget in budgets:
        indices = [operator.index(index) for index in select_batch(budget)]
        if len(set(indices)) != len(indices):
            raise ValueError("A batch selector must return unique structure indices.")
        report = dict(evaluate(indices))
        report.update(
            requested_budget=budget,
            indices=indices,
            selected_count=len(indices),
            threshold_met=residual_tol is not None and report["error"] <= residual_tol,
        )
        rows.append(report)
    passing = [row for row in rows if row["threshold_met"]]
    return {
        "evaluation": "independent_budget_sets",
        "residual_tol": residual_tol,
        "budgets": budgets,
        "results": rows,
        "first_passing_budget": passing[0]["requested_budget"] if passing else None,
        "first_passing_count": passing[0]["selected_count"] if passing else None,
        "threshold_met": bool(passing),
        "stop_reason": "budget_grid_completed",
    }
