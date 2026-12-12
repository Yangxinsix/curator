"""Compatibility imports for the original PaiNN backend. Use .tasks.metrics in new code."""

from .tasks.metrics import evaluator, measure, measure_batches

__all__ = ["evaluator", "measure", "measure_batches"]
