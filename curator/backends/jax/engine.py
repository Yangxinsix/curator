"""Compatibility imports for the original PaiNN backend. Use .train.engine in new code."""

from .train.engine import evaluate, train

__all__ = ["evaluate", "train"]
