"""Structured runners used by Curator MCP tools.

Do not import runner modules here. Some runners intentionally depend on heavy
optional packages, while backend runtime health checks must stay lightweight.
"""

from importlib import import_module


_RUNNERS = {
    "deploy_model": "deploy",
    "inject_uncertainty_model": "uncertainty",
    "list_simulation_engines": "simulation",
    "run_simulation": "simulation",
    "validate_simulation_result": "simulation",
    "start_train_model": "train",
    "get_train_job": "train",
    "collect_train_result": "train",
    "cancel_train_job": "train",
    "plan_training_strategy": "train",
    "validate_train_workflow_spec": "train",
    "start_train_workflow": "train",
    "get_train_workflow": "train",
    "collect_train_workflow_result": "train",
}
__all__ = list(_RUNNERS)


def __getattr__(name):
    if name not in _RUNNERS:
        raise AttributeError(name)
    return getattr(import_module(f".{_RUNNERS[name]}", __name__), name)
