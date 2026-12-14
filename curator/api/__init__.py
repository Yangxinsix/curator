"""Public Curator operations. Optional backends load on first use."""
from importlib import import_module
import os

# A NumPy parent can export this setting to CLI/MCP subprocesses. Load its
# runtime before Torch brings in libgomp, without overriding user settings.
if os.environ.get("MKL_THREADING_LAYER", "").upper() == "INTEL":
    import numpy as _numpy  # noqa: F401

_EXPORTS = {
    "buckets": ("plan_buckets",),
    "tuning": ("tune_buckets",),
    "config": ("prepare_config", "resolve_config"),
    "data": ("inspect_dataset",),
    "models": ("list_models", "inspect_model", "load_model"),
    "prediction": ("predict",),
    "evaluation": ("evaluate", "evaluate_config"),
    "operations": ("train", "simulate", "select", "extract_features", "label"),
    "export": ("convert_checkpoint", "deploy"),
    "diagnostics": ("doctor",),
}
_MODULES = {name: f".{module}" for module, names in _EXPORTS.items() for name in names}
_MODULES.update(index_trajectory="..data.utils", resolve_split="..core.splits")
__all__ = sorted(_MODULES)


def __getattr__(name):
    if name not in _MODULES:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(_MODULES[name], __name__), name)
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()) | set(__all__))
