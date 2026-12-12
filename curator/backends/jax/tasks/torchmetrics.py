"""Optional CPU TorchMetrics over valid physical scalar observations."""

from collections.abc import Mapping


_NATIVE = {"PerAtomMAE", "PerAtomRMSE", "PerSpeciesMAE", "PerSpeciesRMSE"}


def _metric(path, spec):
    target = spec.get("_target_") if isinstance(spec, Mapping) else None
    module, _, name = str(target).rpartition(".")
    if module in ("curator.train", "curator.train.metrics") and name in _NATIVE:
        return None
    if module != "torchmetrics.regression":
        raise ValueError(f"{path} requires a scalar torchmetrics.regression metric, got {target!r}")
    try:
        import torch
        from torchmetrics import Metric, regression
    except ImportError as exc:
        raise ImportError("jax.torchmetrics=true requires torch and torchmetrics") from exc

    cls = getattr(regression, name, None)
    if not isinstance(cls, type) or not issubclass(cls, Metric):
        raise ValueError(f"Unknown {path} metric {target!r}")
    kwargs = {k: v for k, v in spec.items() if k != "_target_"}
    if kwargs.get("num_outputs", 1) != 1:
        raise ValueError(f"{path} requires num_outputs=1 for flattened observations")
    try:
        with torch.device("cpu"):
            return cls(**kwargs).set_dtype(torch.float64)
    except (TypeError, ValueError, RuntimeError) as exc:
        raise ValueError(f"Invalid {path} ({target}): {exc}") from exc


def from_config(cfg):
    """Create unmodified templates. Each validation domain clones its own state."""
    enabled = cfg.get("jax", {}).get("torchmetrics", False)
    if not isinstance(enabled, bool):
        raise ValueError("jax.torchmetrics must be a boolean")
    if not enabled:
        return {}
    outputs = cfg.get("task", {}).get("outputs") or ()
    entries = outputs.items() if isinstance(outputs, Mapping) else enumerate(outputs)
    groups = {}
    for key, output in entries:
        if not isinstance(output, Mapping) or output.get("only_train"):
            continue
        target = output.get("name", key)
        metrics = output.get("metrics") or {}
        path = f"task.outputs.{target}.metrics"
        if not isinstance(metrics, Mapping):
            raise ValueError(f"{path} must be a mapping of metric names to configurations")
        for name, spec in metrics.items():
            if spec is None:
                continue
            metric = _metric(f"{path}.{name}", spec)
            if metric is not None:
                groups.setdefault(target, {})[name] = metric
    return groups


def update(group, target, pred, true):
    import torch

    x = torch.as_tensor(pred, device="cpu", dtype=torch.float64)
    y = torch.as_tensor(true, device="cpu", dtype=torch.float64)
    for name, metric in group.items():
        try:
            metric.update(x, y)
        except (TypeError, ValueError, RuntimeError, IndexError) as exc:
            raise ValueError(f"task.outputs.{target}.metrics.{name} failed on 1D CPU inputs: {exc}") from exc


def compute(group, target):
    import torch

    result = {}
    for name, metric in group.items():
        try:
            value = metric.compute()
            if not isinstance(value, torch.Tensor) or value.numel() != 1:
                raise ValueError("expected one scalar result")
            result[name] = value.item()
        except (TypeError, ValueError, RuntimeError, IndexError) as exc:
            raise ValueError(f"task.outputs.{target}.metrics.{name} failed: {exc}") from exc
    return result
