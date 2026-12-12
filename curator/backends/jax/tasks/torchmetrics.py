"""Optional CPU TorchMetrics over valid physical scalar observations."""

from collections.abc import Mapping

from . import objectives


_NATIVE = {"PerAtomMAE", "PerAtomRMSE", "PerSpeciesMAE", "PerSpeciesRMSE"}


def _regression(path, spec):
    target = spec.get("_target_") if isinstance(spec, Mapping) else None
    module, _, name = str(target).rpartition(".")
    if module in ("curator.train", "curator.train.metrics") and name in _NATIVE:
        return False
    if module != "torchmetrics.regression" or not name:
        raise ValueError(f"{path} requires a scalar torchmetrics.regression metric, got {target!r}")
    if spec.get("num_outputs", 1) != 1:
        raise ValueError(f"{path} requires num_outputs=1 for flattened observations")
    return True


def _metric(path, spec):
    try:
        import torch
        from torchmetrics import Metric, regression
    except ImportError as exc:
        raise ImportError(f"{path} requires torch and torchmetrics for CPU validation") from exc

    target = spec["_target_"]
    cls = getattr(regression, target.rsplit(".", 1)[1], None)
    if not isinstance(cls, type) or not issubclass(cls, Metric):
        raise ValueError(f"Unknown {path} metric {target!r}")
    kwargs = {k: v for k, v in spec.items() if k != "_target_"}
    try:
        with torch.device("cpu"):
            return cls(**kwargs).set_dtype(torch.float64)
    except (TypeError, ValueError, RuntimeError) as exc:
        raise ValueError(f"Invalid {path} ({target}): {exc}") from exc


def _specs(cfg):
    """Select validation metrics using only configuration and native target metadata."""
    flag = cfg.get("jax", {}).get("torchmetrics")
    if flag is not None and type(flag) is not bool:
        raise ValueError("jax.torchmetrics must be true, false or null")
    if flag is False:
        return {}
    outputs = cfg.get("task", {}).get("outputs") or ()
    entries = outputs.items() if isinstance(outputs, Mapping) else enumerate(outputs)
    groups = {}
    for key, output in entries:
        if not isinstance(output, Mapping) or output.get("only_train"):
            continue
        target = output.get("name", key)
        metrics = output.get("metrics")
        if metrics is None:
            continue
        path = f"task.outputs.{target}.metrics"
        if not isinstance(metrics, Mapping):
            raise ValueError(f"{path} must be a mapping of metric names to configurations")
        for name, spec in metrics.items():
            if spec is not None and _regression(f"{path}.{name}", spec):
                groups.setdefault(target, {})[name] = spec
    if groups:
        # Distillation outputs default to only_train even if the field is absent.
        targets, _ = objectives.from_config(cfg)
        for target in targets:
            if target.only_train:
                groups.pop(target.name, None)
    return groups


def enabled(cfg):
    """Whether validation needs CPU TorchMetrics. Safe for checkpoint preflight."""
    return bool(_specs(cfg))


def from_config(cfg):
    """Build templates lazily. Each validation domain clones its own state."""
    return {
        target: {name: _metric(f"task.outputs.{target}.metrics.{name}", spec)
                 for name, spec in metrics.items()}
        for target, metrics in _specs(cfg).items()
    }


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
