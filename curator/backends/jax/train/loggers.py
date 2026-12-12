"""Translate host-side summaries to the scalar names used by Curator training."""

from collections.abc import Mapping
from contextlib import contextmanager

import numpy as np
from ase.data import chemical_symbols

from ..tasks.objectives import loss_terms


def loss_scalars(stage, totals, weights):
    terms = loss_terms(totals, weights, np)
    scalars = {}
    for name, loss in terms.items():
        scalars[f"{stage}_{name}_loss"] = float(loss)
        scalars[f"{stage}_{name}_count"] = int(np.sum(totals[name + "_count"]))
    return scalars


def validation_scalars(result, totals, weights):
    """Counts follow the objective. Physical errors use valid components only."""
    scalars = loss_scalars("val", totals, weights)
    if "total_loss" in result:
        scalars["val_total_loss"] = result["total_loss"]
    for name in weights:
        scores = result.get(name, {})
        prefix = f"val_{name}_"
        for key, value in scores.items():
            if key != "count" and isinstance(value, (int, float)):
                scalars[prefix + key.replace("_per_atom", "_pa")] = value
        for number, values in scores.get("per_species", {}).items():
            for key in ("mae", "rmse"):
                scalars[f"{prefix}{key}_{chemical_symbols[number]}"] = values[key]
        # A configured scalar owns the matching monitor name. The native
        # value remains available in metrics.json without a second log entry.
        for key, value in scores.get("torchmetrics", {}).items():
            scalars[prefix + key] = value
    return scalars


def logger_spec(cfg):
    """Resolve one logger without importing Lightning or instantiating a target."""
    flag = cfg.get("jax", {}).get("lightning_logger")
    if flag is not None and type(flag) is not bool:
        raise ValueError("jax.lightning_logger must be true, false or null")
    # Explicit legacy opt-in used CSV for Python callers without trainer.logger.
    spec = cfg.get("trainer", {}).get("logger", flag)
    if flag is False or spec is None or spec is False:
        return None
    if spec is True:
        return True
    target = spec.get("_target_") if isinstance(spec, Mapping) else None
    if not isinstance(target, str) or not target or spec.get("_partial_"):
        raise ValueError("JAX trainer.logger requires a single Lightning logger configuration, true, false or null")
    return spec


@contextmanager
def lightning_logger(cfg, root, model, seed):
    """Own a single optional Logger. No Trainer, parameters or gradients are passed."""
    spec = logger_spec(cfg)
    if spec is None:
        yield None
        return

    from hydra.errors import InstantiationException
    from hydra.utils import instantiate
    from pytorch_lightning.loggers import CSVLogger, Logger

    try:
        logger = CSVLogger(str(root / "logs"), name="curator-train") if spec is True else instantiate(spec)
    except InstantiationException as exc:
        raise ValueError(f"Invalid JAX trainer.logger: {exc}") from exc
    if not isinstance(logger, Logger):
        raise ValueError("JAX trainer.logger requires a single pytorch_lightning Logger")
    status = "failed"
    try:
        logger.log_hyperparams(dict(training_backend="jax", model=model, seed=seed,
                                    dtype=cfg.get("jax", {}).get("dtype", "float32")))
        yield logger
        status = "success"
    finally:
        logger.finalize(status)
