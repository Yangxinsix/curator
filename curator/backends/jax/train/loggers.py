"""Translate host-side summaries to the scalar names used by Curator training."""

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
        for key, value in scores.get("torchmetrics", {}).items():
            scalars[prefix + key] = value
    return scalars


@contextmanager
def lightning_logger(cfg, root, model, seed):
    """Own a single optional Logger. No Trainer, parameters or gradients are passed."""
    spec = cfg["trainer"].get("logger", True)
    if not cfg["jax"].get("lightning_logger") or not spec:
        yield None
        return

    from hydra.utils import instantiate
    from pytorch_lightning.loggers import CSVLogger, Logger

    logger = CSVLogger(str(root / "logs"), name="curator-train") if spec is True else instantiate(spec)
    if not isinstance(logger, Logger):
        raise ValueError("JAX trainer.logger requires a single pytorch_lightning Logger")
    status = "failed"
    try:
        logger.log_hyperparams(dict(training_backend="jax", model=model, seed=seed, dtype=cfg["jax"]["dtype"]))
        yield logger
        status = "success"
    finally:
        logger.finalize(status)
