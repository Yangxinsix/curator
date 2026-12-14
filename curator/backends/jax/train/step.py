"""The single-batch JIT training interface."""

import jax
import numpy as np

from ..tasks.objectives import active, errors, objective, reduce_loss
from ..tasks.calibration import Calibration
from .optim import advance, optimizer

__all__ = ["Calibration", "errors", "make_step", "objective", "optimizer", "reduce_loss"]


def make_step(model, calibration, weights, tx, *, clip=10.0, decay=0.995, use_num_updates=True,
              targets=None, return_active=False):
    """Fuse one batch, all derivatives, optimizer and EMA into a single executable."""
    if clip is not None and (not np.isfinite(clip) or clip < 0):
        raise ValueError("gradient_clip_val must be finite and nonnegative")
    if decay is not None and not 0 <= decay <= 1:
        raise ValueError("EMA decay must lie in [0, 1]")

    def loss(params, batch):
        return objective(model, params, batch, calibration, weights, targets)

    @jax.jit
    def update(params, ema, state, batch, lr, step):
        (value, totals), grads = jax.value_and_grad(loss, has_aux=True)(params, batch)
        used = active(batch, weights, targets)
        updated = advance(tx, params, ema, state, grads, lr, step, used,
                          clip=clip, decay=decay, use_num_updates=use_num_updates)
        result = (*updated, value, totals)
        return (*result, used) if return_active else result

    return update
