"""The single-batch JIT training interface."""

import jax
import jax.numpy as jnp
import numpy as np

from ..tasks.objectives import active, errors, objective, reduce_loss
from ..tasks.calibration import Calibration
from .optim import advance, gradient_norm, optimizer, trainable_gradients
from .precision import Projection

__all__ = ["Calibration", "errors", "make_step", "objective", "optimizer", "reduce_loss"]


def loss_gradients(model, calibration, weights, targets, compute_dtype):
    project = Projection(compute_dtype) if compute_dtype else None

    def loss(params, batch, denominators, scale):
        if project is not None:
            batch = dict(batch, _projection=project)
        value, totals = objective(model, params, batch, calibration, weights, targets)
        if denominators is not None:
            value = reduce_loss({**totals, **denominators}, weights)
        return value if scale is None else value * scale.value, (value, totals)

    value_and_grad = jax.value_and_grad(loss, has_aux=True)

    def differentiate(params, batch, denominators, scale):
        if (compute_dtype == "float16") != (scale is not None):
            raise ValueError("FP16 training requires a matching loss scale")
        if project is not None and any(p.dtype != jnp.float32 for p in jax.tree.leaves(params)):
            raise ValueError("JAX mixed precision requires FP32 master parameters")
        (_, values), grads = value_and_grad(params, batch, denominators, scale)
        if scale is not None:
            # Unscale each shard before summation, clipping or weight decay.
            inv = jnp.reciprocal(scale.value)
            grads = jax.tree.map(lambda g: g * inv, grads)
        return values, grads

    return differentiate


def finish_update(tx, params, ema, state, grads, lr, step, used, value, totals, scale,
                  *, compute_dtype, **options):
    """Reject non-finite mixed updates before mutating optimizer or EMA state."""
    norm = None
    if compute_dtype:
        norm = gradient_norm(trainable_gradients(tx, grads))
        finite = jnp.isfinite(value) & jnp.isfinite(norm)
        overflow = used & jnp.isfinite(value) & ~jnp.isfinite(norm)
        totals = dict(totals, nonfinite=used & ~finite)
        used = used & finite
        if scale is not None:
            totals.update(loss_scale=scale.update(used, overflow), overflow=overflow)
    result = advance(tx, params, ema, state, grads, lr, step, used, norm=norm, **options)
    return *result, value, totals, used


def make_step(model, calibration, weights, tx, *, clip=10.0, decay=0.995, use_num_updates=True,
              targets=None, return_active=False, compute_dtype=None):
    """Fuse one batch, all derivatives, optimizer and EMA into a single executable."""
    if clip is not None and (not np.isfinite(clip) or clip < 0):
        raise ValueError("gradient_clip_val must be finite and nonnegative")
    if decay is not None and not 0 <= decay <= 1:
        raise ValueError("EMA decay must lie in [0, 1]")

    differentiate = loss_gradients(model, calibration, weights, targets, compute_dtype)

    @jax.jit
    def update(params, ema, state, batch, lr, step, scale=None):
        (value, totals), grads = differentiate(params, batch, None, scale)
        result = finish_update(tx, params, ema, state, grads, lr, step, active(batch, weights, targets),
                               value, totals, scale, compute_dtype=compute_dtype, clip=clip, decay=decay,
                               use_num_updates=use_num_updates)
        return result if return_active else result[:-1]

    return update
