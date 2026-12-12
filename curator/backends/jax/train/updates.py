"""Single-host data parallelism and accumulation across arbitrary graph buckets."""

from collections import defaultdict
from collections.abc import Mapping
import operator

import jax
import jax.numpy as jnp
import numpy as np

from ..tasks.objectives import active, counts, objective, reduce_loss
from .optim import advance
from .step import make_step


def _local_devices(devices):
    default = jax.config.jax_default_device
    if isinstance(devices, int):
        available = jax.local_devices(backend=getattr(default, "platform", None))
        if not 1 <= devices <= len(available):
            raise ValueError(f"Requested {devices} devices but found {len(available)} locally")
        return tuple(available[:devices])
    devices = tuple(devices)
    if (not devices or len(set(devices)) != len(devices)
            or len({device.platform for device in devices}) != 1
            or any(device.process_index != jax.process_index() for device in devices)):
        raise ValueError("Expected distinct local JAX devices from one platform")
    return devices


def _replica_batches(batches, width):
    """Group matching signatures. A tail can use fewer than all the devices."""
    buckets = defaultdict(list)
    for batch in batches:
        leaves, structure = jax.tree.flatten(batch)
        signature = tuple((x.shape, x.dtype) for x in leaves)
        buckets[structure, signature].append(batch)
    for group in buckets.values():
        for start in range(0, len(group), width):
            chunk = group[start:start + width]
            enabled = np.arange(width) < len(chunk)
            # Padding with an existing valid graph keeps all model inputs legal.
            # Discard these extra lanes before the collective sum.
            chunk.extend([chunk[0]] * (width - len(chunk)))
            yield jax.tree.map(lambda *values: np.stack(values), *chunk), enabled


@jax.jit
def _add(left, right):
    return jax.tree.map(operator.add, left, right)


def make_update(model, calibration, weights, tx, *, targets=None, devices=1,
                clip=10., decay=.995, use_num_updates=True):
    """Build a host callable taking one list of microbatches per optimizer step.

    Counts require only labels. Computing them for the whole window first makes
    the differentiated objective additive across unequal batches, masks, devices
    and species. No intermediate activations survive between microbatches.
    Parameters, EMA and optimizer slots enter and leave on the primary device.
    """
    devices = _local_devices(devices)
    if targets is not None and not isinstance(weights, Mapping):
        if len(weights) != len(targets):
            raise ValueError("Expected one loss weight per target")
        weights = {target.name: weight for target, weight in zip(targets, weights)}
    options = dict(clip=clip, decay=decay, use_num_updates=use_num_updates)
    single = make_step(model, calibration, weights, tx, targets=targets, return_active=True, **options)

    @jax.jit
    def inspect_labels(batch):
        return counts(batch, weights, targets), active(batch, weights, targets)

    def loss(params, batch, denominators):
        _, totals = objective(model, params, batch, calibration, weights, targets)
        return reduce_loss({**totals, **denominators}, weights), totals

    def differentiate(params, batch, denominators):
        (_, totals), grads = jax.value_and_grad(loss, has_aux=True)(params, batch, denominators)
        return grads, totals

    def replica(params, batch, denominators, enabled):
        parts = differentiate(params, batch, denominators)
        masked = jax.tree.map(lambda x: jnp.where(enabled, x, 0), parts)
        return jax.lax.psum(masked, "replica")

    if len(devices) == 1:
        local = jax.jit(differentiate)
    else:
        parallel = jax.pmap(replica, axis_name="replica", devices=devices,
                            in_axes=(None, 0, None, 0), out_axes=None)

    @jax.jit
    def finish(params, ema, state, grads, totals, lr, step, used):
        result = advance(tx, params, ema, state, grads, lr, step, used, **options)
        return *result, reduce_loss(totals, weights), totals, used

    def update(params, ema, state, batches, lr, step):
        if not batches:
            raise ValueError("A JAX update requires at least one microbatch")
        if len(devices) == 1 and len(batches) == 1:
            return single(params, ema, state, batches[0], lr, step)

        denominators, used = inspect_labels(batches[0])
        for batch in batches[1:]:
            extra, enabled = inspect_labels(batch)
            denominators = _add(denominators, extra)
            used = jnp.logical_or(used, enabled)

        parts = None
        if len(devices) == 1:
            for batch in batches:
                gradients = local(params, batch, denominators)
                parts = gradients if parts is None else _add(parts, gradients)
        else:
            for batch, enabled in _replica_batches(batches, len(devices)):
                reduced = parallel(params, batch, denominators, enabled)
                gradients = jax.device_put(reduced, devices[0])
                parts = gradients if parts is None else _add(parts, gradients)
        return finish(params, ema, state, *parts, lr, step, used)

    return update
