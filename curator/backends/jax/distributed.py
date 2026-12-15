"""Optional differentiable node exchange between message-passing layers."""

from math import prod

import jax
import jax.numpy as jnp


def exchange_nodes(batch, features):
    """Refresh remote nodes in one operation, preserving the feature pytree.

    Every array has a common leading node axis. The optional exchange maps
    [nodes, channels] to the same shape and dtype, retaining owned rows. Its
    transpose must accumulate gradients of all remote copies on their owner.
    """
    exchange = batch.get("_exchange_nodes")
    if exchange is None:
        return features

    leaves, tree = jax.tree_util.tree_flatten(features)
    if not leaves:
        return features
    if any(not x.ndim or x.shape[:1] != leaves[0].shape[:1] for x in leaves):
        raise ValueError("Node features must share a leading node dimension.")
    nodes = leaves[0].shape[0]
    widths = [prod(x.shape[1:]) for x in leaves]
    packed = jnp.concatenate([x.reshape(nodes, width) for x, width in zip(leaves, widths)], axis=1)
    updated = exchange(packed)
    if updated.shape != packed.shape or updated.dtype != packed.dtype:
        raise ValueError("Node exchange must preserve the packed feature shape and dtype.")

    restored = []
    start = 0
    for x, width in zip(leaves, widths):
        restored.append(updated[:, start:start + width].reshape(x.shape).astype(x.dtype))
        start += width
    return jax.tree_util.tree_unflatten(tree, restored)
