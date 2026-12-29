"""Per-graph reductions shared by the JAX potentials."""

import jax
import jax.numpy as jnp


def segment_sum(values, image, num_segments):
    """Sum pre-masked rows, retaining a leading segment axis.

    Single-frame inference has one graph with an optional sentinel graph.
    Reduce both slots independently so that genuine two-frame batches
    also work. This avoids contended updates to a single energy scalar,
    including after XLA slices away the sentinel output. Larger buckets
    keep the segmented path without allocating a node-by-graph mask.
    """
    if num_segments not in (1, 2):
        return jax.ops.segment_sum(values, image, num_segments=num_segments)
    index = jnp.asarray(image).reshape((len(image),) + (1,) * (values.ndim - 1))
    return jnp.stack([jnp.sum(jnp.where(index == i, values, 0), axis=0, dtype=values.dtype)
                      for i in range(num_segments)])


def sum_per_graph(atomic, batch):
    """Sum node values with padding already zeroed by the atomic readout."""
    return segment_sum(atomic, batch["_image_index"], len(batch["n_atoms"]))


def energy_and_forces(energy_fn, params, batch):
    """Return per-graph energies and the negative gradient of their sum."""
    def total(positions):
        energies = energy_fn(params, batch, positions)
        return jnp.sum(energies), energies

    gradient, energies = jax.grad(total, has_aux=True)(batch["positions"])
    return energies, -gradient
