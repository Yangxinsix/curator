"""Per-graph reductions shared by the JAX potentials."""

import jax
import jax.numpy as jnp


def sum_per_graph(atomic, batch):
    """Sum node values with padding already zeroed by the atomic readout."""
    return jax.ops.segment_sum(atomic, batch["_image_index"], num_segments=len(batch["n_atoms"]))


def energy_and_forces(energy_fn, params, batch):
    """Return per-graph energies and the negative gradient of their sum."""
    def total(positions):
        energies = energy_fn(params, batch, positions)
        return jnp.sum(energies), energies

    gradient, energies = jax.grad(total, has_aux=True)(batch["positions"])
    return energies, -gradient
