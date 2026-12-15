"""Differentiable edge geometry for static integer topology."""

import jax
import jax.numpy as jnp


def edge_vectors(batch, positions):
    """Return columns i, j and vectors pointing from i to the chosen image of j.

    Edges stay in input order. Both endpoints belong to the same graph. Its
    current cell converts integer shifts to Cartesian displacements even under
    strain. For edge differentiation a caller can instead supply the
    image-corrected Cartesian vector directly in ``_edge_difference``.
    The caller chooses the message receiver and masks padding.
    """
    i, j = batch["_edge_index"].T
    if "_edge_difference" in batch and "_cell_shift" not in batch:
        if not isinstance(positions, jax.ShapeDtypeStruct):
            raise ValueError("Position gradients require cell shifts. Use the edge kernel for precomputed vectors.")
        return i, j, batch["_edge_difference"]
    cells = batch["cell"][batch["_image_index"][i]]
    displacement = jnp.einsum("ei,eij->ej", batch["_cell_shift"], cells)
    return i, j, positions[j] - positions[i] + displacement


def edge_directions(batch, positions, *, mask_nodes):
    """Return i, j, unit vectors, distances [E, 1] and a validity mask [E].

    PaiNN trusts the edge mask. Equivariant models also check both endpoints.
    Mask before taking norms so padding has finite force and mixed derivatives.
    A model must still apply the validity mask to its own cutoff or messages.
    """
    i, j, vector = edge_vectors(batch, positions)
    valid = batch["edge_mask"]
    if mask_nodes:
        valid = valid & batch["node_mask"][i] & batch["node_mask"][j]
    vector = jnp.where(valid[:, None], vector, jnp.ones_like(vector))
    distance = jnp.linalg.norm(vector, axis=1, keepdims=True)
    return i, j, vector / distance, distance, valid
