"""Short-range JAX potentials on LAMMPS' directed Cartesian edge vectors."""

import jax
import jax.numpy as jnp

from ..models import MultiDomain
from ..models.finetune import FineTune
from ..models.qeq import QEq
from ..tasks.observables import physical
from .payload import single_domain


def make_kernel(model, calibration):
    """Build a single-domain kernel for a full, directed neighbor list.

    Call with ``(params, z, edges, dr, n_atoms, n_edges)``. Counts are dynamic
    int32 scalars. Only the leading rows are live. The host validates their
    species, indices, lengths and capacities. For dr = x_j' - x_i the force
    contribution on i is +dE/ddr, including for a periodic image of i.
    """
    base = model.base if isinstance(model, FineTune) else model
    if isinstance(base, QEq):
        raise ValueError("QEq requires absolute positions and a physical cell.")
    if isinstance(base, MultiDomain) or not single_domain(calibration):
        raise ValueError("The LAMMPS kernel requires a single-domain potential.")

    def energy(params, z, edges, dr, n_atoms, n_edges):
        nodes = jnp.arange(z.size, dtype=jnp.int32) < n_atoms
        valid = jnp.arange(edges.shape[0], dtype=jnp.int32) < n_edges
        # Local models use only the node count and precision from positions.
        # The entire geometry comes from dr, with no artificial cell or origins.
        positions = jax.ShapeDtypeStruct((z.size, 3), dr.dtype)
        batch = {
            "positions": positions,
            "atomic_numbers": jnp.where(nodes, z, 0),
            "_edge_index": jnp.where(valid[:, None], edges, 0),
            "_edge_difference": jnp.where(valid[:, None], dr, 0.),
            "_image_index": jnp.zeros_like(z),
            "_domain": jnp.zeros(1, jnp.int32),
            "n_atoms": n_atoms[None],
            "graph_mask": jnp.ones(1, bool),
            "node_mask": nodes,
            "edge_mask": valid,
        }
        raw = model.atomic_energy(params, batch, positions)
        atomic = physical({"atomic_energy": raw}, batch, calibration)["atomic_energy"]
        return atomic.sum(), atomic

    differentiate = jax.grad(energy, argnums=3, has_aux=True)

    @jax.jit
    def apply(params, z, edges, dr, n_atoms, n_edges):
        leaves = jax.tree_util.tree_leaves(params)
        dtype = leaves[0].dtype if leaves else dr.dtype
        if not z.size:  # No valid endpoint for gathers, even on a masked edge.
            return jnp.zeros(0, dtype), jnp.zeros_like(dr, dtype=dtype)
        forces, atomic = differentiate(params, z, edges, dr.astype(dtype), n_atoms, n_edges)
        return atomic, forces

    return apply
