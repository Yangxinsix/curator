"""Short-range JAX potentials on LAMMPS' directed Cartesian edge vectors."""

import jax
import jax.numpy as jnp
import jaxlib

from ..models import MultiDomain
from ..models.finetune import FineTune
from ..models.qeq import QEq
from ..tasks.observables import physical
from .payload import single_domain


def make_kernel(model, calibration, *, cuda=False, exchange=None):
    """Build a single-domain kernel for a full, directed neighbor list.

    Call with ``(params, z, edges, dr, n_atoms, n_edges)``. Counts are dynamic
    int32 scalars. Only the leading rows are live. The host validates their
    species, indices, lengths and capacities. For dr = x_j' - x_i the force
    contribution on i is +dE/ddr, including for a periodic image of i.

    With an exchange, n_atoms counts owned atoms. Their rows precede ghosts
    and zero padding in z. Edges are centered on owned atoms and may read
    any live neighbor. Keep both capacities positive even on empty partitions
    so the compiled graph executes the same exchanges on every partition.
    """
    base = model.base if isinstance(model, FineTune) else model
    if isinstance(base, QEq):
        raise ValueError("QEq requires absolute positions and a physical cell.")
    if isinstance(base, MultiDomain) or not single_domain(calibration):
        raise ValueError("The LAMMPS kernel requires a single-domain potential.")

    reverse = exchange is not None and getattr(base, "receiver_column", 0) == 1

    def energy(params, z, edges, dr, n_atoms, n_edges):
        owned = jnp.arange(z.size, dtype=jnp.int32) < n_atoms
        nodes = owned if exchange is None else z > 0
        if reverse:
            # The owned center must receive the message. Differentiate the
            # reversed displacement to keep the caller's original force sign.
            edges, dr = edges[:, ::-1], -dr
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
        if exchange is not None:
            batch["_exchange_nodes"] = exchange
        raw = model.atomic_energy(params, batch, positions)
        # Ghosts contribute features, but only their owner counts the energy
        # and calibration offsets. The exchange transpose sends gradients back.
        if exchange is not None:
            batch = dict(batch, node_mask=owned)
        atomic = physical({"atomic_energy": raw}, batch, calibration)["atomic_energy"]
        return atomic.sum(), atomic

    differentiate = jax.grad(energy, argnums=3, has_aux=True)

    def apply(params, z, edges, dr, n_atoms, n_edges):
        leaves = jax.tree_util.tree_leaves(params)
        dtype = leaves[0].dtype if leaves else dr.dtype
        if exchange is not None and (not z.size or not edges.shape[0]):
            raise ValueError("Node exchange requires positive atom and edge capacities. Pad empty partitions.")
        if not z.size:  # No valid endpoint for gathers, even on a masked edge.
            return jnp.zeros(0, dtype), jnp.zeros_like(dr, dtype=dtype)
        forces, atomic = differentiate(params, z, edges, dr.astype(dtype), n_atoms, n_edges)
        return atomic, forces

    # GEMM Fusion V2 in these CUDA builds can silently discard a transpose
    # in a force derivative. Keep the workaround local to this executable.
    # https://github.com/openxla/xla/pull/51630
    if cuda and jaxlib.__version__.split("+")[0] in ("0.12.0", "0.12.0.1"):
        return jax.jit(apply, compiler_options={"xla_gpu_experimental_gemm_fusion_v2": False})
    return jax.jit(apply)
