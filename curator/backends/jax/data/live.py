"""Build a padded graph for one ASE step without copying CUDA edges to the host."""

from functools import lru_cache

import jax
import jax.numpy as jnp
import numpy as np

from curator.core.batching import Bucket
from curator.native import NeighborRequest
from curator.native.neighbors.gpu import checked_graphs, initial_capacities

from ..models import enable_x64
from .batching import _periodic_positions, collate
from .frames import Frame, total_charge
from .sources import check_geometry


@lru_cache(maxsize=1)
def _wrap():
    @jax.jit
    def wrapped(raw, cell, positions, offsets, endpoints, shifts, mask):
        # Preserve r_j - r_i + S C for the same compact FP32 images as the
        # host packer. Validate only real rows, with 64-bit shift arithmetic.
        i, j = jnp.where(mask[:, None], endpoints, 0).T
        adjusted = shifts + (offsets[j] - offsets[i])
        fits = jnp.all(jnp.abs(adjusted) <= np.iinfo(np.int32).max)
        xyz = positions.astype(jnp.float32)
        v = xyz[j] - xyz[i] + adjusted.astype(jnp.float32) @ cell.astype(jnp.float32)
        exact = raw[j] - raw[i] + shifts.astype(jnp.float64) @ cell
        fp32 = np.finfo(np.float32)
        squared = jnp.sum(v * v, axis=1)
        safe = (jnp.isfinite(squared) & (squared >= fp32.tiny)
                & (jnp.sum((v - exact)**2, axis=1) <= fp32.eps * jnp.sum(exact**2, axis=1)))
        valid = jnp.stack((fits, jnp.all(safe | ~mask)))
        return adjusted.astype(jnp.int32), valid

    return wrapped


def _wrap_device_shifts(frame, positions, offsets, endpoints, shifts, mask):
    """Check single-precision packing without copying a device edge array."""
    with jax.default_device(endpoints.device), enable_x64(True), jax.default_matmul_precision("highest"):
        result, valid = _wrap()(frame.positions, frame.cell.array, positions, offsets, endpoints, shifts, mask)
        fits, safe = np.asarray(valid)
    if not fits:
        raise OverflowError("Wrapped JAX integer cell shifts must fit int32")
    if not safe:
        raise ValueError("Cannot resolve edge vectors in FP32. Use float64 for the geometry.")
    return result


def live_batch(atoms, topology, dtype, domain, *, device, capacity):
    """The optional device selects the search location. Capacity is a hint."""
    n = len(atoms)
    if device is None:
        frame = Frame.from_atoms(atoms, **topology, domain_id=domain, include_labels=False)
        e = len(frame.edges)
        if capacity is None or capacity < e:
            capacity = max(1, e + (e + 7) // 8)
        return collate([frame], [Bucket(2, n + 1, capacity)], dtype), capacity

    check_geometry(atoms)
    request = NeighborRequest(topology["cutoff"], directed=True, max_neighbors=topology.get("max_neighbors"))
    cell = atoms.cell.array
    pbc = tuple(bool(a) for a in atoms.pbc)
    hints = (capacity,) if capacity is not None else None
    capacities = initial_capacities(n, (request,), hints, host_cell=cell, pbc=pbc)
    # Perform discrete selection before FP32 reimaging, just as in host packing.
    with enable_x64(True):
        xyz, lattice = jax.device_put((atoms.positions, cell), device)
        (graph,), counts = checked_graphs(xyz, (request,), cell=lattice, pbc=pbc, capacities=capacities)
    e = int(counts[0, 0])
    edges, shifts = graph.edges, graph.shifts
    mask = jnp.arange(len(edges), dtype=jnp.int32) < e
    if np.dtype(dtype) == np.float32:
        positions, images = (_periodic_positions(atoms) if any(pbc)
                             else (atoms.positions, np.zeros((n, 3), np.int64)))
        shifts = _wrap_device_shifts(atoms, positions, images, edges, shifts, mask)
        xyz = jax.device_put(positions.astype(np.float32), device)
        lattice = lattice.astype(jnp.float32)
    return {
        "atomic_numbers": np.pad(atoms.numbers.astype(np.int32), (0, 1)),
        "positions": jnp.pad(xyz, ((0, 1), (0, 0))),
        "cell": jnp.stack((lattice, jnp.zeros_like(lattice))),
        "pbc": np.array([pbc, (False,) * 3]),
        "n_atoms": np.array([n, 0], np.int32),
        "_n_pairs": np.array([e, 0], np.int32),
        "_image_index": (np.arange(n + 1) == n).astype(np.int32),
        "_edge_index": edges,
        "_cell_shift": shifts,
        "node_mask": np.arange(n + 1) < n,
        "edge_mask": mask,
        "graph_mask": np.array([True, False]),
        "_domain": np.full(2, domain, np.int32),
        "total_charge": np.array([total_charge(atoms), 0], dtype),
    }, len(edges)
