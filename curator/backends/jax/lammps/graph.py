"""Reusable, fixed-shape buffers for a single LAMMPS partition."""

from ase.data import atomic_numbers
import numpy as np


def _grow(capacity, count):
    # Keep the high-water mark. Reserve 12.5% on overflow so a changing
    # neighbor list rarely needs a new XLA executable. Never drop an edge.
    if count <= capacity:
        return capacity
    return count + max(1, (count + 7) // 8)


def _check_indices(values, size, name):
    if values.size and (values.min() < 0 or values.max() >= size):
        raise ValueError(f"ML-IAP {name} out of range")


def _host_owners(data):
    """Fold periodic images by atom ID even if the LAMMPS atom map is off."""
    tags = data.tags
    n = data.nlocal
    if tags is None or tags.shape != (data.ntotal,):
        raise ValueError("Periodic JAX ML-IAP requires atom IDs for local and ghost atoms")
    order = tags[:n].argsort()
    owned = tags[order]
    if owned[0] <= 0 or np.any(owned[1:] == owned[:-1]):
        raise ValueError("ML-IAP requires unique positive owned atom IDs")
    slots = owned.searchsorted(tags[n:])
    if np.any(slots >= n) or not np.array_equal(owned[slots], tags[n:]):
        raise ValueError("ML-IAP periodic ghost has no local owner")
    return np.concatenate((np.arange(n, dtype=np.int32), order[slots].astype(np.int32)))


class GraphBuffers:
    """Pack NumPy or CuPy ML-IAP views into capacity-sized contiguous arrays."""

    def __init__(self, xp, species, dtype):
        self.xp = xp
        self.numbers = xp.asarray([atomic_numbers[s] for s in species], dtype=np.int32)
        self.dtype = dtype
        self.z = self.edges = self.dr = None

    def pack(self, data, capacity, *, distributed=False):
        xp = self.xp
        n, m, total = data.nlocal, data.npairs, data.ntotal
        live = total if distributed else n
        nodes, pairs = capacity
        if nodes < live or pairs < m:
            raise ValueError("ML-IAP graph exceeds the supplied capacity")
        if self.z is None or len(self.z) != nodes:
            self.z = xp.zeros(nodes, dtype=np.int32)
        if self.edges is None or len(self.edges) != pairs:
            self.edges = xp.zeros((pairs, 2), dtype=np.int32)
            self.dr = xp.zeros((pairs, 3), dtype=self.dtype)
        if live:
            elements = data.elems
            if elements is None or len(elements) < live:
                raise ValueError("Missing ML-IAP species for live atoms")
            if xp is np:
                _check_indices(elements[:live], len(self.numbers), "species")
            self.z[:live] = self.numbers[elements[:live]]
        if distributed:
            # Zero distinguishes padding from real ghosts after a rank shrinks.
            self.z[live:] = 0
        if m:
            i, j, rij = data.pair_i, data.pair_j, data.rij
            if (i is None or j is None or rij is None or i.shape != (m,)
                    or j.shape != (m,) or rij.shape != (m, 3)):
                raise ValueError("ML-IAP pair arrays disagree with npairs")
            if xp is np:
                _check_indices(i, n, "central atom")
                _check_indices(j, total, "neighbor")
                if not np.isfinite(rij).all() or np.any(~rij.any(axis=1)):
                    raise ValueError("ML-IAP requires finite, nonzero pair displacements")
            # The native mapping is invalidated by sorting or neighbor rebuilds.
            # Reacquire it each time, even if the atom counts did not change.
            if not distributed and total > n:
                owners = getattr(data, "single_rank_owner_map", None)
                if owners is None and xp is np:
                    owners = _host_owners(data)
                if owners is None or owners.shape != (total,):
                    raise ValueError("Periodic JAX ML-IAP requires the Curator single-rank owner map")
                if xp is np:
                    _check_indices(owners, n, "periodic owner")
                j = owners[j]
            self.edges[:m, 0] = i
            self.edges[:m, 1] = j
            self.dr[:m] = rij
        # The kernel masks the tail, including stale rows left by smaller lists.
        return self.z, self.edges, self.dr
