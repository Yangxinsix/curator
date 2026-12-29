"""One geometric search for several graph consumers, without importing ML runtimes."""
from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from numbers import Integral, Real
import sys
from typing import Any, NamedTuple

import numpy as np


@dataclass(frozen=True)
class NeighborRequest:
    """Description of one output. All requests see the same uncapped candidates.

    Half edges are oriented i <= j, with positive lexicographic self translations.
    A cap applies per center to directed output only. CSR stores rows contiguously
    without specifying the order within a row. No other output order is promised.
    """
    cutoff: float
    directed: bool = False
    group_images: bool = False
    csr: bool = False
    max_neighbors: int | None = None
    distance: bool = False
    include_coincident: bool = False
    strict_cutoff: bool = False

    def __post_init__(self):
        if (isinstance(self.cutoff, bool) or not isinstance(self.cutoff, Real)
                or not isfinite(self.cutoff) or self.cutoff <= 0):
            raise ValueError("cutoff must be finite and positive")
        for name in ("directed", "group_images", "csr", "distance", "include_coincident", "strict_cutoff"):
            if not isinstance(getattr(self, name), (bool, np.bool_)):
                raise ValueError(f"{name} must be boolean")
        if self.directed and self.group_images:
            raise ValueError("group_images is only defined for half edges")
        k = self.max_neighbors
        if k is not None and (not self.directed or not isinstance(k, Integral)
                              or isinstance(k, bool) or not 0 < k <= np.iinfo(np.int32).max):
            raise ValueError("max_neighbors must be a positive integer on a directed request")


class NeighborGraph(NamedTuple):
    """Framework-native arrays. Shifts are relative to the *input* coordinates.

    counts = [edge count, unique pair count, status]. Edge arrays can be
    padded to capacity. Never consume a graph with nonzero status.
    Row pointers index valid edges only. A missing pair_id denotes no folding.
    """
    edges: Any
    shifts: Any
    pair_id: Any
    unique: Any
    row_ptr: Any
    distances: Any
    counts: Any


def validate_requests(requests):
    requests = tuple(requests)
    if not requests or not all(isinstance(r, NeighborRequest) for r in requests):
        raise ValueError("requests must be a nonempty sequence of NeighborRequest")
    return requests


def validate_capacities(requests, capacities):
    capacities = tuple(capacities)
    if len(capacities) != len(requests) or any(
        isinstance(cap, bool) or not isinstance(cap, Integral) or not 0 < cap <= np.iinfo(np.int32).max
        for cap in capacities
    ):
        raise ValueError("Expected one positive int32 capacity per neighbor request")
    return tuple(map(int, capacities))


def single_image(cell, pbc, cutoff):
    """Sufficient, conservative uniqueness test, including non-orthogonal PBC.

    A second image would be separated from the first by a nonzero lattice
    translation of length <= 2 * search radius. Bound this from below by the
    smallest perpendicular height on the periodic sublattice.
    """
    if pbc is None:
        return True
    axes = np.asarray(pbc, dtype=bool)
    if axes.shape != (3,):
        raise ValueError("pbc must be a length-3 sequence")
    if not axes.any():
        return True
    vectors = np.asarray(cell, dtype=np.float64)[axes]
    if len(vectors) == 3:
        dual = np.linalg.inv(vectors)
    else:
        dual = np.linalg.solve(vectors @ vectors.T, vectors).T
    return bool(4.0 * (float(cutoff)**2 + 1.e-12) * np.max(np.sum(dual * dual, axis=0)) < 1.0 - 1.e-12)


def neighbor_list(positions, requests, *, cell=None, pbc=None, num_threads=0,
                  capacities=None, checked=True, elide_identity=False):
    """Build all requested lists for one configuration in one native traversal.

    CPU arrays are compact by default. Optional capacities reserve padded
    storage (edge sentinel N, zero shift) without truncation or a second CPU
    traversal. For CPU only, elide_identity permits omission of identity image
    groups. CUDA uses fixed capacities, one edge count per request. In checked
    mode overflow triggers a larger retry.
    JAX jit and graph capture require explicit capacities and checked=False.
    In that mode inspect counts[2] before accepting or publishing any output.

    Topology is discrete. Construct differentiable vectors from live positions,
    integer shifts and cell, not from the optional candidate distances.
    """
    requests = validate_requests(requests)
    if isinstance(num_threads, bool) or not isinstance(num_threads, Integral) or num_threads < 0:
        raise ValueError("num_threads must be a non-negative integer")
    torch = sys.modules.get("torch")
    jax = sys.modules.get("jax")
    tensor = torch is not None and isinstance(positions, torch.Tensor)
    traced = jax is not None and isinstance(positions, jax.core.Tracer)
    device = None
    if jax is not None and not traced and isinstance(positions, jax.Array):
        device = positions.device
    if traced or (tensor and positions.is_cuda) or (device is not None and device.platform == "gpu"):
        from .gpu import neighbor_list_cuda
        return neighbor_list_cuda(positions, requests, cell=cell, pbc=pbc,
                                  capacities=capacities, checked=checked)
    if not checked:
        raise ValueError("Unchecked execution requires CUDA")
    if capacities is not None:
        capacities = validate_capacities(requests, capacities)
    from .cpu import cpu_graphs
    if tensor:
        if positions.device.type != "cpu":
            raise ValueError("Expected CPU or CUDA coordinates")
        positions = positions.detach().numpy()
        if isinstance(cell, torch.Tensor):
            cell = cell.detach().numpy()
    graphs = cpu_graphs(positions, requests, cell, pbc, int(num_threads), elide_identity, capacities)
    if tensor:
        return tuple(NeighborGraph(*(None if x is None else torch.from_numpy(x) for x in g)) for g in graphs)
    if device is not None:
        if not jax.config.x64_enabled:
            if any(r.distance for r in requests):
                raise ValueError("Neighbor distance output requires jax_enable_x64")
            for graph in graphs:
                if graph.shifts.min(initial=0) < -(2**31) or graph.shifts.max(initial=0) >= 2**31:
                    raise OverflowError("JAX integer cell shifts must fit int32")
        return jax.device_put(graphs, device)
    return graphs
