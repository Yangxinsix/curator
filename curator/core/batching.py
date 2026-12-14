"""Framework-independent capacities and packing for directed atomic graphs."""

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from operator import index


def _count(name, value, minimum=0):
    try:
        count = index(value)
    except TypeError:
        count = -1
    if isinstance(value, bool) or count < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}, got {value!r}")
    return count


@dataclass(frozen=True)
class Bucket:
    """Static sizes including one spare graph and one spare atom for dummy edges."""

    graphs: int
    atoms: int
    edges: int

    def __post_init__(self):
        _count("graphs", self.graphs, 2)
        _count("atoms", self.atoms, 2)
        _count("edges", self.edges)

    def fits(self, graphs, atoms, edges):
        return graphs < self.graphs and atoms < self.atoms and edges <= self.edges


def inferred_bucket(size, largest_atoms, largest_edges, *, max_atoms_per_batch=None, max_edges_per_batch=None):
    """Single static capacity from frame maxima, as used by default JAX training."""
    atoms, edges = size * largest_atoms, size * largest_edges
    if max_atoms_per_batch is not None:
        atoms = min(atoms, max_atoms_per_batch)
    if max_edges_per_batch is not None:
        edges = min(edges, max_edges_per_batch)
    return Bucket(size + 1, atoms + 1, edges)


def _capacities(buckets):
    return tuple(b if isinstance(b, Bucket) else Bucket(**b) for b in buckets)


def smallest_bucket(
    buckets: Iterable[Mapping[str, int] | Bucket], graphs: int, atoms: int, edges: int
) -> Bucket:
    """Prefer fewer directed edges, then fewer atoms and finally fewer graphs."""
    sizes = (_count("graphs", graphs), _count("atoms", atoms), _count("edges", edges))
    available = [b for b in _capacities(buckets) if b.fits(*sizes)]
    if not available:
        raise ValueError(
            f"No bucket fits {graphs} graphs, {atoms} atoms, {edges} directed edges "
            "plus one dummy graph and atom"
        )
    return min(available, key=lambda b: (b.edges, b.atoms, b.graphs))


def pack_batches(
    indices: Iterable[int],
    n_atoms: Sequence[int],
    n_edges: Sequence[int] | None,
    batch_size: int,
    *,
    max_atoms_per_batch: int | None = None,
    max_edges_per_batch: int | None = None,
    buckets: Iterable[Mapping[str, int] | Bucket] | None = None,
    drop_last: bool = False,
) -> list[list[int]]:
    """Pack one ordered, compatible sequence. Never crop a frame or its edges.

    Inputs are per-frame counts indexed by sample ID. A budget-closed batch is
    complete even when it contains fewer than batch_size structures. drop_last
    only discards the final open batch, as in the original Curator sampler.
    """
    batch_size = _count("batch_size", batch_size, 1)
    if max_atoms_per_batch is not None:
        max_atoms_per_batch = _count("max_atoms_per_batch", max_atoms_per_batch, 1)
    if max_edges_per_batch is not None:
        max_edges_per_batch = _count("max_edges_per_batch", max_edges_per_batch)
    if n_edges is None and (max_edges_per_batch is not None or buckets is not None):
        raise ValueError("n_edges is required for an edge budget or fixed buckets")
    if n_edges is not None and len(n_edges) != len(n_atoms):
        raise ValueError("n_edges and n_atoms must have the same number of frames")
    capacities = None if buckets is None else _capacities(buckets)

    def fits(graphs, atoms, edges):
        return (
            (max_atoms_per_batch is None or atoms <= max_atoms_per_batch)
            and (max_edges_per_batch is None or edges <= max_edges_per_batch)
            and (capacities is None or any(b.fits(graphs, atoms, edges) for b in capacities))
        )

    batches = []
    batch = []
    atoms = edges = 0
    for idx in indices:
        idx = _count("index", idx)
        n = _count("n_atoms", n_atoms[idx], 1)
        e = 0 if n_edges is None else _count("n_edges", n_edges[idx])
        if not fits(1, n, e):
            raise ValueError(
                f"Frame {idx} ({n} atoms, {e} directed edges) exceeds "
                "max_atoms_per_batch, max_edges_per_batch or bucket capacity"
            )
        if batch and not fits(len(batch) + 1, atoms + n, edges + e):
            batches.append(batch)
            batch = []
            atoms = edges = 0
        batch.append(idx)
        atoms += n
        edges += e
        if len(batch) == batch_size:
            batches.append(batch)
            batch = []
            atoms = edges = 0
    if batch and not drop_last:
        batches.append(batch)
    return batches
