"""Plan a bounded set of padded graph shapes from observed frame sizes.

No training framework or accelerator is needed. Each split is planned separately.
"""

import logging
from collections import Counter, defaultdict
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from hashlib import sha256
from math import isfinite
from numbers import Real
from random import Random

from .batching import Bucket, _count, pack_batches, smallest_bucket


@dataclass(frozen=True)
class BucketOptions:
    max_buckets: int = 6
    target_utilization: float = .85

    def __post_init__(self):
        object.__setattr__(self, "max_buckets", _count("max_buckets", self.max_buckets, 1))
        target = self.target_utilization
        if (isinstance(target, bool) or not isinstance(target, Real)
                or not isfinite(target) or not 0 < target <= 1):
            raise ValueError("target_utilization must be in (0, 1]")
        object.__setattr__(self, "target_utilization", float(target))


def auto_options(batching=None, bucketing=None, *, manual=False):
    """Resolve data.batching=auto or data.bucketing.mode=auto without changing old defaults."""
    if bucketing is not None and not isinstance(bucketing, Mapping):
        raise ValueError("data.bucketing must be a mapping")
    options = dict(bucketing or {})
    mode = options.pop("mode", None)
    for key, value in (("batching", batching), ("bucketing.mode", mode)):
        if value not in (None, "auto"):
            raise ValueError(f"data.{key} must be null or 'auto'")
    try:
        result = BucketOptions(**options)
    except TypeError as exc:
        raise ValueError(f"Invalid data.bucketing options: {exc}") from exc
    if batching is None and mode is None:
        return None
    if manual:
        raise ValueError("Automatic bucketing conflicts with explicit jax.buckets or data.micro_padding")
    return result


def domain_settings(shared, overrides):
    """Override individual bucket settings without losing the shared mode or target."""
    config = {**shared, **overrides}
    if isinstance(shared.get("bucketing"), Mapping) and isinstance(overrides.get("bucketing"), Mapping):
        config["bucketing"] = {**shared["bucketing"], **overrides["bucketing"]}
    return config


def _shape(rows):
    """Bounding box for (graphs, atoms, edges) batch sizes, including the dummy slots."""
    g, a, e = (max(row[i] for row in rows) for i in range(3))
    return Bucket(g + 1, a + 1, e)


def _split(rows, atom_weight, edge_weight):
    """Find the most useful axis-aligned split by scanning prefix and suffix maxima."""
    def cost(n, a, e):
        return n * (a * atom_weight + e * edge_weight)

    original = _shape(rows)
    before = cost(len(rows), original.atoms - 1, original.edges)
    best = 0, None
    for axis in (1, 2):
        ordered = sorted(rows, key=lambda r: r[axis])
        if ordered[0][axis] == ordered[-1][axis]:
            continue
        suffix = []
        a = e = 0
        for _, atoms, edges in reversed(ordered):
            a, e = max(a, atoms), max(e, edges)
            suffix.append((a, e))
        a = e = 0
        for i in range(1, len(ordered)):
            previous = ordered[i - 1]
            a, e = max(a, previous[1]), max(e, previous[2])
            if previous[axis] == ordered[i][axis]:
                continue
            gain = before - cost(i, a, e) - cost(len(rows) - i, *suffix[-1 - i])
            if gain > best[0]:
                best = gain, (ordered, i)
    return best


def _fit(rows, actual, options, atoms, edges):
    # Normalize the two resources separately. Many edges must not drown out atom waste.
    def candidate(group):
        return _shape(group), group, None

    # The loader always picks the fitting bucket with the fewest edges. A row
    # can fit more than one rectangle, so score that exact choice after each split.
    groups = [candidate(rows)]
    best, best_buckets = (-1., -1.), ()
    while True:
        buckets = tuple(sorted({b for b, _, _ in groups}, key=lambda b: (b.edges, b.atoms, b.graphs)))
        allocated_atoms = allocated_edges = 0
        for shape, count in actual.items():
            bucket = smallest_bucket(buckets, *shape)
            allocated_atoms += count * bucket.atoms
            allocated_edges += count * bucket.edges
        atom_fill = atoms / allocated_atoms
        edge_fill = edges / allocated_edges if allocated_edges else 1.
        fill = min(atom_fill, edge_fill)
        score = fill, atom_fill + edge_fill
        if score > best:
            best, best_buckets = score, buckets
        if fill >= options.target_utilization or len(groups) >= options.max_buckets:
            break
        for i, (bucket, group, split) in enumerate(groups):
            if split is None:
                groups[i] = bucket, group, _split(group, edges or 1, atoms)
        index = max(range(len(groups)), key=lambda i: groups[i][2][0])
        gain, split = groups[index][2]
        if not gain:
            break
        ordered, cut = split
        groups[index:index + 1] = [candidate(ordered[:cut]), candidate(ordered[cut:])]
    return best[0], best_buckets


def _pools(ids, sizes, edges, ratio):
    """Exchange nearby frames each epoch without invalidating a slot's size bound."""
    pool = []
    for i in ids:
        a, e = sizes[i], edges[i]
        if pool and (min(a0, a) < ratio * max(a1, a) or min(e0, e) < ratio * max(e1, e)):
            yield tuple(pool), a1, e1
            pool = []
        if not pool:
            a0 = a1 = a
            e0 = e1 = e
        pool.append(i)
        a0, a1 = min(a0, a), max(a1, a)
        e0, e1 = min(e0, e), max(e1, e)
    if pool:
        yield tuple(pool), a1, e1


_FIELDS = ("graphs", "atoms", "edges")


def utilization(usage):
    """Summarize real versus allocated slots in shape-keyed training or planning counts."""
    real = dict.fromkeys(_FIELDS, 0)
    allocated = dict.fromkeys(_FIELDS, 0)
    batches = 0
    for key, counts in usage.items():
        batches += counts["steps"]
        for field, size in zip(_FIELDS, map(int, key.split("x")), strict=True):
            real[field] += counts[field]
            allocated[field] += size * counts["steps"]
    ratios = {k: real[k] / allocated[k] if allocated[k] else 1. for k in _FIELDS}
    return dict(frames=real["graphs"], batches=batches, real=real, allocated=allocated,
                utilization=ratios, padding_fraction={k: 1. - v for k, v in ratios.items()})


def _distribution(values):
    values = sorted(values)
    return {name: values[(len(values) - 1) * q // 100]
            for name, q in (("min", 0), ("p50", 50), ("p95", 95), ("max", 100))}


def plan_report(domains):
    """Describe one complete pass before trainer limits, domain cycling or DDP replication."""
    results = {}
    for name, (plans, seed) in domains.items():
        if not plans:
            continue
        results[name] = {}
        for split, plan in plans.items():
            row = plan.report(seed=seed if split == "train" else None)
            results[name][split] = row
            ratios = row["utilization"]
            logging.getLogger("curator").info(
                "%s/%s planned %d batches in %d buckets, %.1f%% atom and %.1f%% edge utilization",
                name, split, row["batches"], len(plan.buckets), 100 * ratios["atoms"], 100 * ratios["edges"],
            )
    return dict(mode="auto", scope="epoch_0_plan", domains=results)


@dataclass(frozen=True)
class BucketPlan:
    """A fixed slot layout with deterministic reshuffling and bounded batch shapes."""
    n_atoms: tuple[int, ...]
    n_edges: tuple[int, ...]
    batch_size: int
    options: BucketOptions
    buckets: tuple[Bucket, ...]
    _pools: tuple[tuple[int, ...], ...]
    _slots: tuple[tuple[int, ...], ...]
    layout: str
    _fingerprint: str

    def identity(self):
        return dict(version=1, batch_size=self.batch_size, layout=self.layout, options=asdict(self.options),
                    buckets=[asdict(b) for b in self.buckets], fingerprint=self._fingerprint)

    def batches(self, seed=None, epoch=0):
        """Permute within size-compatible pools and shuffle complete batches."""
        if seed is None:
            return [list(batch) for batch in self._slots]
        rng = Random(f"{_count('seed', seed)}:{_count('epoch', epoch)}")
        order = list(range(len(self.n_atoms)))
        for pool in self._pools:
            values = list(pool)
            rng.shuffle(values)
            for slot, value in zip(pool, values):
                order[slot] = value
        batches = [[order[i] for i in batch] for batch in self._slots]
        rng.shuffle(batches)
        return batches

    def report(self, seed=None, epoch=0):
        """Report the requested pass, counting spare graph and atom slots as allocated."""
        usage = {}
        for ids in self.batches(seed, epoch):
            actual = (len(ids), sum(self.n_atoms[i] for i in ids), sum(self.n_edges[i] for i in ids))
            b = smallest_bucket(self.buckets, *actual)
            key = f"{b.graphs}x{b.atoms}x{b.edges}"
            row = usage.setdefault(key, dict(graphs=0, atoms=0, edges=0, steps=0))
            for name, n in zip(_FIELDS, actual):
                row[name] += n
            row["steps"] += 1
        result = utilization(usage)
        return dict(**self.identity(), **result, usage=usage,
                    per_frame=dict(atoms=_distribution(self.n_atoms), edges=_distribution(self.n_edges)),
                    target_met=min(result["utilization"][k] for k in ("atoms", "edges"))
                    >= self.options.target_utilization)


def _interleave(indices, batch_size):
    """Deal descending costs across batches, reversing direction on each pass."""
    count = (len(indices) + batch_size - 1) // batch_size
    result = [[] for _ in range(count)]
    for i, frame in enumerate(reversed(indices)):
        row, column = divmod(i, count)
        result[column if row % 2 == 0 else -1 - column].append(frame)
    return result


def plan_buckets(n_atoms, n_edges, batch_size, *, options=BucketOptions(), pbc=None,
                 bucket_width=None, max_atoms_per_batch=None, max_edges_per_batch=None):
    """Pack similar frames, then compress their actual batch envelopes into a few shapes.

    Hard boundaries (PBC, width) limit mixing but can share compiled shapes. Reserving
    at most half the target slack for within-pool variation keeps batches valid for
    every shuffle. No split uses statistics from a different split.
    """
    batch_size = _count("batch_size", batch_size, 1)
    if max_atoms_per_batch is not None:
        max_atoms_per_batch = _count("max_atoms_per_batch", max_atoms_per_batch, 1)
    if max_edges_per_batch is not None:
        max_edges_per_batch = _count("max_edges_per_batch", max_edges_per_batch)
    sizes = tuple(_count("n_atoms", n, 1) for n in n_atoms)
    edges = tuple(_count("n_edges", n) for n in n_edges)
    if not sizes or len(sizes) != len(edges):
        raise ValueError("Automatic bucketing requires matching, nonempty atom and directed-edge counts")
    if pbc is not None and len(pbc) != len(sizes):
        raise ValueError("pbc and n_atoms must contain the same number of frames")
    if bucket_width is not None:
        bucket_width = _count("bucket_width", bucket_width, 1)
    # Report the real offending frame before using conservative pool bounds.
    for i, (n, e) in enumerate(zip(sizes, edges)):
        if ((max_atoms_per_batch is not None and n > max_atoms_per_batch) or
                (max_edges_per_batch is not None and e > max_edges_per_batch)):
            raise ValueError(f"Frame {i} ({n} atoms, {e} directed edges) exceeds "
                             "max_atoms_per_batch or max_edges_per_batch")
    groups = defaultdict(list)
    for i, n in enumerate(sizes):
        boundary = () if pbc is None else tuple(map(bool, pbc[i]))
        if pbc is not None and len(boundary) != 3:
            raise ValueError("pbc requires three axes per frame")
        groups[boundary, (n - 1) // bucket_width if bucket_width else None].append(i)
    atoms_total, edges_total = sum(sizes), sum(edges)

    def pressure(i):
        return (max(sizes[i] * edges_total, edges[i] * atoms_total), sizes[i], edges[i])

    pools = []
    upper_a, upper_e = list(sizes), list(edges)
    for ids in groups.values():
        ids.sort(key=pressure)
        for pool, atoms, pairs in _pools(ids, sizes, edges, (1 + options.target_utilization) / 2):
            if len(pool) > 1:
                pools.append(pool)
            for i in pool:
                upper_a[i], upper_e[i] = atoms, pairs

    def layout(balanced):
        slots = []
        for ids in groups.values():
            for order in (_interleave(ids, batch_size) if balanced else (ids,)):
                slots.extend(pack_batches(order, upper_a, upper_e, batch_size,
                                          max_atoms_per_batch=max_atoms_per_batch,
                                          max_edges_per_batch=max_edges_per_batch))
        actual = Counter((len(s), sum(sizes[i] for i in s), sum(edges[i] for i in s)) for s in slots)
        # Include observed shapes when locating cuts and a guard shape for
        # each distinct worst case, so all subsequent shuffles still fit.
        upper = {(len(s), sum(upper_a[i] for i in s), sum(upper_e[i] for i in s)) for s in slots}
        rows = list(actual.elements()) + sorted(upper.difference(actual))
        fill, buckets = _fit(rows, actual, options, atoms_total, edges_total)
        return fill, buckets, slots

    # Sorting keeps outliers separate. Mixing large and small graphs can achieve
    # a tighter envelope on broad distributions. Never add updates to improve fill.
    fill, buckets, slots = layout(False)
    strategy = "grouped"
    if fill < options.target_utilization and len(slots) > 1 and batch_size > 1:
        alternative, capacities, mixed = layout(True)
        if alternative > fill and len(mixed) <= len(slots):
            buckets, slots, strategy = capacities, mixed, "balanced"
    digest = sha256()
    for part in (sizes, edges, pools, slots, bucket_width, max_atoms_per_batch, max_edges_per_batch):
        digest.update(repr(part).encode())
        digest.update(b"\n")
    return BucketPlan(sizes, edges, batch_size, options, buckets, tuple(pools), tuple(map(tuple, slots)),
                      strategy, digest.hexdigest())
