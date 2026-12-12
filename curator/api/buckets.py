"""Preview static graph capacities using the CPU neighbor list."""

from contextlib import closing
from dataclasses import asdict
from math import isfinite
from numbers import Real
from os import PathLike
from pathlib import Path

import numpy as np
from ase import Atoms

from ..core.artifacts import to_jsonable
from ..core.batching import _count, inferred_bucket
from ..core.bucketing import BucketOptions, plan_buckets as _plan_buckets
from ..core.topology import native_edges
from .data import iter_frames


def _frames(datapath):
    sources = (datapath,) if isinstance(datapath, (str, PathLike, Atoms)) else datapath
    for source in sources:
        if isinstance(source, (str, PathLike)):
            source = Path(source).expanduser()
            if Path(str(source).rsplit("@", 1)[0]).suffix in (".sqlite", ".sqlite3"):
                from ..backends.jax.data.sources import open_sources

                with open_sources(source) as (size, frame_at):
                    for index in range(size):
                        yield frame_at(index)
                continue
        yield from iter_frames(source)


def plan_buckets(
    datapath, *, batch_size=8, cutoff=5.0, max_buckets=6, target_utilization=0.85,
    max_atoms_per_batch=None, max_edges_per_batch=None, bucket_by_pbc=False,
    bucket_width=None, max_neighbors=None,
) -> dict:
    """Preview batches for every selected frame, without a train/validation split.

    Accept ASE structures, local ASE files, Curator SQLite files or an ordered
    iterable of these inputs. Use path@start:stop:step for a frame selection.
    Only per-frame counts and optional periodicity are kept after building
    each directed neighbor list. No labels, calculator or model are required.
    """
    options = BucketOptions(max_buckets=max_buckets, target_utilization=target_utilization)
    if isinstance(cutoff, bool) or not isinstance(cutoff, Real) or not isfinite(cutoff) or cutoff <= 0:
        raise ValueError("cutoff must be positive and finite")
    if not isinstance(bucket_by_pbc, bool):
        raise ValueError("bucket_by_pbc must be a boolean")
    batch_size = _count("batch_size", batch_size, 1)
    if max_neighbors is not None:
        max_neighbors = _count("max_neighbors", max_neighbors, 1)
    limits = dict(bucket_width=bucket_width, max_atoms_per_batch=max_atoms_per_batch,
                  max_edges_per_batch=max_edges_per_batch)
    for key, value in limits.items():
        if value is not None:
            limits[key] = _count(key, value, 0 if key == "max_edges_per_batch" else 1)
    n_atoms, n_edges = [], []
    pbc = [] if bucket_by_pbc else None
    with closing(_frames(datapath)) as frames:
        for index, atoms in enumerate(frames):
            if not len(atoms):
                raise ValueError(f"Frame {index} has no atoms")
            if not np.isfinite(atoms.positions).all() or not np.isfinite(atoms.cell.array).all():
                raise ValueError(f"Frame {index} requires finite positions and cell vectors")
            n_atoms.append(len(atoms))
            n_edges.append(len(native_edges(atoms.positions, atoms.cell.array, atoms.pbc, cutoff, max_neighbors)[0]))
            if pbc is not None:
                pbc.append(tuple(map(bool, atoms.pbc)))
    if not n_atoms:
        raise ValueError("No frames selected for bucket planning")

    plan = _plan_buckets(n_atoms, n_edges, batch_size, options=options, pbc=pbc, **limits)
    report = plan.report()
    # Hold the packing and number of updates fixed. The reference compares
    # storage for this selection without guessing a backend's shuffle order.
    capacity = inferred_bucket(
        min(batch_size, len(n_atoms)), max(n_atoms), max(n_edges),
        max_atoms_per_batch=max_atoms_per_batch, max_edges_per_batch=max_edges_per_batch,
    )
    allocated = {k: n * report["batches"] for k, n in asdict(capacity).items()}
    reference = dict(
        bucket=asdict(capacity), allocated=allocated,
        utilization={k: report["real"][k] / n if n else 1. for k, n in allocated.items()},
        saved_fraction={k: 1. - report["allocated"][k] / n if n else 0. for k, n in allocated.items()},
    )
    return to_jsonable({
        "ok": True, "status": "preview", "scope": "all_selected",
        "cutoff": float(cutoff), "max_neighbors": max_neighbors, "bucket_by_pbc": bucket_by_pbc,
        **limits, **report, "single_bucket_reference": reference,
    })
