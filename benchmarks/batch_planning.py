"""CPU-only graph budgeting and loader benchmark.

Run in an installed checkout, e.g. python benchmarks/batch_planning.py
example/*.traj /path/to/mp20_train.traj --output batches.json. The packing
experiment fixes the permutation so policies compare identical frame order.
The loader experiment includes ASE, Native and collation, excluding model,
device transfer and graph padding.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
from time import perf_counter

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np
from ase.io.trajectory import Trajectory

from curator.core.batching import pack_batches
from curator.native import neighbor_pairs

SEEDS = (3407, 3408, 3409)
CUTOFF = 5.0
ATOM_LIMIT = 192
EDGE_LIMIT = 6144


def frame_counts(path):
    counts = []
    with Trajectory(str(path)) as trajectory:
        for frame in trajectory:
            pairs = neighbor_pairs(
                frame.positions, CUTOFF, cell=frame.cell.array, pbc=frame.pbc, num_threads=1
            )
            counts.append((len(frame), 2 * pairs.count))
    return np.asarray(counts, dtype=np.int64)


def budget_results(counts, seed):
    order = np.random.default_rng(seed).permutation(len(counts))
    results = []
    for frames, atoms, edges in (
        (16, None, None), (16, ATOM_LIMIT, None),
        (16, ATOM_LIMIT, EDGE_LIMIT), (24, ATOM_LIMIT, EDGE_LIMIT),
    ):
        batches = pack_batches(
            order, counts[:, 0], counts[:, 1], frames,
            max_atoms_per_batch=atoms, max_edges_per_batch=edges,
        )
        if not np.array_equal(np.concatenate(batches), order):
            raise RuntimeError("Packing changed the ordered sample IDs")
        sizes = np.array([(len(ids), *counts[ids].sum(axis=0)) for ids in batches])
        if not np.array_equal(sizes[:, 1:].sum(axis=0), counts.sum(axis=0)):
            raise RuntimeError("Packing changed the number of atoms or edges")
        result = {
            "limits": [frames, atoms, edges],
            "batches": len(sizes),
            "max": sizes.max(axis=0).tolist(),
            "over_atom_limit": int((sizes[:, 1] > ATOM_LIMIT).sum()),
            "over_edge_limit": int((sizes[:, 2] > EDGE_LIMIT).sum()),
        }
        if atoms is not None and edges is not None:
            # Fixed shapes include the reserved dummy graph and endpoint.
            capacity = [frames + 1, atoms + 1, edges]
            result["capacity"] = capacity
            result["fill"] = (sizes.mean(axis=0) / capacity).tolist()
        results.append(result)
    return results


def loader_results(path, counts, workers, samples, repeats):
    import torch
    from torch.utils.data import DataLoader, Subset
    from curator.data import AseDataset, NativeNeighborList, collate_atoms_data, properties as p

    torch.set_num_threads(1)
    ds = AseDataset(
        str(path), cutoff=CUTOFF, default_dtype=torch.float64,
        transforms=[NativeNeighborList(cutoff=CUTOFF, num_threads=1)],
    )
    rng = np.random.default_rng(SEEDS[0])
    ids = rng.choice(len(ds), min(len(ds), samples), replace=False).tolist()
    expected = counts[ids]
    loader = DataLoader(
        Subset(ds, ids), batch_size=8, collate_fn=collate_atoms_data,
        num_workers=workers, persistent_workers=workers > 0,
    )
    elapsed, delays = [], []
    for iteration in range(repeats + 1):
        observed = []
        start = last = perf_counter()
        for batch in loader:
            now = perf_counter()
            if iteration:
                delays.append(now - last)
            last = now
            observed.append((batch[p.n_atoms], batch[p.n_pairs]))
        seconds = perf_counter() - start
        actual = np.column_stack([torch.cat(tensors).numpy() for tensors in zip(*observed)])
        if not np.array_equal(actual, expected):
            raise RuntimeError(f"Unexpected frame counts using {workers} workers for {path}")
        elapsed.append(seconds)
    median = float(np.median(elapsed[1:]))
    return {
        "num_workers": workers, "frames": len(ids), "cold_s": elapsed[0],
        "repetitions_s": elapsed[1:], "median_s": median,
        "p95_batch_ms": float(1000 * np.percentile(delays, 95)),
        "atoms_per_s": float(expected[:, 0].sum() / median),
        "edges_per_s": float(expected[:, 1].sum() / median),
    }


def file_digest(path):
    sha = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            sha.update(block)
    return sha.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trajectories", nargs="+", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--samples", type=int, default=512)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--workers", type=int, nargs="*", default=[0, 2, 4],
                        help="Pass --workers without values to run only packing")
    args = parser.parse_args()
    if args.samples < 1 or args.repeats < 1:
        parser.error("samples and repeats must be positive")
    result = {
        "cutoff": CUTOFF, "dtype": "float64", "native_threads": 1,
        "loader_batch_size": 8, "loader_seed": SEEDS[0], "datasets": {},
    }
    for path in args.trajectories:
        counts = frame_counts(path)
        dataset = {
            "sha256": file_digest(path), "frames": len(counts),
            "atoms": int(counts[:, 0].sum()), "directed_edges": int(counts[:, 1].sum()),
            "budgets": {seed: budget_results(counts, seed) for seed in SEEDS},
            "loader": [],
        }
        result["datasets"][path.name] = dataset
        for workers in args.workers:
            row = loader_results(path, counts, workers, args.samples, args.repeats)
            dataset["loader"].append(row)
            print(path.name, workers, round(row["median_s"], 4), flush=True)
        print(path.name, len(counts), dataset["directed_edges"], flush=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
