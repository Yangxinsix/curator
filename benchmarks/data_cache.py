"""CPU-only benchmark for training split scans and complete DataLoader passes.

Run from the repository with PYTHONPATH=. OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python benchmarks/data_cache.py example/*.traj --workers 0 2 4
"""
import argparse
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np
import torch

from curator.data import AtomsDataModule, properties as p


def _init(source, frames, workers, seed, cache):
    start = perf_counter()
    dm = AtomsDataModule(
        batch_size=8, datapath=str(source), cutoff=5.0, num_workers=workers,
        num_train=frames, num_val=0, split_seed=seed, shuffle=False,
        cache_dir=cache, cache_topology=cache is not None,
        persistent_workers=bool(workers), pin_memory=False, atomic_energies=None,
    )
    dm.setup()
    dm._get_avg_num_neighbors()
    return dm, perf_counter() - start


def _epoch(loader):
    start = prev = perf_counter()
    n_atoms = n_edges = frames = 0
    costs = []
    for batch in loader:
        frames += len(batch[p.n_atoms])
        n_atoms += len(batch[p.positions])
        n_edges += len(batch[p.edge_idx])
        now = perf_counter()
        costs.append(now - prev)
        prev = now
    return prev - start, costs, (frames, n_atoms, n_edges)


def _measure(dm, repeats):
    loader = dm.train_dataloader()
    _, _, counts = _epoch(loader)
    times, steps = [], []
    for _ in range(repeats):
        elapsed, costs, seen = _epoch(loader)
        assert seen == counts
        times.append(elapsed)
        steps.extend(costs)
    seconds = float(np.median(times))
    return {
        "frames": counts[0], "atoms": counts[1], "edges": counts[2],
        "epoch_seconds": seconds, "batch_p95_ms": float(np.percentile(steps, 95)) * 1e3,
        "atoms_per_second": counts[1] / seconds, "edges_per_second": counts[2] / seconds,
    }


def benchmark(source, frames, workers, seed, repeats):
    with TemporaryDirectory() as cache:
        plain, direct_seconds = _init(source, frames, workers, seed, None)
        direct = _measure(plain, repeats)
        del plain
        cold, cold_seconds = _init(source, frames, workers, seed, cache)
        del cold
        warm, warm_seconds = _init(source, frames, workers, seed, cache)
        cached = _measure(warm, repeats)
        del warm
        for key in ("frames", "atoms", "edges"):
            assert direct[key] == cached[key]
        saved = direct["epoch_seconds"] - cached["epoch_seconds"]
        return {
            "dataset": source.name, "workers": workers, "repeats": repeats, "seed": seed,
            "cache_bytes": sum(f.stat().st_size for f in Path(cache).rglob("*") if f.is_file()),
            "direct_setup_s": direct_seconds, "cold_setup_s": cold_seconds, "warm_setup_s": warm_seconds,
            "break_even_epochs": max(cold_seconds - direct_seconds, 0) / saved if saved > 0 else None,
            "direct": direct, "cached": cached,
        }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sources", nargs="+", type=Path)
    parser.add_argument("--workers", type=int, nargs="+", default=[0])
    parser.add_argument("--frames", type=int, default=512)
    parser.add_argument("--seed", type=int, default=3407)
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    torch.set_num_threads(1)
    for workers in args.workers:
        for source in args.sources:
            result = benchmark(source, args.frames, workers, args.seed, args.repeats)
            print(json.dumps(result), flush=True)
