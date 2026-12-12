"""Time a single graph backend, including frame reads and PaiNN E/F.

Run each backend in a separate process. CUDA is opt-in. The MD workload
applies small displacements to fixed input frames and measures force calls.
It is a neighbor-update benchmark, not a trajectory integrator.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from contextlib import redirect_stdout
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from ase.io.trajectory import Trajectory


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=["Native", "Batched"], required=True)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--traj", type=Path, default=Path("example/LiFePO4.traj"))
    parser.add_argument("--split-file", type=Path)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--workload", choices=["graph", "train", "md"], default="graph")
    parser.add_argument("--skin", type=float, default=0.)
    args = parser.parse_args()
    if min(args.batch_size, args.steps, args.repeats) < 1:
        parser.error("batch-size, steps and repeats must all be positive")
    if args.skin and (args.workload != "md" or args.backend != "Batched"):
        parser.error("skin is only used by the Batched md workload")
    cuda = args.device == "cuda"
    if cuda:
        if os.environ.get("CURATOR_TEST_CUDA") != "1":
            parser.error("Only use CURATOR_TEST_CUDA=1 on an available, idle GPU")
        torch.cuda.set_per_process_memory_fraction(0.55)

    # Keep optional dependencies' startup messages out of the JSON output.
    with redirect_stdout(sys.stderr):
        from curator.data import AseDataReader, BatchNeighborList, collate_atoms_data, properties as p
        if args.workload != "graph":
            from curator.layer import GradientOutput, PairwiseDistance
            from curator.model.base import NeuralNetworkPotential
            from curator.model.painn import Painn

    def now():
        if cuda:
            torch.cuda.synchronize()
        return perf_counter()

    torch.manual_seed(3407)
    cutoff = 5.0
    nl = BatchNeighborList(cutoff, neighbor_list=args.backend, skin=args.skin, strict=args.backend == "Batched")
    if args.workload != "graph":
        model = NeuralNetworkPotential(
            Painn(num_interactions=3, num_features=128, cutoff=cutoff),
            input_modules=[PairwiseDistance()],
            output_modules=[GradientOutput()],
        ).to(args.device).train(args.workload == "train")
    if args.workload == "train":
        opt = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=0.)
    reader = AseDataReader(compute_neighbor_list=False, default_dtype=torch.float32)
    trajectory = Trajectory(args.traj)
    ids = (json.loads(args.split_file.read_text())["train"] if args.split_file
           else torch.randperm(len(trajectory)).tolist())
    if not ids:
        parser.error("empty trajectory or training split")
    fields = [p.positions, p.n_atoms, p.image_idx, p.Z, p.cell, p.pbc]
    if args.workload == "train":
        fields += [p.energy, p.forces]
    timings = []
    observations = []

    def step(t):
        start = now()
        first = 0 if args.workload == "md" else t * args.batch_size
        samples = [reader(trajectory[ids[(first + i) % len(ids)]]) for i in range(args.batch_size)]
        batch = collate_atoms_data(samples)
        if args.workload == "md":
            batch[p.positions][0, 0] += 0.005 * t
        if args.workload == "train" and not all(
            k in batch and bool(batch["masks"][k].all()) for k in (p.energy, p.forces)
        ):
            raise ValueError("The training benchmark requires energy and force labels on every frame")
        loaded = now()
        tensors = {k: batch[k].to(args.device) for k in fields if k in batch}
        targets = {key: tensors.pop(key) for key in (p.energy, p.forces) if key in tensors}
        copied = now()
        graph = nl(tensors)
        built = now()
        if args.workload != "graph":
            prediction = model(graph)
        if args.workload == "train":
            opt.zero_grad(set_to_none=True)
            de = (prediction[p.energy].reshape(-1) - targets[p.energy].reshape(-1)) / graph[p.n_atoms]
            df = prediction[p.forces] - targets[p.forces]
            loss = de.square().mean() + 100 * df.square().mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 10., error_if_nonfinite=True)
            opt.step()
        done = now()
        durations = [loaded-start, copied-loaded, built-copied, done-built, done-start]
        return durations, [len(graph[p.positions]), len(graph[p.edge_idx])]

    cold = step(0)[0]
    if cuda:
        torch.cuda.reset_peak_memory_stats()
    for _ in range(args.repeats):
        for t in range(args.steps):
            durations, counts = step(t)
            timings.append(durations)
            observations.append(counts)
    trajectory.close()

    names = ["read_collate", "transfer", "graph", "model_step", "total"]
    times = np.array(timings)
    atoms, edges = np.sum(observations, axis=0) / times[:, -1].sum()
    print(json.dumps({
        **vars(args),
        "cold_step_ms": cold[-1] * 1e3,
        "median_ms": dict(zip(names, np.median(times, axis=0) * 1e3)),
        "p95_step_ms": np.percentile(times[:, -1], 95) * 1e3,
        "atoms_per_second": atoms,
        "edges_per_second": edges,
        "peak_allocated_bytes": torch.cuda.max_memory_allocated() if cuda else None,
        "cache_hits_including_warmup": getattr(nl.neighbor_list, "cache_hits", 0),
        "rebuilds_including_warmup": getattr(nl.neighbor_list, "rebuilds", len(timings) + 1),
    }, default=str, indent=2))


if __name__ == "__main__":
    main()
