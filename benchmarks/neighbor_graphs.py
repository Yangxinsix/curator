"""Compare graph construction only, with identical FP64 inputs in separate processes.

Run first with PYTHONPATH pointing at the baseline checkout (--mode old), then
at the new checkout (--mode cpu, torch, or jax) using the same --reference.
The two outputs are a directed list and a canonical periodic half list. Every
input frame is checked outside the timing loop, independent of edge order.
"""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import platform
from time import perf_counter_ns
from types import SimpleNamespace

import numpy as np

import curator
from curator.native import _neighbors, neighbor_pairs


def legacy(x, cell, pbc, cutoffs, threads):
    """Reproduce two independent native searches followed by NumPy transforms."""
    t0 = perf_counter_ns()
    local = neighbor_pairs(x, cutoffs[0], cell=cell, pbc=pbc, num_threads=threads)
    t1 = perf_counter_ns()
    half = np.column_stack((local.i, local.j))
    edges = np.concatenate((half, half[:, ::-1])).astype(np.int64, copy=False)
    shifts = np.concatenate((local.offsets, -local.offsets)).astype(np.int64, copy=False)
    order = np.argsort(edges[:, 0], kind="stable")
    directed = SimpleNamespace(edges=edges[order], shifts=shifts[order], pair_id=None,
                               counts=(len(edges), 0, 0))
    t2 = perf_counter_ns()
    near = neighbor_pairs(x, cutoffs[1], cell=cell, pbc=pbc, num_threads=threads)
    t3 = perf_counter_ns()
    i, j, shifts = near.i, near.j, near.offsets
    extent = max(int(shifts.max(initial=0)), -int(shifts.min(initial=0)))
    dtype = next(t for t in (np.int8, np.int16, np.int32) if extent <= np.iinfo(t).max)
    a, b, c = shifts.T
    negative = (a < 0) | ((a == 0) & ((b < 0) | ((b == 0) & (c < 0))))
    reverse = (i > j) | ((i == j) & negative)
    shifts = np.where(reverse[:, None], -shifts, shifts)
    endpoints = np.column_stack((np.minimum(i, j), np.maximum(i, j)))
    order = np.lexsort((*shifts.T[::-1], endpoints[:, 1], endpoints[:, 0]))
    endpoints = endpoints[order]
    first = np.ones(len(order), bool)
    first[1:] = np.any(endpoints[1:] != endpoints[:-1], axis=1)
    unique = endpoints[first].astype(np.min_scalar_type(max(0, len(x) - 1)))
    ids = first.cumsum(dtype=np.int32) - 1
    folded = SimpleNamespace(edges=None, shifts=shifts[order].astype(dtype), unique=unique,
                             pair_id=ids.astype(np.min_scalar_type(max(0, len(unique) - 1))),
                             counts=(len(ids), len(unique), 0))
    parts = np.diff([t0, t1, t2, t3, perf_counter_ns()]) / 1e6
    return (directed, folded), parts.tolist()


def host(a):
    return a.cpu().numpy() if hasattr(a, "detach") else np.asarray(a)


def signature(graph, grouped):
    """Hash the multiset of endpoints and signed translations, with multiplicity."""
    e, u, error = map(int, host(graph.counts))
    if error or not 0 <= e <= len(graph.shifts):
        raise ValueError(f"Invalid neighbor counts {e}, {u}, {error}")
    if graph.pair_id is not None:
        ids = host(graph.pair_id)[:e]
        if np.any((ids < 0) | (ids >= u)) or not 0 <= u <= len(graph.unique):
            raise ValueError("Invalid image group ids")
        indexed = host(graph.unique)[:u][ids]
    edges = host(graph.edges)[:e] if graph.edges is not None else indexed
    if graph.pair_id is not None and not np.array_equal(edges, indexed):
        raise ValueError("Image group refers to a different pair")
    rows = np.column_stack((edges, host(graph.shifts)[:e])).astype("<i8", copy=False)
    rows = rows[np.lexsort(rows.T[::-1])]
    pairs = int(bool(e)) + int(np.any(rows[1:, :2] != rows[:-1, :2], axis=1).sum())
    if grouped and (e if graph.pair_id is None else u) != pairs:
        raise ValueError("Missing, duplicated or unreferenced pair ids")
    return dict(edges=e, pairs=pairs, sha256=sha256(rows).hexdigest())


def load(path):
    with np.load(path, allow_pickle=False) as data:
        pos, cells = (np.asarray(data[k], dtype=np.float64, order="C") for k in ("positions", "cell"))
        pbc = tuple(map(bool, data["pbc"]))
    if pos.ndim == 2:
        pos = pos[None]
    if pos.ndim != 3 or pos.shape[-1] != 3 or not len(pos) or len(pbc) != 3:
        raise ValueError(f"Invalid geometry in {path}")
    if cells.ndim == 2:
        cells = np.broadcast_to(cells, (len(pos), 3, 3)).copy()
    if cells.shape != (len(pos), 3, 3):
        raise ValueError(f"Invalid cells in {path}")
    return list(zip(pos, cells)), pbc


class Captured:
    """Replay a device-only burst with one coordinate update per frame."""

    def __init__(self, raw, resident, repeat):
        self.raw, self.resident, self.repeat = raw, resident, repeat
        self.graph = None

    def capture(self):
        import torch

        self.stream = torch.cuda.Stream()
        self.start, self.end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        with torch.cuda.stream(self.stream):
            self.x, self.cell = (a.clone() for a in self.resident[0])
            # Any lazy compilation and allocations must finish before capture.
            for _ in range(3):
                self.raw(self.x, self.cell)
        self.stream.synchronize()
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=self.stream):
            for _ in range(self.repeat):
                self.outputs = self.raw(self.x, self.cell)

    def __call__(self, i):
        import torch

        if self.graph is None:
            self.capture()
        x, cell = self.resident[i]
        with torch.cuda.stream(self.stream):
            self.x.copy_(x)
            self.cell.copy_(cell)
            self.start.record()
            self.graph.replay()
            self.end.record()
        self.end.synchronize()
        return self.outputs, None


def methods(args, frames, pbc, ref, meta):
    """Return callables indexed by frame, each synchronizing its complete graph."""
    if args.mode == "old":
        return {"old": lambda i: legacy(*frames[i], pbc, args.cutoffs, args.threads)}

    from curator.native.neighbors import NeighborRequest, neighbor_list, single_image

    group = not all(single_image(cell, pbc, args.cutoffs[1]) for _, cell in frames)
    requests = (NeighborRequest(args.cutoffs[0], directed=True),
                NeighborRequest(args.cutoffs[1], group_images=group))
    meta["group_images"] = group
    if args.mode == "cpu":
        def cpu(i, split):
            x, cell = frames[i]
            opts = dict(cell=cell, pbc=pbc, num_threads=args.threads)
            if split:
                graphs = tuple(neighbor_list(x, (r,), **opts)[0] for r in requests)
            else:
                graphs = neighbor_list(x, requests, **opts)
            return graphs, None

        return {"fused": lambda i: cpu(i, False), "split": lambda i: cpu(i, True)}

    if args.cell_hints:
        from curator.native.neighbors.gpu import initial_capacities
        xyz, lattice = frames[0]
        caps = initial_capacities(len(xyz), requests, host_cell=lattice, pbc=pbc)
        meta["capacity_source"] = "first_cell"
    else:
        caps = tuple(max(1, math.ceil(max(f[k]["edges"] for f in ref) * (1 + args.margin))) for k in range(2))
        meta["capacity_source"] = "observed_plus_margin"
    meta["capacities"] = caps

    def build(x, cell, checked=True):
        return neighbor_list(x, requests, cell=cell, pbc=pbc, capacities=caps, checked=checked)

    if args.mode == "torch":
        import torch
        meta.update(device=torch.cuda.get_device_name(), framework=torch.__version__)
        upload = lambda a: torch.as_tensor(a, device="cuda")
        ready = lambda _: torch.cuda.synchronize()
        raw = lambda x, cell: build(x, cell, False)
    else:
        import jax
        jax.config.update("jax_enable_x64", True)
        device = jax.devices("gpu")[0]
        meta.update(device=device.device_kind, framework=jax.__version__)
        upload = lambda a: jax.device_put(a, device)
        ready = jax.block_until_ready
        raw = jax.jit(lambda x, cell: build(x, cell, False))

    resident = [(upload(x), upload(cell)) for x, cell in frames]
    ready(resident)

    def call(i, op, transfer=False):
        x, cell = map(upload, frames[i]) if transfer else resident[i]
        graphs = op(x, cell)
        ready(graphs)
        return graphs, None

    runs = {"checked": lambda i: call(i, build), "raw": lambda i: call(i, raw)}
    if args.split:
        def split(x, cell):
            return tuple(neighbor_list(x, (r,), cell=cell, pbc=pbc, capacities=(cap,))[0]
                         for r, cap in zip(requests, caps, strict=True))

        runs["split_checked"] = lambda i: call(i, split)
    if args.transfer:
        runs["transfer_checked"] = lambda i: call(i, build, True)
    if args.capture:
        runs["capture"] = Captured(raw, resident, args.capture_repeat)
    return runs


def measure(run, args, n, reference):
    # The first call includes optional compilation. Validation is never timed.
    digests = []
    for i in range(n):
        t = perf_counter_ns()
        graphs, _ = run(i)
        if i == 0:
            cold_ms = (perf_counter_ns() - t) / 1e6
        actual = [signature(g, grouped=k == 1) for k, g in enumerate(graphs)]
        if reference is not None and actual != reference[i]:
            raise ValueError(f"Geometry mismatch at frame {i}: {actual} vs {reference[i]}")
        digests.append(actual)
        del graphs
    for t in range(args.warmup):
        run(t % n)
    if args.mode == "torch":
        import torch
        torch.cuda.reset_peak_memory_stats()
        start_bytes = torch.cuda.memory_allocated()
    times, stages, wall = [], [], []
    for t in range(args.repeats):
        start = perf_counter_ns()
        graphs, parts = run(t % n)
        elapsed = (perf_counter_ns() - start) / 1e6
        if isinstance(run, Captured):
            wall.append(elapsed)
            elapsed = run.start.elapsed_time(run.end) / run.repeat
        times.append(elapsed)
        if parts is not None:
            stages.append(parts)
        # The raw device call is deliberately unchecked within the timed region.
        for g, expected in zip(graphs, digests[t % n]):
            e, _, error = map(int, host(g.counts))
            if error or e != expected["edges"]:
                raise ValueError(f"Invalid timed step {t}, count {e}, status {error}")
        del g, graphs
    stats = dict(cold_ms=cold_ms, median_ms=float(np.median(times)),
                 p95_ms=float(np.percentile(times, 95)), samples_ms=times)
    if stages:
        stats["stages_ms"] = dict(zip(("local_search", "local_expand", "near_search", "near_fold"),
                                      np.asarray(stages).T.tolist()))
    if args.mode == "torch":
        stats["peak_extra_torch_bytes"] = torch.cuda.max_memory_allocated() - start_bytes
        if isinstance(run, Captured):
            # The graph and its buffers remain resident before the timed loop.
            stats.update(timing="cuda_event_per_search", searches_per_replay=run.repeat,
                         replay_wall_ms=wall, resident_torch_bytes=start_bytes)
    elif args.mode == "jax":
        import jax
        info = jax.devices("gpu")[0].memory_stats() or {}
        stats["process_peak_jax_bytes"] = info.get("peak_bytes_in_use")
    return stats, digests


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("old", "cpu", "torch", "jax"), required=True)
    parser.add_argument("--inputs", nargs="+", type=Path, required=True)
    parser.add_argument("--cutoffs", type=float, nargs=2, metavar=("DIRECTED", "HALF"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--split", action="store_true", help="Also time independent checked CUDA calls")
    parser.add_argument("--cell-hints", action="store_true",
                        help="Use first-cell CUDA capacity estimates. Raw calls fail on any overflow")
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=0)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=20, help="Total calls per input and method, cycling frames")
    parser.add_argument("--margin", type=float, default=.1, help="Extra CUDA capacity above observed maxima")
    parser.add_argument("--transfer", action="store_true", help="Also time checked calls including coordinate upload")
    parser.add_argument("--capture", action="store_true", help="Also measure Torch CUDA graph device time")
    parser.add_argument("--capture-repeat", type=int, default=8, help="Searches per captured replay")
    args = parser.parse_args()
    if args.capture and (args.mode != "torch" or args.capture_repeat < 1):
        parser.error("--capture requires --mode torch and a positive --capture-repeat")
    if args.repeats < 1 or min(args.margin, args.warmup, args.threads) < 0:
        parser.error("Use positive repeats, non-negative margin, warmup and threads")
    if args.output.resolve() == args.reference.resolve():
        parser.error("Use separate reference and timing files")
    if args.mode == "old" and hasattr(_neighbors, "neighbor_graphs"):
        parser.error("Use the unmodified native extension on PYTHONPATH for --mode old")
    if args.mode in ("torch", "jax") and not os.environ.get("SLURM_JOB_ID"):
        if os.environ.get("CURATOR_TEST_CUDA") != "1":
            parser.error("Set CURATOR_TEST_CUDA=1 only on an idle device")
        if args.mode == "torch":
            import torch
            torch.cuda.set_per_process_memory_fraction(.55)
        else:
            os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", ".55")

    report = dict(mode=args.mode, host=platform.node(), curator=curator.__file__,
                  extension=_neighbors.__file__, numpy=np.__version__, threads=args.threads,
                  cutoffs=args.cutoffs, repeats=args.repeats, warmup=args.warmup, inputs={})
    print(report, flush=True)
    ref = {} if args.mode == "old" else json.loads(args.reference.read_text())
    for path in args.inputs:
        frames, pbc = load(path)
        key = sha256(path.read_bytes()).hexdigest()
        baseline = None if args.mode == "old" else ref[key]["frames"]
        if baseline is not None and ref[key]["cutoffs"] != args.cutoffs:
            raise ValueError("Reference cutoffs differ")
        record = dict(atoms=len(frames[0][0]), frame_count=len(frames), sha256=key, methods={})
        for name, run in methods(args, frames, pbc, baseline, record).items():
            stats, digests = measure(run, args, len(frames), baseline)
            record["methods"][name] = stats
            if baseline is None:
                ref[key] = dict(frames=digests, cutoffs=args.cutoffs)
            print(f"{path.name} {name}: {stats['median_ms']:.4f} ms median, "
                  f"{stats['p95_ms']:.4f} ms p95, {len(digests)} frames verified", flush=True)
        report["inputs"][path.name] = record
        args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        if args.mode == "old":
            args.reference.write_text(json.dumps(ref, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
