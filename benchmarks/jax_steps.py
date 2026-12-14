"""CPU PaiNN benchmark with synchronized warm-up, updates and EMA validation.

Run from a checkout with python -m benchmarks.jax_steps --output jax-steps.json.
The timed epochs use in-memory Native graphs and exclude checkpoint writes.
"""

import argparse
import json
import os
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

import_start = perf_counter()
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["JAX_PLATFORMS"] = "cpu"

import jax
import numpy as np
import optax
from ase.io.trajectory import TrajectoryReader

from curator.backends.jax.data import Frame, collate, plan, statistics
from curator.backends.jax.tasks.metrics import evaluator
from curator.backends.jax.models.painn import PaiNN
from curator.backends.jax.train.step import Calibration, make_step, optimizer
from curator.core.artifacts import git_revision
from curator.core.batching import Bucket
from curator.core.index import file_fingerprint
from curator.core.splits import resolve_split


IMPORT_MS = (perf_counter() - import_start) * 1000
ROOT = Path(__file__).resolve().parents[1]
BUCKET = Bucket(graphs=3, atoms=64, edges=2560)
WEIGHTS = (1., 100.)
LR = 0.0005


def elapsed(start):
    return (perf_counter() - start) * 1000


def synchronized(fn, *args):
    """Wait for every output leaf, including optimizer slots and EMA parameters."""
    start = perf_counter()
    result = jax.block_until_ready(fn(*args))
    return result, elapsed(start)


def prepare(args, times):
    start = perf_counter()
    with TrajectoryReader(str(args.trajectory)) as source:
        splits = resolve_split(len(source), split_file=args.split_file)
        atoms = {k: [source[i] for i in splits[k]] for k in ("train", "validation")}
    times["read_ms"] = elapsed(start)
    start = perf_counter()
    frames = {k: [Frame.from_atoms(a, cutoff=5.0) for a in group] for k, group in atoms.items()}
    if not all(frames.values()) or any(
        not f.weight or set(f.targets) != {"energy", "forces"}
        or not np.isfinite(f.targets["forces"]).all()
        for group in frames.values() for f in group
    ):
        raise ValueError("This benchmark requires complete, nonzero-weight E/F train and validation sets")
    times["labels_and_native_ms"] = elapsed(start)
    start = perf_counter()
    calibration, _ = statistics(frames["train"], normalize=True, scale_forces=True)
    times["statistics_ms"] = elapsed(start)
    return frames, splits, Calibration(**calibration)


class Program:
    """Track explicit compilations of the two benchmark programs by input shape."""

    def __init__(self, function, *, batch_index):
        self.function = function
        self.batch_index = batch_index
        self.executables = {}
        self.compilations = []

    def run(self, *args):
        batch = args[self.batch_index]
        shape = tuple(len(batch[key]) for key in ("graph_mask", "node_mask", "edge_mask"))
        if shape not in self.executables:
            start = perf_counter()
            lowered = self.function.lower(*args)
            lower_ms = elapsed(start)
            start = perf_counter()
            executable = lowered.compile()
            compile_ms = elapsed(start)
            self.executables[shape] = executable
            # Warm-up uses the same inputs. Its resulting parameters are discarded.
            _, warm_ms = synchronized(executable, *args)
            self.compilations.append(dict(
                shape=shape, lower_ms=lower_ms, compile_ms=compile_ms, warm_ms=warm_ms,
            ))
        return synchronized(self.executables[shape], *args)


def percentiles(values):
    median, p95 = np.percentile(values, [50, 95])
    return dict(median=float(median), p95=float(p95))


def summary(rows):
    seconds = sum(r["step_ms"] for r in rows) / 1000
    return dict(
        steps=len(rows), atoms=sum(r["atoms"] for r in rows), directed_edges=sum(r["edges"] for r in rows),
        timings_ms={k: percentiles([r[k] for r in rows]) for k in rows[0] if k.endswith("_ms")},
        atoms_per_s=sum(r["atoms"] for r in rows) / seconds,
        directed_edges_per_s=sum(r["edges"] for r in rows) / seconds,
    )


def benchmark(args):
    jax.config.update("jax_enable_x64", args.dtype == "float64")
    jax.config.update("jax_enable_compilation_cache", False)
    start = perf_counter()
    device = jax.devices("cpu")[0]
    times = {"imports_ms": IMPORT_MS, "device_init_ms": elapsed(start)}
    frames, split, cal = prepare(args, times)
    start = perf_counter()
    model, tx = PaiNN(), optimizer()
    params = model.initialize(args.seed, args.dtype)
    ema, state = jax.block_until_ready((params, tx.init(params)))
    initial = np.array(params["atom_embedding.weight"], copy=True)
    training = Program(make_step(model, cal, WEIGHTS, tx), batch_index=3)
    validation = Program(evaluator(model, cal), batch_index=1)
    times["initialize_ms"] = elapsed(start)

    def batches(stage, epoch):
        return plan(frames[stage], 2, [BUCKET], seed=args.seed if stage == "train" else None, epoch=epoch)

    def pack(stage, ids):
        return collate([frames[stage][i] for i in ids], [BUCKET], args.dtype)

    def count():
        return len(training.compilations) + len(validation.compilations)

    for stage in ("train", "validation"):
        host = pack(stage, batches(stage, 0)[0])
        batch, times[stage + "_first_put_ms"] = synchronized(jax.device_put, host)
        if stage == "train":
            _, times["train_first_run_ms"] = training.run(params, ema, state, batch, LR, 0)
        else:
            _, times["validation_first_run_ms"] = validation.run(ema, batch)
    warmed = count()

    samples = {"train": [], "validation": []}
    epochs = []
    for epoch in range(args.epochs):
        start_epoch = perf_counter()
        record = dict(epoch=epoch)
        for stage, rows in samples.items():
            start_stage = perf_counter()
            totals = {}
            for ids in batches(stage, epoch):
                t0 = perf_counter()
                host = pack(stage, ids)
                collate_ms = elapsed(t0)
                batch, put_ms = synchronized(jax.device_put, host)
                if stage == "train":
                    result, execute_ms = training.run(params, ema, state, batch, LR, len(rows))
                    params, ema, state, value, parts = result
                else:
                    result, execute_ms = validation.run(ema, batch)
                    value, parts = result
                start = perf_counter()
                _, totals_batch = jax.device_get((value, parts))
                get_ms = elapsed(start)
                step_ms = elapsed(t0)
                for key, x in totals_batch.items():
                    totals[key] = totals.get(key, 0) + x.item()
                rows.append(dict(
                    epoch=epoch, ids=[split[stage][i] for i in ids],
                    atoms=int(host["node_mask"].sum()), edges=int(host["edge_mask"].sum()),
                    collate_ms=collate_ms, device_put_ms=put_ms, execute_ms=execute_ms,
                    device_get_ms=get_ms, step_ms=step_ms,
                ))
            record[stage + "_loss"] = sum(
                w * totals[k + "_sum"] / totals[k + "_count"]
                for k, w in zip(("energy", "forces"), WEIGHTS)
            )
            record[stage + "_ms"] = elapsed(start_stage)
        record["epoch_ms"] = elapsed(start_epoch)
        record["compiled_programs"] = count()
        epochs.append(record)
    if count() != warmed:
        raise RuntimeError("Steady-state execution compiled another shape")
    delta = np.max(np.abs(np.asarray(params["atom_embedding.weight"]) - initial))
    if int(state[0].count) != len(samples["train"]) or not np.isfinite(delta) or delta == 0:
        raise RuntimeError("Expected finite nonzero AdamW updates on every training batch")
    return dict(
        commit=git_revision(), device=str(device), dtype=args.dtype, jax=jax.__version__,
        optax=optax.__version__, seed=args.seed, model=asdict(model), calibration=asdict(cal),
        learning_rate=LR, weights=WEIGHTS, optimizer_updates=int(state[0].count),
        max_abs_embedding_change=float(delta),
        cpu_affinity=len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
        environment={k: os.getenv(k) for k in ("JAX_PLATFORMS", "CUDA_VISIBLE_DEVICES",
                     "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "XLA_FLAGS")},
        inputs=file_fingerprint([args.trajectory, args.split_file]), bucket=asdict(BUCKET),
        setup_ms=times, compiled_programs=warmed, new_programs_after_warmup=count() - warmed,
        compilation={"train": training.compilations, "validation": validation.compilations},
        steady={stage: summary(rows) for stage, rows in samples.items()},
        epoch_ms=percentiles([r["epoch_ms"] for r in epochs]), epochs=epochs, samples=samples,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trajectory", type=Path, default=ROOT / "example/LiFePO4.traj")
    parser.add_argument("--split-file", type=Path, default=ROOT / "benchmarks/lifepo4_split.json")
    parser.add_argument("--dtype", choices=("float32", "float64"), default="float32")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--seed", type=int, default=3407)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive")
    report = benchmark(args)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(report["steady"], indent=2))
