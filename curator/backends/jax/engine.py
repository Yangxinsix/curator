"""Deterministic single-device PaiNN training, restart and independent evaluation."""

import json
import logging
import math
import shutil
from dataclasses import asdict
from pathlib import Path

import jax
import numpy as np
import optax
from omegaconf import OmegaConf

try:
    from jax import enable_x64
except ImportError:  # older JAX
    from jax.experimental import enable_x64

from curator.core.index import file_fingerprint
from curator.core.artifacts import ensure_dir, git_revision, to_jsonable, write_json
from . import checkpoint
from .data import capacities, collate, plan, read_frames, statistics
from .metrics import evaluator, measure
from .painn import PaiNN
from .step import Calibration, make_step, optimizer, reduce_loss


def _settings(cfg):
    task, trainer = cfg["task"], cfg["trainer"]
    opt = task.get("optimizer") or {}
    callbacks = trainer.get("callbacks", [])
    if isinstance(callbacks, dict):
        callbacks = callbacks.values()
    callbacks = {c["_target_"].split(".")[-1]: c for c in callbacks if c}
    ema = callbacks.get("ExponentialMovingAverage", {})
    decay = ema.get("decay", 0.995 if "callbacks" not in trainer else 0.)
    stop = callbacks.get("EarlyStopping", {})
    scheduler = task.get("scheduler") or {}
    return {
        "optimizer": dict(betas=opt.get("betas", [0.9, 0.999]), eps=opt.get("eps", 1e-8),
                          weight_decay=opt.get("weight_decay", 0.)),
        "step": dict(clip=trainer.get("gradient_clip_val", 10.), decay=decay,
                     use_num_updates=ema.get("use_num_updates", True)),
        "lr": opt.get("lr", 5e-4),
        "patience": stop.get("patience", task.get("patience", 200)),
        "min_delta": stop.get("min_delta", 0.),
        "lr_patience": scheduler.get("patience", 50),
        "lr_factor": scheduler.get("factor", .5),
        "lr_threshold": scheduler.get("threshold", 1e-4),
        "min_lr": scheduler.get("min_lr", 0.),
    }


def _schedule(progress, settings, value):
    """Advance validation-based callbacks only at completed epoch boundaries."""
    best = progress["best"]
    if progress["stop_best"] is None or value < progress["stop_best"] - settings["min_delta"]:
        progress.update(bad_epochs=0, stop_best=value)
    else:
        progress["bad_epochs"] += 1
    if best is None or value < best:
        progress["best"] = value
    if progress["lr_best"] is None or value < progress["lr_best"] * (1 - settings["lr_threshold"]):
        progress.update(lr_best=value, lr_bad_epochs=0)
    else:
        progress["lr_bad_epochs"] += 1
        if progress["lr_bad_epochs"] > settings["lr_patience"]:
            new_lr = max(settings["min_lr"], progress["lr"] * settings["lr_factor"])
            if progress["lr"] - new_lr > 1.0e-8:
                progress["lr"] = new_lr
            progress["lr_bad_epochs"] = 0
    return best is None or value < best


def _count_usage(usage, batch):
    """Track actual occupancy of every static training shape across restarts."""
    masks = [batch[key] for key in ("graph_mask", "node_mask", "edge_mask")]
    key = "x".join(str(len(mask)) for mask in masks)
    counts = usage.setdefault(key, dict(steps=0, graphs=0, atoms=0, edges=0))
    counts["steps"] += 1
    for name, mask in zip(("graphs", "atoms", "edges"), masks):
        counts[name] += int(mask.sum())


def train(cfg):
    with enable_x64(cfg["jax"]["dtype"] == "float64"):
        return _train(cfg)


def _train(cfg):
    data, trainer, options = cfg["data"], cfg["trainer"], cfg["jax"]
    seed = cfg.get("seed", 3407)
    rep = cfg["model"]["representation"]
    model = PaiNN(**{k: rep[k] for k in PaiNN.__dataclass_fields__ if k in rep})
    split_seed = seed if data.get("split_seed") is None else data["split_seed"]
    topology = dict(cutoff=data["cutoff"], max_neighbors=data.get("max_neighbors"))
    frames, splits = read_frames(
        data["datapath"], **topology,
        split_options=dict(
            split_file=data.get("split_file"), seed=split_seed, mode=data.get("train_val_split", "random"),
            num_train=data.get("num_train", .9), num_val=data.get("num_val", .1), num_test=data.get("num_test"),
        ),
    )
    train_frames, val_frames = frames["train"], frames["validation"]
    cal, stats = statistics(
        train_frames, normalize=data.get("normalization", True), scale_forces=data.get("scale_forces", True)
    )
    calibration = Calibration(**cal)
    dtype = options["dtype"]
    size = data.get("batch_size", 8)
    budgets = {k: data.get(k) for k in ("max_atoms_per_batch", "max_edges_per_batch")}
    buckets = capacities(train_frames + val_frames, size, options["buckets"], **budgets)
    val_batches = plan(val_frames, size, buckets, **budgets)
    weights = [cfg["task"]["loss_weights"][name] for name in ("energy", "forces")]
    settings = _settings(cfg)
    tx = optimizer(**settings["optimizer"])
    step = make_step(model, calibration, weights, tx, **settings["step"])
    predict = evaluator(model, calibration)
    # Seed/epoch identify the exact permutation. There is no stochastic model state.
    shuffle_seed = seed if data.get("shuffle", True) else None
    identity = dict(
        format=checkpoint.FORMAT, model=asdict(model), topology=topology,
        dataset_sha256=file_fingerprint(data["datapath"])[0]["sha256"], splits=splits, dtype=dtype,
        calibration=cal, weights=weights, settings=settings, seed=seed,
        sampler=dict(shuffle_seed=shuffle_seed, batch_size=size,
                     buckets=[asdict(b) for b in buckets], **budgets),
    )
    progress = dict(
        epoch=0, batch=0, step=0, lr=settings["lr"], best=None, bad_epochs=0,
        lr_best=None, lr_bad_epochs=0, stop_best=None, train_totals={}, bucket_usage={},
    )
    root = ensure_dir(cfg.get("run_path", "."))
    directory = ensure_dir(root / "checkpoints")
    best, last = directory / "best.npz", directory / "last.npz"
    resume = options.get("resume")
    prior = None
    if resume:
        path = checkpoint.resolve(resume, name="last")
        saved = checkpoint.metadata(path)
        for key, value in identity.items():
            if saved[key] != value:
                raise ValueError(f"Cannot resume JAX checkpoint: {key} changed")
        params, ema, state = checkpoint.restore(path, model, dtype, tx)
        progress = saved["progress"]
        prior = path.with_name("best.npz")
    else:
        params = model.initialize(seed, dtype)
        ema, state = params, tx.init(params)

    info = dict(
        **identity, progress=progress, statistics=stats, backend="jax", commit=git_revision(),
        units={"energy": "eV", "forces": "eV/angstrom"}, jax_version=jax.__version__,
        optax_version=optax.__version__, device=str(jax.config.jax_default_device), fallback=None,
        best_model_path=str(best), last_model_path=str(last),
    )
    max_epochs = trainer.get("max_epochs", 1)
    max_steps = trainer.get("max_steps", -1)
    if progress["epoch"] >= max_epochs or 0 <= max_steps <= progress["step"]:
        raise ValueError("Increase trainer.max_epochs or trainer.max_steps to run additional steps")
    if prior is not None and progress["best"] is not None:
        if not prior.is_file():
            # The last checkpoint is sufficient to restore the full training state.
            info["fallback"] = "Prior best.npz unavailable. Selecting best among resumed epochs."
            progress["best"] = None
        elif prior.resolve() != best.resolve():
            shutil.copyfile(prior, best)
    OmegaConf.save(OmegaConf.create(cfg), root / "config.yaml")
    write_json(root / "split.json", splits)
    with (root / "train.log").open("a" if resume else "w", encoding="utf-8") as log:
        while progress["epoch"] < max_epochs:
            batches = plan(train_frames, size, buckets, seed=shuffle_seed, epoch=progress["epoch"], **budgets)
            totals = progress["train_totals"]
            for idx in range(progress["batch"], len(batches)):
                selected = [train_frames[i] for i in batches[idx]]
                progress["batch"] = idx + 1
                if not any(f.weight and w and key in f.targets for f in selected
                           for key, w in zip(("energy", "forces"), weights)):
                    continue
                batch = collate(selected, buckets, dtype)
                _count_usage(progress["bucket_usage"], batch)
                params, ema, state, loss, parts = step(
                    params, ema, state, batch, progress["lr"], progress["step"]
                )
                if not math.isfinite(float(loss)):
                    raise FloatingPointError("Non-finite JAX training loss")
                for key, value in jax.device_get(parts).items():
                    totals[key] = totals.get(key, 0) + value.item()
                progress["step"] += 1
                if progress["step"] == max_steps:
                    break
            if not totals:
                raise ValueError("No valid weighted energy or force labels in the training split")
            metrics = measure(predict, ema, val_frames, val_batches, buckets, dtype, weights)
            if "total_loss" not in metrics or not math.isfinite(metrics["total_loss"]):
                raise ValueError("Validation requires a finite loss on labeled data")
            complete = progress["batch"] == len(batches)
            row = dict(epoch=progress["epoch"], step=progress["step"], lr=progress["lr"],
                       train_total_loss=float(reduce_loss(totals, weights)), complete=complete,
                       val_total_loss=metrics["total_loss"], energy_count=totals["energy_count"],
                       forces_count=totals["forces_count"])
            print(json.dumps(row), file=log, flush=True)
            logging.getLogger(__name__).info(
                "JAX step %d, training loss %.6g, validation loss %.6g",
                row["step"], row["train_total_loss"], row["val_total_loss"],
            )
            is_best = progress["best"] is None
            if complete:
                progress.update(epoch=progress["epoch"] + 1, batch=0, train_totals={})
                is_best = _schedule(progress, settings, metrics["total_loss"])
            # A mid-epoch max_steps checkpoint must not advance the scheduler.
            if is_best:
                checkpoint.save(best, info, params, ema, state)
            checkpoint.save(last, info, params, ema, state)
            write_json(root / "metrics.json", metrics, atomic=True)
            write_json(root / "manifest.json", info, atomic=True)
            if progress["step"] == max_steps or (
                progress["bad_epochs"] and progress["bad_epochs"] >= settings["patience"]
            ):
                break
    return to_jsonable(dict(best_model_path=best, last_model_path=last, metrics=metrics, **progress))


def evaluate(cfg):
    path = checkpoint.resolve(cfg["model_path"])
    info = checkpoint.metadata(path)
    dtype, options = info["dtype"], cfg["evaluator"]
    root = ensure_dir(cfg.get("run_path", "."))
    with enable_x64(dtype == "float64"):
        model = PaiNN(**info["model"])
        params = checkpoint.restore(path, model, dtype)
        calibration = Calibration(**info["calibration"])
        frames, _ = read_frames(cfg["datapath"], **info["topology"])
        frames = frames["evaluation"]
        size = options.get("batch_size", 8)
        buckets = capacities(frames, size, cfg["jax"]["buckets"])
        batches = plan(frames, size, buckets)
        metrics = measure(
            evaluator(model, calibration), params, frames, batches, buckets, dtype, info["weights"],
            save_to=root / "results.npz" if options.get("save_data") else None,
        )
    write_json(root / "metrics.json", metrics)
    write_json(root / "evaluation.json", dict(
        backend="jax", checkpoint=path, format=info["format"], dtype=dtype,
        calibration=info["calibration"], dataset_sha256=file_fingerprint(cfg["datapath"])[0]["sha256"],
    ))
    return to_jsonable(metrics)
