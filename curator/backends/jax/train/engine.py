"""Deterministic local JAX training, restart and independent evaluation."""

import json
import logging
import math
import shutil
from dataclasses import asdict

import jax
import numpy as np
import optax
from omegaconf import OmegaConf

from curator.core.artifacts import ensure_dir, git_revision, to_jsonable, write_json
from .. import checkpoint, models
from ..data import datasets
from ..models import finetune
from ..tasks import objectives
from . import optim, pipeline
from ..data import capacities, plan, read_frames
from ..tasks.metrics import evaluator, measure_batches
from .updates import make_update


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
        "amsgrad": opt.get("amsgrad", False),
        "optimizer_groups": task.get("optimizer_groups"),
        "devices": trainer.get("devices", 1),
        "accumulation": trainer.get("accumulate_grad_batches", 1),
        "warmup_steps": task.get("warmup_steps", 0),
        "gamma": scheduler.get("gamma") if scheduler.get("_target_", "").endswith("ExponentialLR") else None,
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
    if settings["gamma"] is not None:
        progress["lr"] *= settings["gamma"]
    elif progress["lr_best"] is None or value < progress["lr_best"] * (1 - settings["lr_threshold"]):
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


def _accumulate(totals, parts):
    for key, value in parts.items():
        # Per-species losses carry a vector of sums and counts through restart.
        totals[key] = (np.asarray(totals.get(key, 0)) + value).tolist()


def _validate(predict, ema, streams, targets, weights, step):
    results, totals = {}, {}
    for name, stream in streams.items():
        results[name], parts = measure_batches(
            predict, ema, stream.validation(targets, step), targets, weights,
        )
        _accumulate(totals, parts)
    if len(results) == 1:
        result = pipeline.by_domain(results)
    else:
        active = {t.name: weights[t.name] for t in targets}
        if not any(w and np.any(totals[k + "_count"]) for k, w in active.items()):
            raise ValueError("Validation requires labeled data")
        result = dict(domains=results, total_loss=float(objectives.reduce_loss(totals, active)),
                      num_structures=sum(d["num_structures"] for d in results.values()))
    if "total_loss" not in result or not math.isfinite(result["total_loss"]):
        raise ValueError("Validation requires a finite loss on labeled data")
    return result


def train(cfg, *, devices=1):
    with models.enable_x64(cfg["jax"]["dtype"] == "float64"):
        return _train(cfg, devices)


def _train(cfg, devices):
    seed, dtype = cfg.get("seed", 3407), cfg["jax"]["dtype"]
    resume = cfg["jax"].get("resume")
    path = checkpoint.resolve(resume, name="last") if resume else None
    saved = checkpoint.metadata(path) if resume else None
    targets, weights = objectives.from_config(cfg)
    domains, streams = pipeline.prepare(cfg, seed, targets)
    model, spec, calibration, initial = models.transfer(
        cfg, domains, pipeline.calibration(domains), seed, dtype, saved=saved,
    )
    for t in targets:
        if weights[t.name] and not t.is_penalty and not t.label.startswith("teacher_"):
            if not any(t.label in f.targets for d in domains.values() for f in d.train):
                logging.getLogger(__name__).warning("No training labels for %s. Its loss will be zero.", t.label)
    validation = tuple(t for t in targets if not t.only_train)
    settings = _settings(cfg)
    groups = settings["optimizer_groups"]
    tx = optim.optimizer(
        **settings["optimizer"], amsgrad=settings["amsgrad"], lr=settings["lr"], optimizer_groups=groups,
        parameter_groups=finetune.parameter_groups(model), trainable=finetune.trainable_mask(model),
    )
    update = make_update(model, calibration, weights, tx, targets=targets, devices=devices, **settings["step"])
    predict = evaluator(model, calibration, targets=validation)

    def field(key):
        return pipeline.by_domain({name: getattr(d, key) for name, d in domains.items()})

    identity = dict(
        format=checkpoint.FORMAT, model=spec, topology=field("topology"),
        dataset_sha256=field("dataset_sha256"), splits=field("splits"), dtype=dtype,
        calibration=asdict(calibration), weights=weights, targets=[asdict(t) for t in targets],
        settings=settings, seed=seed, sampler=pipeline.by_domain({k: v.identity() for k, v in streams.items()}),
    )
    root = ensure_dir(cfg.get("run_path", "."))
    directory = ensure_dir(root / "checkpoints")
    best, last = directory / "best.npz", directory / "last.npz"
    prior = None
    if resume:
        checkpoint.verify_resume(saved, identity)
        params, ema, state = checkpoint.restore(path, model, dtype, tx)
        progress = saved["progress"]
        prior = path.with_name("best.npz")
    else:
        params = model.initialize(seed, dtype) if initial is None else initial
        ema, state = params, tx.init(params)
        progress = dict(
            epoch=0, batch=0, step=0, lr=optim.schedule_lr(settings["lr"], groups),
            best=None, bad_epochs=0, lr_best=None, lr_bad_epochs=0, stop_best=None,
            train_totals={}, bucket_usage={},
        )
    del initial
    info = dict(
        **identity, pretrained_model=(saved.get("pretrained_model", False) if saved else
                                      (cfg.get("model_path") or {}).get("mode") == "model"),
        progress=progress, statistics=field("statistics"), backend="jax", commit=git_revision(),
        units={"energy": "eV", "forces": "eV/Angstrom", "stress": "eV/Angstrom^3", "virial": "eV"},
        jax_version=jax.__version__, optax_version=optax.__version__,
        device=str(jax.config.jax_default_device), fallback=None,
        best_model_path=str(best), last_model_path=str(last),
    )
    max_epochs = cfg["trainer"].get("max_epochs", 1)
    max_steps = cfg["trainer"].get("max_steps", -1)
    if progress["epoch"] >= max_epochs or 0 <= max_steps <= progress["step"]:
        raise ValueError("Increase trainer.max_epochs or trainer.max_steps to run additional steps")
    if prior is not None and progress["best"] is not None:
        if not prior.is_file():
            info["fallback"] = "Prior best.npz unavailable. Selecting best among resumed epochs."
            progress["best"] = None
        elif prior.resolve() != best.resolve():
            shutil.copyfile(prior, best)
    OmegaConf.save(OmegaConf.create(cfg), root / "config.yaml")
    write_json(root / "split.json", identity["splits"])
    width = settings["devices"] * settings["accumulation"]
    with (root / "train.log").open("a" if resume else "w", encoding="utf-8") as log:
        while progress["epoch"] < max_epochs:
            totals = progress["train_totals"]
            for stop, complete, batches in pipeline.epoch_windows(streams, progress, width, targets):
                progress["batch"] = stop
                rate = progress["lr"] * min(1., (progress["step"] + 1) / max(1, settings["warmup_steps"]))
                params, ema, state, loss, parts, used = update(
                    params, ema, state, batches, rate, progress["step"]
                )
                if not bool(used):
                    continue
                if not math.isfinite(float(loss)):
                    raise FloatingPointError("Non-finite JAX training loss")
                for batch in batches:
                    _count_usage(progress["bucket_usage"], batch)
                _accumulate(totals, jax.device_get(parts))
                progress["step"] += 1
                if progress["step"] == max_steps:
                    break
            if not totals:
                raise ValueError("No valid weighted labels in the training split")
            metrics = _validate(predict, ema, streams, validation, weights, progress["step"])
            row = dict(epoch=progress["epoch"], step=progress["step"], lr=rate, complete=complete,
                       train_total_loss=float(objectives.reduce_loss(totals, weights)),
                       val_total_loss=metrics["total_loss"],
                       **{k: int(np.sum(v)) for k, v in totals.items() if k.endswith("_count")})
            print(json.dumps(row), file=log, flush=True)
            logging.getLogger(__name__).info(
                "JAX step %d, training loss %.6g, validation loss %.6g",
                row["step"], row["train_total_loss"], row["val_total_loss"],
            )
            is_best = progress["best"] is None
            if complete:
                progress.update(epoch=progress["epoch"] + 1, batch=0, train_totals={})
                is_best = _schedule(progress, settings, metrics["total_loss"])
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


def _evaluation_targets(info, properties):
    valid = {"energy", "forces", "atomic_energy", "stress", "virial"}
    if info["model"].get("name") == "qeq":
        valid.update(("atomic_charge", "residual_forces"))
    if properties and (not isinstance(properties, list) or not set(properties).issubset(valid)):
        raise ValueError(f"Choose jax.properties from {sorted(valid)}")
    weights = info["weights"]
    if isinstance(weights, list):
        weights = dict(zip(("energy", "forces"), weights))
    targets = [objectives.Target(**t) for t in info.get("targets", [])]
    selected = {t.prediction: t for t in targets if not t.only_train and t.prediction in valid
                and not t.label.startswith("teacher_")}
    names = properties or list(selected) or ["energy", "forces"]
    targets = tuple(selected.get(k, objectives.Target(k, per_atom=k == "energy")) for k in dict.fromkeys(names))
    return targets, {t.name: weights.get(t.name, 1.) for t in targets}


def evaluate(cfg):
    path = checkpoint.resolve(cfg["model_path"])
    model, params, calibration, info = models.load_model(path)
    dtype, options = info["dtype"], cfg["evaluator"]
    root = ensure_dir(cfg.get("run_path", "."))
    names = info["model"].get("domains", ["default"])
    domain = cfg["jax"].get("domain") or (names[0] if len(names) == 1 else None)
    if domain not in names:
        raise ValueError(f"Set jax.domain to one of {names}")
    topology = info["topology"] if len(names) == 1 else info["topology"][domain]
    targets, weights = _evaluation_targets(info, cfg["jax"].get("properties"))
    with models.enable_x64(dtype == "float64"):
        frames, _ = read_frames(cfg["datapath"], **topology, domain_id=names.index(domain))
        frames = frames["evaluation"]
        models.check_frames(info["model"], frames)
        size = options.get("batch_size", 8)
        buckets = capacities(frames, size, cfg["jax"]["buckets"])
        batches = (pipeline.collate([frames[i] for i in ids], buckets, dtype, targets)
                   for ids in plan(frames, size, buckets))
        metrics, _ = measure_batches(
            evaluator(model, calibration, targets=targets), params, batches, targets, weights,
            save_to=root / "results.npz" if options.get("save_data") else None,
        )
    write_json(root / "metrics.json", metrics)
    write_json(root / "evaluation.json", dict(
        backend="jax", checkpoint=path, format=info["format"], dtype=dtype, domain=domain,
        properties=[t.prediction for t in targets], calibration=info["calibration"],
        dataset_sha256=datasets.dataset_sha256(cfg["datapath"]),
    ))
    return to_jsonable(metrics)
