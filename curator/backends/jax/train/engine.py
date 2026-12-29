"""Deterministic local JAX training, restart and independent evaluation."""

import json
import logging
import math
from dataclasses import asdict
import warnings
from time import perf_counter

import jax
import numpy as np
import optax
from omegaconf import OmegaConf

from curator.core.artifacts import ensure_dir, git_revision, to_jsonable, training_paths, write_json
from curator.core.bucketing import plan_report, utilization
from curator.core.training import TrainingState, Validation, decide, training_record
from curator.core.validation import summarize
from .. import checkpoint, models
from ..compilation_cache import cache_info
from ..data import capacities, datasets, plan, read_frames
from ..data.frames import PERIODIC_PACKING_VERSION
from ..models import finetune
from ..tasks import objectives, torchmetrics
from ..tasks.metrics import evaluator, measure_batches, reported_loss
from . import callbacks, loggers, optim, pipeline
from .precision import LossScale
from .updates import make_update


def _count_usage(usage, batch):
    """Track actual occupancy of every static training shape across restarts."""
    masks = [batch[key] for key in ("graph_mask", "node_mask", "edge_mask")]
    key = "x".join(str(len(mask)) for mask in masks)
    counts = usage.setdefault(key, dict(steps=0, graphs=0, atoms=0, edges=0))
    counts["steps"] += 1
    for name, mask in zip(("graphs", "atoms", "edges"), masks):
        counts[name] += int(mask.sum())


def _record_precision(progress, domains, dtype, *, resuming, streams=None):
    """Record runtime policy without changing JAX settings or checkpoint identity."""
    precision = jax.config.jax_default_matmul_precision
    previous = progress.get("jax_default_matmul_precision")
    progress["jax_default_matmul_precision"] = precision
    mixed = {name: stream.teacher.mixed_teacher_dtype for name, stream in (streams or {}).items()
             if stream.teacher and stream.teacher.mixed_teacher_dtype}
    if dtype != "float32" and not mixed:
        return
    changes = []
    if mixed:
        if progress.get("teacher_geometry") != mixed:
            changes.append("mixed-precision geometry packed in the teacher dtype")
        progress["teacher_geometry"] = mixed
    if previous != precision:
        changes.append(f"jax_default_matmul_precision={precision!r} (previously {previous!r})")
    frames = (frame for name, domain in domains.items() if dtype == "float32" or name in mixed
              for split in (domain.train, domain.validation) for frame in split)
    if any(frame.pbc.any() for frame in frames):
        if progress.get("periodic_packing") != PERIODIC_PACKING_VERSION:
            changes.append(f"FP32 periodic packing v{PERIODIC_PACKING_VERSION}")
        progress["periodic_packing"] = PERIODIC_PACKING_VERSION
    if resuming and changes:
        warnings.warn(
            f"Resuming with {', '.join(changes)}. FP32 results may differ from an uninterrupted run.",
            RuntimeWarning, stacklevel=2,
        )


def _accumulate(totals, parts):
    for key, value in parts.items():
        # Per-species losses carry a vector of sums and counts through restart.
        totals[key] = (np.asarray(totals.get(key, 0)) + value).tolist()


def _validate(predict, ema, streams, targets, weights, step, metric_specs):
    results, totals, scalars, physical = {}, {}, {}, {}
    active = {t.name: weights[t.name] for t in targets}
    for i, (name, stream) in enumerate(streams.items()):
        physical[name] = {}
        results[name], parts = measure_batches(
            predict, ema, stream.validation(targets, step), targets, weights, torchmetrics=metric_specs,
            physical_totals=physical[name],
        )
        _accumulate(totals, parts)
        suffix = f"/dataloader_idx_{i}" if len(streams) > 1 else ""
        for key, value in loggers.validation_scalars(results[name], parts, active).items():
            scalars[key + suffix] = value
    if len(results) == 1:
        result = pipeline.by_domain(results)
    else:
        if not any(w and np.any(totals[k + "_count"]) for k, w in active.items()):
            raise ValueError("Validation requires labeled data")
        result = dict(domains=results, total_loss=reported_loss(totals, active),
                      num_structures=sum(d["num_structures"] for d in results.values()))
    if "total_loss" not in result or not math.isfinite(result["total_loss"]):
        raise ValueError("Validation requires a finite loss on labeled data")
    scalars["val_total_loss"] = result["total_loss"]
    scalars.update(summarize(physical))
    return result, scalars


def train(cfg, *, devices=1):
    with models.enable_x64(cfg["jax"]["dtype"] == "float64"):
        return _train(cfg, devices)


def _train(cfg, devices):
    seed, dtype = cfg.get("seed", 3407), cfg["jax"]["dtype"]
    resume = cfg["jax"].get("resume")
    path = checkpoint.resolve(resume, name="last") if resume else None
    saved = checkpoint.metadata(path) if resume else None
    if saved:
        callbacks.restore_reporting(cfg, saved)
    targets, weights = objectives.from_config(cfg)
    metric_specs = torchmetrics.from_config(cfg)
    domains, streams = pipeline.prepare(cfg, seed, targets)
    model, spec, calibration, initial = models.transfer(
        cfg, domains, pipeline.calibration(domains), seed, dtype, saved=saved,
    )
    for t in targets:
        if weights[t.name] and not t.is_penalty and not t.label.startswith("teacher_"):
            if not any(t.label in f.targets for d in domains.values() for f in d.train):
                logging.getLogger(__name__).warning("No training labels for %s. Its loss will be zero.", t.label)
    validation = tuple(t for t in targets if not t.only_train)
    policies = callbacks.resolve(cfg["trainer"])
    settings = callbacks.settings(cfg, policies)
    policy = callbacks.policy(settings)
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
        if "batches" not in progress:
            progress["batches"] = pipeline.legacy_batch_count(streams, progress)
        prior = path.with_name("best.npz")
    else:
        params = model.initialize(seed, dtype) if initial is None else initial
        ema, state = params, tx.init(params)
        progress = dict(
            epoch=0, batch=0, batches=0, step=0, lr=optim.schedule_lr(settings["lr"], groups),
            **asdict(TrainingState()), lr_best=None, lr_bad_epochs=0,
            train_totals={}, bucket_usage={},
        )
    del initial
    scale = None
    if settings["step"].get("compute_dtype") == "float16":
        scale = LossScale.restore(progress) if resume else LossScale.create()
        progress.setdefault("overflow_windows", 0)
    _record_precision(progress, domains, dtype, resuming=bool(resume), streams=streams)
    info = dict(
        **identity, pretrained_model=(saved.get("pretrained_model", False) if saved else
                                      (cfg.get("model_path") or {}).get("mode") == "model"),
        compilation_cache=cache_info(),
        progress=progress, statistics=field("statistics"), backend="jax", commit=git_revision(),
        units={"energy": "eV", "forces": "eV/Angstrom", "stress": "eV/Angstrom^3", "virial": "eV"},
        jax_version=jax.__version__, optax_version=optax.__version__,
        device=str(jax.config.jax_default_device), fallback=None,
        best_model_path=None, last_model_path=str(last),
    )
    if any(s.bucket_plans for s in streams.values()):
        info["bucketing"] = plan_report({k: (s.bucket_plans, s.seed) for k, s in streams.items()})
    max_epochs = cfg["trainer"].get("max_epochs", 1)
    max_steps = cfg["trainer"].get("max_steps", -1)
    if progress["epoch"] >= max_epochs or 0 <= max_steps <= progress["step"]:
        raise ValueError("Increase trainer.max_epochs or trainer.max_steps to run additional steps")
    if prior is not None and progress["best"] is not None:
        if not checkpoint.carry_best(prior, best, identity, progress):
            info["fallback"] = "Prior best.npz unavailable. Selecting best among resumed epochs."
            progress["best"] = None
            progress["best_validation"] = None
    control = TrainingState(
        last_validation=progress.get("last_validation", progress["epoch"]),
        best=progress["best"], best_validation=progress.get("best_validation"),
        stop_best=progress.get("stop_best"), bad_epochs=progress["bad_epochs"],
    )
    OmegaConf.save(OmegaConf.create(cfg), root / "config.yaml")
    write_json(root / "split.json", identity["splits"])
    width = settings["devices"] * settings["accumulation"]
    interval = cfg["trainer"].get("log_every_n_steps", 10)
    lr_monitor = policies.get("LearningRateMonitor")
    lr_interval = (lr_monitor.get("logging_interval") or "epoch") if lr_monitor else None
    with (
        loggers.lightning_logger(cfg, root, spec.get("name", "painn"), seed) as logger,
        (root / "train.log").open("a" if resume else "w", encoding="utf-8") as log,
    ):
        info["reporting"] = dict(logger=type(logger).__name__ if logger else None, torchmetrics=bool(metric_specs))
        epoch_times = []
        while progress["epoch"] < max_epochs:
            started = perf_counter()
            totals = progress["train_totals"]
            for stop, complete, batches in pipeline.epoch_windows(streams, progress, width, targets):
                if progress.get("batches") is not None:
                    progress["batches"] += stop - progress["batch"]
                progress["batch"] = stop
                rate = progress["lr"] * min(1., (progress["step"] + 1) / max(1, settings["warmup_steps"]))
                scale_args = {} if scale is None else {"scale": scale}
                params, ema, state, loss, parts, used = update(
                    params, ema, state, batches, rate, progress["step"], **scale_args
                )
                # Count even fully masked windows. They still use compiled shapes.
                for batch in batches:
                    _count_usage(progress["bucket_usage"], batch)
                used, loss, parts = jax.device_get((used, loss, parts))
                overflow = parts.pop("overflow", False)
                if parts.pop("nonfinite", False) and not overflow:
                    raise FloatingPointError("Non-finite JAX mixed precision loss or gradient")
                if scale is not None:
                    scale = parts.pop("loss_scale")
                    progress["loss_scale"] = dict(value=float(scale.value), good_steps=int(scale.good_steps))
                    if overflow:
                        progress["overflow_windows"] += 1
                        # The forward loss is valid even when the scaled
                        # gradients overflow for every window of a short epoch.
                        _accumulate(totals, parts)
                        continue
                if not used:
                    continue
                if not math.isfinite(loss):
                    raise FloatingPointError("Non-finite JAX training loss")
                _accumulate(totals, parts)
                progress["step"] += 1
                callbacks.step_scheduler(progress, settings, {}, interval="step")
                if logger and progress["step"] % interval == 0:
                    values = dict(epoch=progress["epoch"], train_total_loss_step=float(loss))
                    if lr_interval == "step":
                        values["lr"] = rate
                    logger.log_metrics(values, step=progress["step"])
                if progress["step"] == max_steps:
                    break
            if not totals:
                raise ValueError("No valid weighted labels in the training split")
            metrics, scalars = _validate(predict, ema, streams, validation, weights, progress["step"], metric_specs)
            event = Validation(
                sequence=control.last_validation + 1, epoch=progress["epoch"] + 1,
                batches=progress.get("batches"), updates=progress["step"], global_step=progress["step"],
                metrics=scalars.copy(), eligible=complete,
            )
            control, decision = decide(policy, control, event)
            progress.update(asdict(control))
            row = dict(epoch=progress["epoch"], step=progress["step"], lr=rate, complete=complete,
                       train_total_loss=reported_loss(totals, weights),
                       val_total_loss=metrics["total_loss"],
                       **{k: int(np.sum(v)) for k, v in totals.items() if k.endswith("_count")})
            if scale is not None:
                row.update(loss_scale=float(scale.value), overflow_windows=progress["overflow_windows"])
            scalars.update(epoch=row["epoch"], train_total_loss=row["train_total_loss"])
            scalars.update(loggers.loss_scalars("train", totals, weights))
            if logger:
                if lr_interval == "epoch":
                    scalars["lr"] = rate
                logger.log_metrics(scalars.copy(), step=row["step"])
                logger.save()
            print(json.dumps(row), file=log, flush=True)
            logging.getLogger(__name__).info(
                "JAX step %d, training loss %.6g, validation loss %.6g",
                row["step"], row["train_total_loss"], row["val_total_loss"],
            )
            if complete:
                progress.update(epoch=progress["epoch"] + 1, batch=0, train_totals={})
                callbacks.step_scheduler(progress, settings, scalars)
            info["best_model_path"] = str(best) if control.best is not None else None
            info["bucket_utilization"] = utilization(progress["bucket_usage"])
            if decision.save_best:
                checkpoint.save(best, info, params, ema, state)
            checkpoint.save(last, info, params, ema, state)
            write_json(root / "metrics.json", metrics, atomic=True)
            record = training_record(
                "jax", policy, control, event, status="running", reporting=info["reporting"],
                properties={target.name: target.prediction for target in validation},
                domains={name: domain.weight for name, domain in domains.items()},
                artifacts=training_paths(root, best=info["best_model_path"], last=last,
                                         training_log="train.log", metrics_json="metrics.json",
                                         log_dir=getattr(logger, "log_dir", None)),
            )
            write_json(root / "manifest.json", dict(info, training=record), atomic=True)
            epoch_times.append(perf_counter() - started)
            if progress["step"] == max_steps or decision.should_stop:
                break
    record["status"] = "completed"
    info["epoch_seconds"] = epoch_times
    write_json(root / "manifest.json", dict(info, training=record), atomic=True)
    return to_jsonable(dict(best_model_path=info["best_model_path"], last_model_path=last,
                            metrics=metrics, training=record, **progress))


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
    backend = (cfg.get("wrapper") or {}).get("backend")
    model, params, calibration, info = models.load_model(path, backend=backend)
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
        compilation_cache=cache_info(),
        properties=[t.prediction for t in targets], calibration=info["calibration"],
        dataset_sha256=datasets.dataset_sha256(cfg["datapath"]),
    ))
    return to_jsonable(metrics)
