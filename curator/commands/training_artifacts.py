"""Reproducible input and result metadata for the Torch CLI."""
from dataclasses import replace
from itertools import pairwise
from math import isfinite
from pathlib import Path

from omegaconf import OmegaConf

from curator.core.artifacts import git_revision, training_paths, write_json
from curator.core.bucketing import plan_report, utilization
from curator.core.index import file_fingerprint, fingerprint
from curator.core.training import Monitor, Validation, training_record


def _inputs(dm):
    paths = {}
    splits = {}
    for name, field in (("train", "train"), ("validation", "val"), ("test", "test")):
        ids = getattr(dm, field + "_idx", None)
        if ids is not None:
            splits[name] = [int(i) for i in ids]
        source = getattr(dm, field + "_path", None)
        if source is not None:
            paths[name] = source
    if getattr(dm, "datapath", None) is not None:
        paths["all"] = dm.datapath
    fingerprints = {}
    for name, source in paths.items():
        try:
            fingerprints[name] = file_fingerprint(source, allow_slice=getattr(dm, "data_type", "") == "Ase")
        except (OSError, ValueError, TypeError) as exc:
            # In-memory datasets and remote streams have no local file digest.
            fingerprints[name] = {"unavailable": str(exc)}
    stats = getattr(dm, "_stats", None)
    summary = None
    if stats is not None:
        summary = {k: v for k, v in stats.to_dict().items() if k != "fits"}
    train = getattr(dm, "train_dataset", None)
    return dict(splits=splits, sources=fingerprints, statistics=summary,
                train_frames=len(train) if train is not None else None)


def training_inputs(dm):
    if hasattr(dm, "domain_modules"):
        return {name: _inputs(child) for name, child in dm.domain_modules.items()}
    return _inputs(dm)


def bucket_report(dm):
    modules = getattr(dm, "domain_modules", {"default": dm})
    plans = {name: (module.bucket_plans, module.bucket_seed if module.shuffle else None)
             for name, module in modules.items() if getattr(module, "bucket_plans", None)}
    return plan_report(plans) if plans else None


def source_identity(record):
    """Use content and frame selections to compare inputs across run directories."""
    return {
        key: [(file["sha256"], file.get("slice")) for file in files]
        for key, files in record["sources"].items() if isinstance(files, list)
    }


def resume_identity(config, dm, inputs):
    """Keep compact, relocatable checks in a Lightning checkpoint."""
    modules = getattr(dm, "domain_modules", {"default": dm})
    data, samplers = {}, {}
    for name, module in modules.items():
        record = inputs[name] if hasattr(dm, "domain_modules") else inputs
        sources = source_identity(record)
        data[name] = dict(sources=sources, splits=record["splits"], dtype=str(getattr(module, "default_dtype", None)))
        samplers[name] = {key: getattr(module, key, None) for key in (
            "batch_size", "val_batch_size", "shuffle", "bucket_seed", "bucket_width", "bucket_by_pbc",
            "max_atoms_per_batch", "max_edges_per_batch", "max_neighbors", "cutoff",
        )}
        buckets = getattr(module, "_buckets", None)
        if OmegaConf.is_config(buckets):
            buckets = OmegaConf.to_container(buckets, resolve=True)
        samplers[name]["buckets"] = buckets
        if getattr(module, "bucket_plans", None):
            samplers[name]["bucketing"] = {
                key: value.identity() for key, value in module.bucket_plans.items() if key != "test"
            }
    task = OmegaConf.to_container(config.task, resolve=True)
    train = OmegaConf.to_container(config.trainer, resolve=True)
    ema = [entry for entry in train.get("callbacks") or []
           if entry and entry.get("_target_") == "curator.train.ExponentialMovingAverage"]
    schedules = [entry for entry in train.get("callbacks") or []
                 if entry and entry.get("_target_", "").endswith(".DistillLossWeightSchedule")]
    objective = dict(outputs=task.get("outputs"), normalize=task.get("normalize_domain_loss"),
                     per_atom=task.get("energy_per_atom_loss"), loss_weights=task.get("loss_weights"),
                     weights=dict(getattr(dm, "domain_weights", {})))
    if schedules:
        objective["distill_schedules"] = schedules
    optimizer = {key: task.get(key) for key in (
        "optimizer", "optimizer_groups", "scheduler", "scheduler_monitor", "warmup_steps",
    )}
    optimizer.update({key: train.get(key) for key in (
        "gradient_clip_val", "gradient_clip_algorithm", "precision",
    )})
    return {
        "dataset": fingerprint(data),
        "sampler": fingerprint(dict(order=list(modules), domains=samplers, seed=config.get("seed"),
                                    devices=train.get("devices", 1), nodes=train.get("num_nodes", 1),
                                    accumulation=train.get("accumulate_grad_batches", 1))),
        "validation schedule": fingerprint({key: train.get(key) for key in (
            "val_check_interval", "check_val_every_n_epoch", "limit_train_batches", "limit_val_batches",
        )}),
        "model": fingerprint(dict(model=OmegaConf.to_container(config.model, resolve=True),
                                  finetune=config.get("finetune"))),
        "objective": fingerprint(objective),
        "optimizer": fingerprint(dict(optimizer, ema=ema)),
    }


def _lightning_record(run, dm, trainer, management, best, last):
    domains = {"default": 1.}
    if hasattr(dm, "domain_modules"):
        domains = {name: dm.domain_weights.get(name, 1.) for name in dm.domain_modules}
    outputs = trainer.lightning_module.outputs
    event = management.event
    if event is None or event.batches != management.batches or event.global_step != trainer.global_step:
        # A step limit can end fitting without a validation at the final weights.
        event = Validation(management.state.last_validation, trainer.current_epoch, management.batches,
                           management.updates, trainer.global_step, {}, eligible=False)
    policy, state = management.policy, management.state
    checkpoint = trainer.checkpoint_callback
    if policy.checkpoint is None and checkpoint and checkpoint.monitor:
        # Custom Lightning checkpoint policies own their ranking, including top-k.
        policy = replace(policy, checkpoint=Monitor(checkpoint.monitor, checkpoint.mode))
        score = checkpoint.best_model_score
        state = replace(state, best=float(score) if score is not None and isfinite(score) else None)
    logger = trainer.logger
    return training_record(
        "lightning", policy, state, event, domains=domains,
        properties={out.name: out.prediction_property for out in outputs},
        reporting=dict(logger=type(logger).__name__ if logger else None,
                       torchmetrics=any(bool(out.metrics) for out in outputs)),
        resumable=management.resumable and not getattr(checkpoint, "save_weights_only", False),
        artifacts=training_paths(run, training_log="training.log", best=best, last=last,
                                 log_dir=getattr(logger, "log_dir", None)),
    )


def save_training_manifest(config, dm, model, *, trainer=None, best_path=None,
                           management=None, training=None, inputs=None):
    """Write once on rank zero, after restoring the actual model and fitting."""
    if trainer is not None and not trainer.is_global_zero:
        return
    import torch

    run = Path(config.run_path)
    data = inputs if inputs is not None else training_inputs(dm)
    if not hasattr(dm, "domain_modules") and data["splits"]:
        path = run / "split.json"
        original = getattr(dm, "split_file", None)
        if original is None or Path(original).resolve() != path.resolve():
            write_json(path, data["splits"], atomic=True)
    last_path = None
    if trainer is not None and trainer.checkpoint_callback is not None:
        best_path = trainer.checkpoint_callback.best_model_path or None
        last_path = trainer.checkpoint_callback.last_model_path or None
    if management is not None:
        training = _lightning_record(run, dm, trainer, management, best_path, last_path)
    extra = {}
    if management is not None:
        extra["epoch_seconds"] = [b - a for a, b in pairwise(management.epoch_times)]
    if report := bucket_report(dm):
        extra["bucketing"] = report
    if management is not None and management.bucket_usage:
        usage = management.bucket_counts()
        extra["bucket_usage"] = usage
        scope = "rank_zero" if trainer.world_size > 1 else "training"
        extra["bucket_utilization"] = dict(scope=scope, **utilization(usage))
    calibration = {
        name: dict(scale=module.scale_by, shift=module.shift_by)
        for name, module in model.named_modules()
        if type(module).__name__ == "GlobalRescaleShift"
    }
    path = run / "training.log"
    reasons = []
    if path.is_file():
        with path.open(encoding="utf-8", errors="replace") as stream:
            reasons = list(dict.fromkeys(line.strip() for line in stream if "falling back" in line.lower()))
    write_json(run / "manifest.json", {
        **extra,
        "backend": "torch", "torch_version": str(torch.__version__), "commit": git_revision(),
        "config": "config.yaml", "seed": config.get("seed"),
        "dtype": str(next(model.parameters(), torch.empty(0)).dtype),
        "precision": str(trainer.precision) if trainer is not None else None,
        "units": {"energy": "eV", "forces": "eV/angstrom", "stress": "eV/angstrom^3"},
        "energy_derivative_scaling_version": getattr(model, "energy_derivative_scaling_version", None),
        "calibration": calibration, "data": data, "fallback": reasons,
        "global_step": int(trainer.global_step) if trainer is not None else None,
        "best_model_path": str(Path(best_path).resolve()) if best_path else None,
        "last_model_path": str(Path(last_path).resolve()) if last_path else None,
        "training": training,
    }, atomic=True)
