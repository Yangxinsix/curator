"""JAX policies for the subset of trainer callbacks that work without Lightning."""

import math
from pathlib import Path


_SUPPORTED = {
    "EarlyStopping": {"monitor", "mode", "patience", "min_delta"},
    "ModelCheckpoint": {"monitor", "mode", "save_top_k", "dirpath", "filename"},
    "LearningRateMonitor": {"logging_interval"},
    "ExponentialMovingAverage": {"decay", "use_num_updates"},
}
_DEFAULT = "val_total_loss"


def resolve(trainer):
    """Read callback specs without constructing a Trainer or importing Torch."""
    entries = trainer.get("callbacks") or []
    if not isinstance(entries, (list, tuple, dict)):
        raise ValueError("JAX trainer.callbacks must be a list or mapping of callback configurations")
    result = {}
    for entry in entries.values() if isinstance(entries, dict) else entries:
        if not entry:
            continue
        if not isinstance(entry, dict):
            raise ValueError("JAX trainer.callbacks entries require a _target_")
        target = str(entry.get("_target_", ""))
        namespace, _, name = target.rpartition(".")
        allowed = ("curator.train",) if name == "ExponentialMovingAverage" else (
            "pytorch_lightning.callbacks", "lightning.pytorch.callbacks",
        )
        if namespace not in allowed or name not in _SUPPORTED:
            raise ValueError(f"JAX trainer.callbacks does not support {target!r}")
        if name in result:
            raise ValueError(f"Duplicate JAX trainer.callbacks entry {name}")
        extra = set(entry) - _SUPPORTED[name] - {"_target_"}
        if extra:
            raise ValueError(f"Unsupported JAX {name} options: {sorted(extra)}")
        if entry.get("mode", "min") not in ("min", "max") or not entry.get("monitor", _DEFAULT):
            raise ValueError(f"JAX {name} requires a monitor and mode min or max")
        patience = entry.get("patience", 0)
        if type(patience) is not int or patience < 0 or not math.isfinite(entry.get("min_delta", 0.)):
            raise ValueError("EarlyStopping needs nonnegative integer patience and finite min_delta")
        if entry.get("save_top_k", 1) != 1:
            raise ValueError("JAX ModelCheckpoint requires save_top_k=1 (best.npz and last.npz)")
        # The default Torch preset contains both fields. JAX uses a fixed NPZ
        # layout so that a run directory alone is sufficient for resume.
        if entry.get("dirpath") and Path(entry["dirpath"]) != Path(trainer.get("default_root_dir", ".")) / "model_path":
            raise ValueError("Set run_path to move JAX checkpoints, not ModelCheckpoint.dirpath")
        if entry.get("filename") not in (None, "best_model_{epoch}_{step}_{val_total_loss:.2f}"):
            raise ValueError("JAX ModelCheckpoint.filename is fixed to best.npz and last.npz")
        if entry.get("logging_interval") not in (None, "step", "epoch"):
            raise ValueError("LearningRateMonitor.logging_interval must be step or epoch")
        result[name] = entry
    return result


def settings(cfg, callbacks):
    """Keep the v2 checkpoint identity for the original default policies."""
    task, trainer = cfg["task"], cfg["trainer"]
    opt = task.get("optimizer") or {}
    ema = callbacks.get("ExponentialMovingAverage", {})
    decay = ema.get("decay", 0.995 if ema or "callbacks" not in trainer else 0.)
    stop = callbacks.get("EarlyStopping", {})
    scheduler = task.get("scheduler") or {}
    options = {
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
        "min_delta": abs(stop.get("min_delta", 0.)),
        "lr_patience": scheduler.get("patience", 50),
        "lr_factor": scheduler.get("factor", .5),
        "lr_threshold": scheduler.get("threshold", 1e-4),
        "min_lr": scheduler.get("min_lr", 0.),
    }
    if "callbacks" in trainer and not stop:
        options["patience"] = None
    if "scheduler" in task and task["scheduler"] is None:
        options["lr_patience"] = None
    for key, policy in (("stop", stop), ("best", callbacks.get("ModelCheckpoint", {}))):
        if policy.get("monitor", _DEFAULT) != _DEFAULT or policy.get("mode", "min") != "min":
            options[key] = dict(monitor=policy.get("monitor", _DEFAULT), mode=policy.get("mode", "min"))
    if cfg["jax"].get("torchmetrics") and ("stop" in options or "best" in options):
        # Changing the definition of a monitored metric invalidates saved scores.
        outputs = task.get("outputs") or []
        entries = outputs.values() if isinstance(outputs, dict) else outputs
        options["metrics"] = [out.get("metrics") for out in entries if isinstance(out, dict)]
    return options


def _improved(metrics, policy, best, delta=0.):
    name = policy.get("monitor", _DEFAULT)
    if name not in metrics or not math.isfinite(metrics[name]):
        raise ValueError(f"JAX callback monitor {name!r} is missing or non-finite. Available: {sorted(metrics)}")
    value = metrics[name]
    gain = 0 if best is None else (best - value if policy.get("mode", "min") == "min" else value - best)
    return best is None or gain > delta, value


def advance(progress, settings, metrics):
    """Advance callback state only at completed epoch boundaries."""
    improved, value = _improved(metrics, settings.get("best", {}), progress["best"])
    if improved:
        progress["best"] = value
    if settings["patience"] is not None:
        better, score = _improved(metrics, settings.get("stop", {}), progress["stop_best"], settings["min_delta"])
        if better:
            progress.update(bad_epochs=0, stop_best=score)
        else:
            progress["bad_epochs"] += 1
    value = metrics[_DEFAULT]
    if settings["gamma"] is not None:
        progress["lr"] *= settings["gamma"]
    elif settings["lr_patience"] is None:
        return improved
    elif progress["lr_best"] is None or value < progress["lr_best"] * (1 - settings["lr_threshold"]):
        progress.update(lr_best=value, lr_bad_epochs=0)
    else:
        progress["lr_bad_epochs"] += 1
        if progress["lr_bad_epochs"] > settings["lr_patience"]:
            new_lr = max(settings["min_lr"], progress["lr"] * settings["lr_factor"])
            if progress["lr"] - new_lr > 1.0e-8:
                progress["lr"] = new_lr
            progress["lr_bad_epochs"] = 0
    return improved
