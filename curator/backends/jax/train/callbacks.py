"""JAX policies for the subset of trainer callbacks that work without Lightning."""

import math
from pathlib import Path

from curator.core.training import Monitor, Policy, TrainingState, Validation, decide
from ..tasks import torchmetrics


_SUPPORTED = {
    "EarlyStopping": {"monitor", "mode", "patience", "min_delta"},
    "ModelCheckpoint": {"monitor", "mode", "save_top_k", "save_last", "dirpath", "filename"},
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
        monitor = entry.get("monitor", _DEFAULT)
        if entry.get("mode", "min") not in ("min", "max") or not isinstance(monitor, str) or not monitor.strip():
            raise ValueError(f"JAX {name} requires a monitor and mode min or max")
        patience = entry.get("patience", 0)
        if type(patience) is not int or patience < 0 or not math.isfinite(entry.get("min_delta", 0.)):
            raise ValueError("EarlyStopping needs nonnegative integer patience and finite min_delta")
        if entry.get("save_top_k", 1) != 1:
            raise ValueError("JAX ModelCheckpoint requires save_top_k=1 (best.npz and last.npz)")
        if entry.get("save_last", True) is not True:
            raise ValueError("JAX ModelCheckpoint requires save_last=true for resume")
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


def projection_dtype(precision):
    """Keep validation and config inspection independent of JAX imports."""
    return {"bf16-mixed": "bfloat16", "bf16": "bfloat16", "16-mixed": "float16",
            "16": "float16"}.get(str(precision))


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
    compute_dtype = projection_dtype(trainer.get("precision"))
    if compute_dtype:
        # Only mixed runs add to the checkpoint identity. Existing full
        # precision checkpoints retain their original step settings.
        options["step"]["compute_dtype"] = compute_dtype
    # Epoch and eligible validation coincide in the JAX loop. Keep the old
    # settings for these schedules so existing checkpoints can still resume.
    if task.get("scheduler_interval") == "step":
        options["scheduler_interval"] = "step"
    if "callbacks" in trainer and not stop:
        options["patience"] = None
    if options["patience"] is not None and trainer.get("min_epochs"):
        options["min_epochs"] = trainer["min_epochs"]
    if "scheduler" in task and task["scheduler"] is None:
        options["lr_patience"] = None
    default = cfg.get("monitor", _DEFAULT)
    for key, policy in (("stop", stop), ("best", callbacks.get("ModelCheckpoint", {}))):
        if policy.get("monitor", default) != _DEFAULT or policy.get("mode", "min") != "min":
            options[key] = dict(monitor=policy.get("monitor", default), mode=policy.get("mode", "min"))
    if options["lr_patience"] is not None and options["gamma"] is None:
        monitor = task.get("scheduler_monitor", default)
        if monitor != _DEFAULT:
            options["scheduler_monitor"] = monitor
    monitors = [options[key]["monitor"] for key in ("stop", "best") if key in options]
    if "scheduler_monitor" in options:
        monitors.append(options["scheduler_monitor"])
    # Physical scores use native component sums regardless of logger settings.
    configured = any(not (m.endswith("_global") or "/domain/" in m) for m in monitors)
    if configured and (cfg["jax"].get("torchmetrics") is True or torchmetrics.enabled(cfg)):
        # Changing the definition of a monitored metric invalidates saved scores.
        outputs = task.get("outputs") or []
        entries = outputs.values() if isinstance(outputs, dict) else outputs
        options["metrics"] = [out.get("metrics") for out in entries if isinstance(out, dict)]
    return options


def policy(settings):
    def monitor(key):
        spec = settings.get(key, {})
        return Monitor(spec.get("monitor", _DEFAULT), spec.get("mode", "min"))

    return Policy(
        checkpoint=monitor("best"),
        early_stopping=monitor("stop") if settings["patience"] is not None else None,
        patience=settings["patience"] or 0, min_delta=settings["min_delta"], min_epochs=settings.get("min_epochs", 0),
    )


def restore_reporting(cfg, saved):
    """Keep scores from older native-only runs comparable on implicit resume."""
    options = cfg["jax"]
    old = saved.get("settings", {})
    if options.get("torchmetrics") is None:
        if "metrics" in old:
            options["torchmetrics"] = True
        elif "reporting" in saved:
            options["torchmetrics"] = saved["reporting"].get("torchmetrics")
        elif "stop" in old or "best" in old or "scheduler_monitor" in old:
            options["torchmetrics"] = False
        elif "torchmetrics" not in options:
            options["torchmetrics"] = False
    if "lightning_logger" not in options and "reporting" not in saved:
        options["lightning_logger"] = False


def advance(progress, settings, metrics):
    """Legacy Python helper for one completed validation."""
    state = TrainingState(best=progress["best"], stop_best=progress.get("stop_best"),
                          bad_epochs=progress.get("bad_epochs", 0))
    state, decision = decide(policy(settings), state, Validation(1, 1, None, None, 0, metrics))
    progress["best"] = state.best
    if settings["patience"] is not None:
        progress.update(stop_best=state.stop_best, bad_epochs=state.bad_epochs)
    step_scheduler(progress, settings, metrics)
    return decision.save_best


def step_scheduler(progress, settings, metrics, *, interval="epoch"):
    """Advance the rate once at its configured boundary."""
    if settings.get("scheduler_interval", "epoch") != interval:
        return
    if settings["gamma"] is not None:
        progress["lr"] *= settings["gamma"]
        return
    if settings["lr_patience"] is None:
        return
    value = Monitor(settings.get("scheduler_monitor", _DEFAULT)).value(metrics)
    if progress["lr_best"] is None or value < progress["lr_best"] * (1 - settings["lr_threshold"]):
        progress.update(lr_best=value, lr_bad_epochs=0)
    else:
        progress["lr_bad_epochs"] += 1
        if progress["lr_bad_epochs"] > settings["lr_patience"]:
            new_lr = max(settings["min_lr"], progress["lr"] * settings["lr_factor"])
            if progress["lr"] - new_lr > 1.0e-8:
                progress["lr"] = new_lr
            progress["lr_bad_epochs"] = 0
