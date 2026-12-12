"""Curator entry points. Validate the resolved Hydra config before data or JAX."""

import math
import os
from copy import deepcopy
from pathlib import Path

from omegaconf import OmegaConf

from curator.core.batching import Bucket


def _require(condition, field, reason):
    if not condition:
        raise ValueError(f"JAX PaiNN: {field} {reason}")


def _path(value, field):
    if isinstance(value, list) and len(value) == 1:
        value = value[0]
    _require(isinstance(value, (str, Path)) and value, field, "requires a single path")
    return str(Path(value).expanduser())


def _entries(value):
    return list(value.values()) if isinstance(value, dict) else value


def validate_config(config, *, evaluate=False):
    """Return a resolved copy. Both command-line and Python users take this path."""
    if OmegaConf.is_config(config):
        cfg = OmegaConf.to_container(config, resolve=True)
    else:
        cfg = deepcopy(config)
    options = cfg.setdefault("jax", {})
    _require(options.setdefault("dtype", "float32") in ("float32", "float64"),
             "jax.dtype", "must be float32 or float64")
    for spec in options.setdefault("buckets", []):
        try:
            Bucket(**spec)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Invalid jax.buckets entry {spec}: {exc}") from exc
    _require(not cfg.get("deploy_model"), "deploy_model", "must be false (no TorchScript export)")
    _require(not cfg.get("compile"), "compile", "is Torch-specific. JAX steps use jax.jit")
    _require(cfg.get("device") in (None, "cpu", "cuda", "gpu"), "device", "must be cpu or gpu")
    if evaluate:
        cfg["model_path"] = _path(cfg.get("model_path"), "model_path")
        cfg["datapath"] = _path(cfg.get("datapath"), "datapath")
        _require(not cfg.get("deploy"), "deploy", "cannot load a Torch deployment")
        evaluator = cfg.setdefault("evaluator", {})
        _require(evaluator.get("batch_size", 8) > 0, "evaluator.batch_size", "must be positive")
        _require(not evaluator.get("benchmark"), "evaluator.benchmark", "is Torch-specific")
        return cfg

    data = cfg.setdefault("data", {})
    model = cfg.setdefault("model", {})
    rep = model.setdefault("representation", {})
    task = cfg.setdefault("task", {})
    trainer = cfg.setdefault("trainer", {})
    for module, name, expected in [
        (model, "model", "curator.model.NeuralNetworkPotential"),
        (rep, "model.representation", "curator.model.Painn"),
        (rep.get("cutoff_fn"), "model.representation.cutoff_fn", "curator.layer.CosineCutoff"),
        (rep.get("radial_basis"), "model.representation.radial_basis", "curator.layer.SineBasis"),
        (data, "data", "curator.data.AtomsDataModule"),
        (task.get("optimizer"), "task.optimizer", "torch.optim.AdamW"),
        (task.get("scheduler"), "task.scheduler", "torch.optim.lr_scheduler.ReduceLROnPlateau"),
    ]:
        if module is not None:
            _require(isinstance(module, dict) and module.get("_target_", expected) == expected,
                     name, f"only supports {expected}")
    for name, module in [("data", data), ("model", model), ("model.representation", rep)]:
        _require(module.get("heads", ["energy"]) == ["energy"], name + ".heads",
                 "requires a single energy head")
    for key, allowed in (
        ("input_modules", ["curator.layer.PairwiseDistance"]),
        ("output_modules", ["curator.layer.GradientOutput", "curator.layer.GlobalRescaleShift"]),
    ):
        if key not in model:
            continue
        modules = _entries(model[key])
        _require([m.get("_target_") for m in modules] == allowed,
                 "model." + key, "only supports the standard PaiNN modules")
        for module in modules:
            _require(set(module.get("model_outputs") or []) <= {"energy", "forces"},
                     "model." + key, "only supports energy and forces")
            _require(not module.get("scale_trainable") and not module.get("shift_trainable"),
                     "model." + key, "requires fixed energy calibration")
    _require(not rep.get("readout"), "model.representation.readout", "requires the default readout")
    for key in ("num_features", "num_interactions", "num_basis"):
        n = rep.get(key, 1)
        _require(type(n) is int and n > 0, "model.representation." + key, "must be a positive integer")
    cutoff = rep.setdefault("cutoff", data.get("cutoff", 5.0))
    _require(0 < cutoff <= data.setdefault("cutoff", cutoff),
             "data.cutoff", "must cover the positive model cutoff")
    for key in ("cutoff_fn", "radial_basis"):
        basis = rep.get(key) or {}
        _require(basis.get("cutoff", cutoff) == cutoff, "model.representation." + key,
                 "must share the representation cutoff")
    basis = rep.get("radial_basis") or {}
    _require(basis.get("num_basis", rep.get("num_basis", 20)) == rep.get("num_basis", 20),
             "model.representation.radial_basis.num_basis", "must match num_basis")
    _require(cfg.get("finetune", "full") == "full", "finetune", "must be full")
    _require(not any((cfg.get("wrapper") or {}).values()), "wrapper", "adapters are unsupported")
    for group, name, keys in [
        (task, "task", ["distill", "optimizer_groups", "warmup_steps"]),
        (data, "data", ["transforms", "rescale_shift_heads", "atomic_energies",
                        "train_path", "val_path", "test_path", "domain_weights",
                        "micro_padding", "bucket_width", "bucket_by_pbc", "cache_topology"]),
        (cfg, "config", ["distill"]),
    ]:
        for key in keys:
            _require(not group.get(key), f"{name}.{key}", "is unsupported")
    _require(data.get("atomwise_normalization", True), "data.atomwise_normalization", "must be true")
    _require(task.get("energy_per_atom_loss", True), "task.energy_per_atom_loss", "must be true")
    _require(task.get("scheduler_monitor", "val_total_loss") == "val_total_loss",
             "task.scheduler_monitor", "must be val_total_loss")
    optimizer = task.get("optimizer") or {}
    _require(optimizer.get("lr", 5e-4) > 0 and optimizer.get("weight_decay", 0) >= 0,
             "task.optimizer", "requires positive lr and nonnegative weight_decay")
    _require(len(optimizer.get("betas", (0.9, 0.999))) == 2 and
             all(0 <= x < 1 for x in optimizer.get("betas", (0.9, 0.999))),
             "task.optimizer.betas", "requires two decay rates in [0, 1)")
    scheduler = task.get("scheduler") or {}
    _require(0 < scheduler.get("factor", 0.5) < 1 and scheduler.get("mode", "min") == "min",
             "task.scheduler", "requires min mode and a factor between zero and one")
    outputs = _entries(task.get("outputs", []))
    if outputs:
        _require(sorted(o["name"] for o in outputs) == ["energy", "forces"],
                 "task.outputs", "must be energy and forces")
        for out in outputs:
            _require(out.get("loss_fn", {}).get("_target_", "torch.nn.MSELoss") == "torch.nn.MSELoss",
                     "task.outputs.loss_fn", "must be MSELoss")
            _require(out.get("per_atom_loss", out["name"] == "energy") == (out["name"] == "energy"),
                     "task.outputs.per_atom_loss", "must apply to energy only")
    weights = {"energy": 1., "forces": 100., **task.get("loss_weights", {})}
    for out in outputs:
        if "loss_weight" in out:
            weights[out["name"]] = out["loss_weight"]
    _require(set(weights) == {"energy", "forces"} and any(weights.values())
             and all(math.isfinite(w) and w >= 0 for w in weights.values()),
             "task.loss_weights", "requires nonnegative energy/forces weights and one positive weight")
    task["loss_weights"] = weights
    for key in ("devices", "num_nodes", "accumulate_grad_batches", "check_val_every_n_epoch",
                "val_check_interval", "limit_train_batches", "limit_val_batches"):
        _require(trainer.get(key, 1) == 1, "trainer." + key, "requires 1 (single device, full epochs)")
    _require(trainer.get("gradient_clip_algorithm", "norm") == "norm",
             "trainer.gradient_clip_algorithm", "must be norm")
    _require(not trainer.get("strategy") or trainer.get("strategy") == "auto",
             "trainer.strategy", "does not support distributed execution")
    _require(trainer.get("precision", 32) in (32, "32", "32-true") or (
                 trainer.get("precision") in (64, "64", "64-true") and options["dtype"] == "float64"),
             "trainer.precision", "use jax.dtype to select float32 or float64")
    _require(trainer.get("max_epochs", 1) > 0, "trainer.max_epochs", "must be positive")
    if cfg.get("model_path"):
        resume = cfg["model_path"]
        _require(isinstance(resume, dict) and resume.get("mode") == "resume"
                 and not resume.get("transform") and not options.get("resume"),
                 "model_path", "requires {mode: resume, path: ...} or use jax.resume")
        options["resume"] = _path(resume.get("path"), "model_path.path")
        cfg["model_path"] = None
    for key in ("max_atoms_per_batch", "max_edges_per_batch", "max_neighbors"):
        value = data.get(key)
        _require(value is None or (type(value) is int and
                 (value > 0 or (key == "max_edges_per_batch" and value == 0))),
                 "data." + key, "requires a valid integer budget")
    data["datapath"] = _path(data.get("datapath"), "data.datapath")
    _require(data.get("batch_size", 8) > 0, "data.batch_size", "must be positive")
    return cfg


def _run(config, evaluate):
    cfg = validate_config(config, evaluate=evaluate)
    device = "gpu" if cfg.get("device") in ("cuda", "gpu") else "cpu"
    os.environ.setdefault("JAX_PLATFORMS", "cpu" if device == "cpu" else "cuda")
    try:
        import jax
        from . import engine
    except ModuleNotFoundError as exc:
        if exc.name not in ("jax", "jaxlib", "optax"):
            raise
        raise ImportError("Install curator-torch[jax] for training_backend=jax") from exc
    with jax.default_device(jax.devices(device)[0]):
        return engine.evaluate(cfg) if evaluate else engine.train(cfg)


def train(config):
    return _run(config, evaluate=False)


def evaluate(config):
    return _run(config, evaluate=True)
