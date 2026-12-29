"""Validate the resolved Hydra configuration before loading JAX or any data."""

import math
from copy import deepcopy
from pathlib import Path

from omegaconf import OmegaConf

from curator.core.batching import Bucket
from curator.core.bucketing import auto_options
from curator.core.training import validate_scheduler_interval

from .compilation_cache import run_context, validate_cache_options
from .data.datasets import domain_configs
from .registry import model_name
from .tasks import objectives, torchmetrics
from .train import callbacks, loggers


def _require(condition, field, reason):
    if not condition:
        raise ValueError(f"JAX: {field} {reason}")


def _path(value, field):
    if isinstance(value, list) and len(value) == 1:
        value = value[0]
    _require(isinstance(value, (str, Path)) and value and ":" not in str(value), field,
             "requires one JAX run directory or .npz path")
    return str(Path(value).expanduser())


def _module(module, field, *supported):
    _require(isinstance(module, dict) and module.get("_target_", supported[0]) in supported,
             field, f"supports {', '.join(supported)}")


def _positive(value):
    return type(value) is int and value > 0


def _model(cfg):
    model, data = cfg["model"], cfg["data"]
    rep = model.setdefault("representation", {})
    name = model_name(model)
    _module(model, "model", "curator.model.NeuralNetworkPotential")
    for key, allowed in [
        ("input_modules", ("PairwiseDistance",)),
        ("output_modules", ("GradientOutput", "GlobalRescaleShift", "EnergyHessianOutput", "ChargeEquilibration")),
    ]:
        modules = model.get(key, [])
        for module in modules.values() if isinstance(modules, dict) else modules:
            _module(module, "model." + key, *["curator.layer." + k for k in allowed])
            _require(not (module.get("stationarity") or module.get("physical_contributions")
                          or module.get("normalized_copies")), "model." + key,
                     "does not implement Torch physical output composition or QEq stationarity")
            _require(not module.get("scale_trainable") and not module.get("shift_trainable"),
                     "model." + key, "requires fixed calibration")
    for key, spec in [("model", model), ("model.representation", rep), ("data", data)]:
        _require(spec.get("heads", ["energy"]) == ["energy"], key + ".heads",
                 "requires an energy head. Use data.datapath mappings for domains")
    if rep.get("cutoff") is None:
        rep["cutoff"] = data.get("cutoff", 5.)
    cutoff = rep["cutoff"]
    _require(math.isfinite(cutoff) and 0 < cutoff <= data.setdefault("cutoff", cutoff),
             "data.cutoff", "must cover the positive model cutoff")
    if name in ("painn", "qeq"):
        # These Torch options change PaiNN's numerical model without
        # necessarily changing the shapes of its learned tensors.
        for key, default in {
            "num_elements": 119, "atomic_number_offset": 0, "atom_embedding": None,
            "activation": None, "scalar_norm": None, "message_residual_scale": 1.,
            "state_vector_scale": 1., "message_vector_scale": 1., "inner_product_scale": 1.,
            "scalar_update_scale": 1., "norm_eps": 1e-8, "vector_bias": False,
            "update_scalar_first": False, "layer_scales": None, "linear_initializer": None,
            "cutoff_before_filter": False,
        }.items():
            _require(rep.get(key, default) == default, "model.representation." + key,
                     "requires the standard PaiNN configuration on JAX")
        if name == "painn":
            _require(not rep.get("readout"), "model.representation.readout", "requires the default readout")
        for key in ("num_features", "num_interactions", "num_basis"):
            _require(_positive(rep.get(key, 1)), "model.representation." + key, "must be a positive integer")
        for key, default in [("cutoff_fn", "CosineCutoff"), ("radial_basis", "SineBasis")]:
            basis = rep.get(key) or {}
            _module(basis, "model.representation." + key, "curator.layer." + default)
            _require(basis.get("cutoff", cutoff) == cutoff, "model.representation." + key,
                     "must share the representation cutoff")
        basis = rep.get("radial_basis") or {}
        _require(basis.get("num_basis", rep.get("num_basis", 20)) == rep.get("num_basis", 20),
                 "model.representation.radial_basis.num_basis", "must match num_basis")
    mode, wrapper = cfg.get("finetune", "full"), cfg.get("wrapper") or {}
    _require(mode in ("full", "head_only", "lora"), "finetune", "must be full, head_only or lora")
    # On transfer or restart the actual model may come from the checkpoint.
    if wrapper.get("backend") is not None:
        _require(wrapper["backend"] in ("auto", "cueq", "e3nn"), "wrapper.backend",
                 "must be auto, cueq or e3nn")
        _require(name == "mace" or cfg.get("model_path") or cfg.get("jax", {}).get("resume"),
                 "wrapper.backend", "requires a MACE model")
    _require(wrapper.get("adapter") in (None, "none") or
             (mode == "lora" and wrapper.get("adapter") == "lora"),
             "wrapper.adapter", "requires finetune=lora and the lora adapter")
    return name


def _task(cfg, name):
    task = cfg["task"]
    monitor = task.get("scheduler_monitor", "val_total_loss")
    _require(isinstance(monitor, str) and monitor, "task.scheduler_monitor", "requires a metric name")
    optimizer = task.get("optimizer") or {}
    _module(optimizer, "task.optimizer", "torch.optim.AdamW")
    groups = task.get("optimizer_groups") or {}
    lr = optimizer.get("lr", 5e-4)
    rates = [lr, *((group or {}).get("lr", lr) for k, group in groups.items() if k != "_delete_")]
    _require(max(rates) > 0 and all(math.isfinite(v) and v >= 0 for v in rates)
             and optimizer.get("weight_decay", 0) >= 0, "task.optimizer", "requires an active learning rate")
    betas = optimizer.get("betas", (0.9, 0.999))
    _require(len(betas) == 2 and all(0 <= x < 1 for x in betas),
             "task.optimizer.betas", "requires two decay rates in [0, 1)")
    scheduler = task.get("scheduler") or {}
    _module(scheduler, "task.scheduler", "torch.optim.lr_scheduler.ReduceLROnPlateau",
            "torch.optim.lr_scheduler.ExponentialLR")
    exponential = scheduler.get("_target_", "").endswith("ExponentialLR")
    validate_scheduler_interval(task.get("scheduler_interval", "auto"), plateau=not exponential)
    if exponential:
        gamma = scheduler.get("gamma")
        _require(isinstance(gamma, (float, int)) and math.isfinite(gamma) and gamma > 0,
                 "task.scheduler.gamma", "must be a positive, finite decay rate")
    else:
        _require(0 < scheduler.get("factor", 0.5) < 1 and scheduler.get("mode", "min") == "min",
                 "task.scheduler", "requires min mode and a valid decay rate")
    _require(_positive(task.get("hessian_num_samples", 4)), "task.hessian_num_samples", "must be positive")
    _require(task.get("warmup_steps", 0) >= 0, "task.warmup_steps", "must be nonnegative")
    targets, weights = objectives.from_config(cfg)
    if any(t.prediction in ("residual_forces", "atomic_charge") for t in targets):
        _require(name == "qeq", "task.outputs", "requires model=qeq for charges and residual forces")
    if task.get("distill") or any(t.label.startswith("teacher_") for t in targets):
        from .tasks import distill
        distill.validate(cfg)
    _require(not cfg.get("distill"), "distill", "must be configured under task.distill")
    _require(any(weights[t.name] for t in targets if not t.only_train),
             "task.outputs", "requires a validation objective")


def _trainer(trainer, options):
    for key in ("num_nodes", "check_val_every_n_epoch"):
        _require(trainer.get(key, 1) == 1, "trainer." + key, "requires 1 (local devices and full epochs)")
    for key in ("val_check_interval", "limit_train_batches", "limit_val_batches"):
        value = trainer.get(key, 1.0)
        _require(isinstance(value, float) and value == 1.0, "trainer." + key,
                 "requires 1.0 (full epochs). An integer specifies a batch count.")
    for key in ("devices", "accumulate_grad_batches", "max_epochs"):
        _require(_positive(trainer.get(key, 1)), "trainer." + key, "requires a positive integer")
    minimum = trainer.get("min_epochs")
    _require(minimum is None or type(minimum) is int and minimum >= 0,
             "trainer.min_epochs", "must be a nonnegative integer")
    callbacks.resolve(trainer)
    _require(_positive(trainer.get("log_every_n_steps", 10)), "trainer.log_every_n_steps", "must be positive")
    steps = trainer.get("max_steps", -1)
    _require(steps == -1 or _positive(steps), "trainer.max_steps", "requires -1 or a positive integer")
    clip = trainer.get("gradient_clip_val")
    _require(clip is None or math.isfinite(clip) and clip >= 0,
             "trainer.gradient_clip_val", "must be finite and nonnegative")
    _require(trainer.get("gradient_clip_algorithm", "norm") == "norm",
             "trainer.gradient_clip_algorithm", "must be norm")
    _require(trainer.get("strategy") in (None, "auto"), "trainer.strategy",
             "must be auto. Set trainer.devices for local data parallelism")
    precision = trainer.get("precision", 32)
    if callbacks.projection_dtype(precision):
        _require(options["dtype"] == "float32", "trainer.precision", "mixed precision requires jax.dtype=float32")
    else:
        _require(precision in (32, "32", "32-true") or (
                     precision in (64, "64", "64-true") and options["dtype"] == "float64"),
                 "trainer.precision", "use jax.dtype for full precision or select bf16-mixed or 16-mixed")
    for key in ("fast_dev_run", "overfit_batches"):
        _require(not trainer.get(key), "trainer." + key, "use trainer.max_steps for small runs")


def validate_config(config, *, evaluate=False):
    """Return a resolved copy. Both command-line and Python users take this path."""
    cfg = OmegaConf.to_container(config, resolve=True) if OmegaConf.is_config(config) else deepcopy(config)
    options = cfg.setdefault("jax", {})
    validate_cache_options(options)
    _require(options.setdefault("dtype", "float32") in ("float32", "float64"),
             "jax.dtype", "must be float32 or float64")
    for spec in options.setdefault("buckets", []):
        try:
            Bucket(**spec)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Invalid jax.buckets entry {spec}: {exc}") from exc
    _require(not cfg.get("deploy_model"), "deploy_model", "must be false (no TorchScript export)")
    _require(not cfg.get("compile"), "compile", "is Torch-specific. JAX uses jax.jit")
    _require(cfg.get("device") in (None, "cpu", "cuda", "gpu"), "device", "must be cpu or gpu")
    if evaluate:
        cfg["model_path"] = _path(cfg.get("model_path"), "model_path")
        _require(cfg.get("datapath"), "datapath", "requires at least one dataset")
        _require(not cfg.get("deploy"), "deploy", "cannot load a Torch deployment")
        evaluator = cfg.setdefault("evaluator", {})
        _require(_positive(evaluator.get("batch_size", 8)), "evaluator.batch_size", "must be positive")
        _require(not evaluator.get("benchmark"), "evaluator.benchmark", "is Torch-specific")
        return cfg

    for key in ("data", "model", "task", "trainer"):
        cfg.setdefault(key, {})
    monitor = cfg.get("monitor", "val_total_loss")
    _require(isinstance(monitor, str) and monitor.strip(), "monitor", "requires a metric name")
    loggers.logger_spec(cfg)
    torchmetrics.enabled(cfg)
    _task(cfg, _model(cfg))
    _trainer(cfg["trainer"], options)
    if cfg.get("model_path"):
        source = cfg["model_path"]
        if not isinstance(source, dict):
            source = {"mode": "model", "path": source}
        mode = source.get("mode", "model")
        _require(mode in ("resume", "model", "weights") and not source.get("transform")
                 and not options.get("resume"), "model_path",
                 "requires a single JAX source without Torch transforms or jax.resume")
        path = _path(source.get("path"), "model_path.path")
        cfg["model_path"] = None if mode == "resume" else {"mode": mode, "path": path}
        if mode == "resume":
            options["resume"] = path
    data = cfg["data"]
    _module(data, "data", "curator.data.AtomsDataModule", "curator.data.datamodule.DataModuleFactory")
    for key in ("max_atoms_per_batch", "max_edges_per_batch", "max_neighbors"):
        value = data.get(key)
        _require(value is None or _positive(value) or (key == "max_edges_per_batch" and value == 0),
                 "data." + key, "requires a valid integer budget")
    for domain in domain_configs(data).values():
        auto_options(domain.get("batching"), domain.get("bucketing"), manual=bool(options["buckets"]))
        for key in ("transforms", "rescale_shift_heads", "micro_padding"):
            _require(not domain.get(key), "data." + key,
                     "is unsupported. Use data.batching=auto or jax.buckets for JAX padding")
        _require(domain.get("atomwise_normalization", True), "data.atomwise_normalization", "must be true")
        _require(_positive(domain.get("batch_size", 8)), "data.batch_size", "must be positive")
    return cfg


def _run(config, evaluate):
    cfg = validate_config(config, evaluate=evaluate)
    device = "gpu" if cfg.get("device") in ("cuda", "gpu") else "cpu"
    try:
        import jax

        with run_context(cfg["jax"], "cpu" if device == "cpu" else "cuda"):
            from .train import engine

            count = cfg.get("trainer", {}).get("devices", 1)
            devices = jax.local_devices(backend=device)
            _require(len(devices) >= count, "trainer.devices",
                     f"requested {count}, found {len(devices)} local {device}")
            with jax.default_device(devices[0]):
                return engine.evaluate(cfg) if evaluate else engine.train(cfg, devices=devices[:count])
    except ModuleNotFoundError as exc:
        if exc.name not in ("jax", "jaxlib", "optax", "e3nn_jax"):
            raise
        raise ImportError("Install curator-torch[jax] for training_backend=jax") from exc


def train(config):
    return _run(config, evaluate=False)


def evaluate(config):
    return _run(config, evaluate=True)
