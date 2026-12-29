"""Shared evaluation API for Torch checkpoints, loaded modules and JAX runs."""
from __future__ import annotations

from copy import deepcopy
from functools import partial
import json
import logging
from pathlib import Path
from tempfile import TemporaryDirectory

from omegaconf import DictConfig, ListConfig, OmegaConf

from ..core.artifacts import read_json, to_jsonable
from .config import prepare_config


def evaluate(
    model, data, *, device="cpu", out=None, batch_size=8, training_backend="torch",
    domain=None, properties=None, save_data=False, plot_figure=False, num_workers=0,
    pin_memory=False, benchmark=False, benchmark_warmup_batches=3, data_reader=None,
    compilation_cache_dir=None, compilation_cache_min_compile_time_secs=None, wrapper_backend=None,
) -> dict:
    """Score model predictions against stored labels on one or more dataset paths.

    Torch accepts loaded modules and model paths, including ensembles. JAX takes
    a single checkpoint or run directory and an optional domain and properties.
    Omit out for metrics only. With out set, the returned artifact paths identify
    this invocation. Existing evaluation results are never overwritten.

    For JAX MACE, wrapper_backend selects e3nn, cueq or auto at load time.

    For JAX, compilation_cache_dir enables a persistent cache in a trusted
    local directory. compilation_cache_min_compile_time_secs sets the minimum
    compilation time for new entries. Omit either to inherit its JAX setting.
    The result reports the effective compilation_cache even without out.

    label_counts reports structures for energy and atoms for forces. For sparse
    force labels, metrics.forces.component_count and vector_count distinguish
    observed components from complete vectors. Without any matched labels,
    evaluation raises ValueError unless a benchmark reports timed batches.
    """
    if out is None and (save_data or plot_figure):
        raise ValueError("Set out to keep prediction arrays or plots")
    if training_backend != "jax" and (domain or properties):
        raise ValueError("domain and properties require training_backend='jax'")
    if training_backend == "jax" and (plot_figure or data_reader is not None):
        raise ValueError("plot_figure and data_reader are Torch-specific")
    if isinstance(properties, str):
        properties = [properties]
    cfg = prepare_config("evaluate", {
        "training_backend": training_backend,
        "wrapper": {"backend": wrapper_backend},
        "device": str(device),
        "datapath": to_jsonable(data),
        "model_path": to_jsonable(model) if training_backend == "jax" else None,
        "run_path": str(out or "."),
        "jax": {
            "domain": domain, "properties": properties or [],
            "compilation_cache_dir": to_jsonable(compilation_cache_dir),
            "compilation_cache_min_compile_time_secs": compilation_cache_min_compile_time_secs,
        },
        "evaluator": {
            "output_dir": str(out or "."), "batch_size": batch_size,
            "num_workers": num_workers, "pin_memory": pin_memory, "save_data": save_data,
            "plot_figure": plot_figure, "benchmark": benchmark,
            "benchmark_warmup_batches": benchmark_warmup_batches,
        },
    })
    return _evaluate(cfg, model=model, data_reader=data_reader, persist=out is not None)


def evaluate_config(config: DictConfig) -> dict:
    """Evaluate an already composed Curator config, preserving its output layout."""
    model = config.model_path
    if isinstance(model, ListConfig):
        model = list(model)
    return _evaluate(config, model=model, data_reader=None, persist=True)


def _torch_evaluate(cfg, model, data_reader, stage):
    import torch
    from hydra.utils import instantiate

    from ..data import AseDataReader
    from .models import _model_cutoff, load_model

    if str(cfg.device).startswith("cuda") and not torch.cuda.is_available():
        logging.getLogger("curator").warning("CUDA unavailable, using CPU for evaluation")
        cfg.device = "cpu"
    if cfg.deploy is not None:
        from ..commands.deploy import deploy

        model = deploy(
            model, target_path=str(stage / "compiled_model.pt"),
            load_weights_only=cfg.deploy.load_weights_only,
            uncertainty_spec=OmegaConf.select(cfg, "deploy.uncertainty"),
            return_model=True, device=cfg.device,
        )
    else:
        model = load_model(model, device=cfg.device)
    evaluator = instantiate(cfg.evaluator, model=model, output_dir=str(stage))
    reader = evaluator.data_reader
    if data_reader is not None:
        evaluator.data_reader = data_reader
    elif isinstance(reader, partial) and reader.func is AseDataReader:
        # Cover all ensemble members. Modules without a neighbor radius
        # can still consume structures directly, as in single-point predict.
        cutoff = _model_cutoff(model)
        if cutoff is not None:
            evaluator.data_reader = reader(cutoff=cutoff)
        elif "cutoff" not in reader.keywords:
            evaluator.data_reader = reader(compute_neighbor_list=False)
        else:
            evaluator.data_reader = reader()
    paths = list(cfg.datapath) if isinstance(cfg.datapath, ListConfig) else cfg.datapath
    evaluator.evaluate(paths)
    return evaluator.metrics, evaluator.result_dir


def _publish(source: Path, target: Path) -> dict:
    """Publish only files produced in the private evaluation directory."""
    target.mkdir(parents=True, exist_ok=True)
    metrics = source / "metrics.json"
    if not metrics.is_file():
        raise RuntimeError("Evaluation did not write metrics.json")
    files = [metrics, *sorted(p for p in source.iterdir() if p != metrics)]
    for path in [*files, source / "results.npz"]:
        existing = target / path.name
        if existing.exists() or existing.is_symlink():
            raise FileExistsError(f"Evaluation output already exists: {existing}. Choose a new output directory.")
    # Link metrics first so concurrent writers contend on the same name,
    # even when one caller requested additional files.
    for path in files:
        (target / path.name).hardlink_to(path)
    return {p.stem: str(target / p.name) for p in files}


def _evaluate(config, *, model, data_reader, persist):
    cfg = deepcopy(config)
    if model is None or not cfg.datapath:
        raise ValueError("Both model_path and datapath are required for evaluation")
    if cfg.evaluator.batch_size < 1 or cfg.evaluator.num_workers < 0:
        raise ValueError("batch_size must be positive and num_workers non-negative")
    backend = cfg.training_backend
    if backend not in ("torch", "jax"):
        raise ValueError("training_backend must be torch or jax")
    if backend != "jax" and OmegaConf.select(cfg, "wrapper.backend") is not None:
        raise ValueError("wrapper.backend requires training_backend='jax' for evaluation")
    cache_keys = ("compilation_cache_dir", "compilation_cache_min_compile_time_secs")
    if backend != "jax" and any(OmegaConf.select(cfg, f"jax.{key}") is not None for key in cache_keys):
        raise ValueError("compilation_cache_dir and compilation_cache_min_compile_time_secs "
                         "require training_backend='jax'")
    base = None
    if persist:
        root = cfg.run_path if backend == "jax" else cfg.evaluator.output_dir
        base = Path(root).expanduser().resolve()
        base.mkdir(parents=True, exist_ok=True)

    # Both existing evaluators write files. Keep invalid and partial results
    # isolated, including when the caller requests an in-memory result only.
    with TemporaryDirectory(prefix=".curator-eval-", dir=base) as directory:
        stage = Path(directory)
        cache = None
        if backend == "jax":
            from ..backends.jax import runner

            cfg.run_path = directory
            metrics, source = runner.evaluate(cfg), stage
            # The runner has already restored the previous process-wide JAX settings.
            metadata = stage / "evaluation.json"
            if metadata.is_file():
                cache = read_json(metadata).get("compilation_cache")
        else:
            metrics, source = _torch_evaluate(cfg, model, data_reader, stage)
        metrics = to_jsonable(metrics)
        try:
            json.dumps(metrics, allow_nan=False)
        except ValueError as exc:
            raise ValueError("Evaluation produced nonfinite metrics") from exc
        counts = {key: score["count"] for key, score in metrics.items()
                  if isinstance(score, dict) and "count" in score}
        if not any(counts.values()) and not metrics.get("throughput"):
            hint = ("Check the JAX domain, properties and dataset labels." if backend == "jax"
                    else "Use predict for unlabeled data.")
            raise ValueError(f"No reference labels matched model outputs. {hint}")
        artifacts = _publish(source, base / source.relative_to(stage)) if persist else {}
        result = {
            "ok": True, "status": "completed", "command": "evaluate", "training_backend": backend,
            "device": cfg.device, "metrics": metrics, "label_counts": counts, "artifacts": artifacts,
        }
        if cache is not None:
            result["compilation_cache"] = cache
        return result
