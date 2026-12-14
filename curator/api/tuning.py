"""Opt-in bucket comparison. Each candidate trains in a fresh serial worker."""

import os
import subprocess
import sys
from collections.abc import Mapping
from itertools import product
from math import isfinite
from pathlib import Path
from statistics import median
from time import perf_counter

from omegaconf import OmegaConf

from ..core.artifacts import read_json, write_json
from ..core.batching import _count
from ..core.bucketing import auto_options
from ..core.index import fingerprint
from .config import prepare_config


def _choices(name, values):
    if isinstance(values, (str, bytes)) or not hasattr(values, "__iter__"):
        raise ValueError(f"{name} requires a sequence of positive integers")
    result = sorted({_count(name, v, 1) for v in values})
    if not result:
        raise ValueError(f"{name} requires at least one value")
    return result


def _pilot_config(config, device, epochs):
    data = config.data
    if not (data.get("datapath") or data.get("train_path")) or isinstance(data.get("datapath"), Mapping):
        raise ValueError("Tuning requires one data domain with data.datapath or data.train_path")
    if data.get("datapath"):
        if any(data.get(key) for key in ("train_path", "val_path", "test_path")):
            raise ValueError("Choose data.datapath or separate train and validation paths")
    elif not data.get("val_path") or data.get("split_file"):
        raise ValueError("Separate paths require data.val_path and no data.split_file")
    mode = str(OmegaConf.select(config, "model_path.mode")).strip().lower()
    if config.jax.get("resume") or mode == "resume":
        raise ValueError("Bucket trials require fresh runs. Remove the resume checkpoint.")
    distill = config.task.get("distill") or {}
    if distill.get("teacher_model_path") is not None and distill.get("teacher_labels_path") is not None:
        raise ValueError("Bucket trials cannot write to a shared teacher_labels_path. Use precomputed labels "
                         "without teacher_model_path or use the trial-local default label directory.")
    if config.get("seed") is None:
        raise ValueError("Tuning requires a fixed seed")
    # Freeze input interpolations such as ${run_path}/frames.traj before
    # redirecting output files to each trial. Preserve model hyperparameters.
    for key in ("data.datapath", "data.train_path", "data.val_path", "data.test_path",
                "data.split_file", "model_path", "task.distill.teacher_model_path",
                "task.distill.teacher_labels_path", "task.distill.teacher_cfg"):
        value = OmegaConf.select(config, key)
        if value is not None:
            if OmegaConf.is_config(value):
                value = OmegaConf.to_container(value, resolve=True)
            OmegaConf.update(config, key, value, merge=False)
    manual = bool(config.jax.get("buckets")) or data.get("micro_padding") is not None
    options = auto_options("auto" if data.get("batching") is None else data.batching,
                           data.get("bucketing"), manual=manual)
    data.bucketing = dict(mode=None, max_buckets=options.max_buckets, target_utilization=options.target_utilization)
    config.device = device
    config.deploy_model = False
    trainer = config.trainer
    trainer.update(dict(
        devices=1, num_nodes=1, accelerator="cpu" if device == "cpu" else "gpu",
        strategy="auto", max_epochs=epochs, min_epochs=epochs, max_steps=-1,
        limit_train_batches=1., limit_val_batches=1., check_val_every_n_epoch=1, val_check_interval=1.,
        fast_dev_run=False, overfit_batches=0, logger=False, profiler=None, num_sanity_val_steps=0,
        enable_progress_bar=False, enable_model_summary=False, default_root_dir="${run_path}",
    ))
    for callback in trainer.get("callbacks") or []:
        if callback and callback.get("_target_", "").endswith(".ModelCheckpoint"):
            callback.dirpath = "${run_path}/model_path"
            callback.filename = None


def _worker(folder):
    from ..config_utils import register_resolvers
    from .operations import _execute

    register_resolvers()
    cfg = OmegaConf.load(folder / "input.yaml")
    cuda = cfg.device == "cuda"
    if cuda and cfg.training_backend == "torch":
        import torch

        torch.cuda.set_per_process_memory_fraction(.5, 0)
    result = _execute("train", cfg)
    peak = None
    if cuda:
        if cfg.training_backend == "torch":
            peak = torch.cuda.max_memory_allocated(0)
        else:
            import jax

            peak = (jax.local_devices(backend="gpu")[0].memory_stats() or {}).get("peak_bytes_in_use")
    metadata = read_json(result["artifacts"]["manifest"])
    if cfg.training_backend == "jax":
        frames = len(metadata["splits"]["train"])
        split_hash = fingerprint((metadata["splits"], metadata["dataset_sha256"]))
        shapes = len(metadata["sampler"]["buckets"])
    else:
        from ..commands.training_artifacts import source_identity

        data = metadata["data"]
        frames = data["train_frames"]
        split_hash = fingerprint((data["splits"], source_identity(data)))
        shapes = len(result["bucketing"]["domains"]["default"]["train"]["buckets"]) if "bucketing" in result else None
    times = result["epoch_seconds"]
    progress = result["training"]["progress"]
    if not progress["eligible"] or not progress["updates"]:
        raise RuntimeError("Trial has no optimizer updates or no eligible final validation.")
    if len(times) != cfg.trainer.max_epochs or not all(isfinite(t) and t > 0 for t in times):
        raise RuntimeError("Incomplete pilot epochs. Check early stopping and training logs.")
    usage = result.get("bucket_utilization")
    if usage and usage["frames"] != frames * len(times):
        raise RuntimeError("Incomplete frame coverage. Check the trial's training limits and sampler.")
    write_json(folder / "measurement.json", dict(
        manifest=result["artifacts"]["manifest"], epoch_seconds=times,
        updates=progress["updates"], global_step=progress["global_step"],
        frames_per_epoch=frames, frames_per_second=frames / median(times[1:]),
        actual_buckets=shapes, utilization=usage["utilization"] if usage else None,
        peak_mib=None if peak is None else peak / 2**20,
        split_hash=split_hash,
    ))


def _trial(config, folder):
    folder.mkdir()
    config.run_path = str(folder / "run")
    OmegaConf.save(config, folder / "input.yaml")
    env = dict(os.environ)
    if config.device == "cpu":
        env.update(CUDA_VISIBLE_DEVICES="", JAX_PLATFORMS="cpu")
    elif config.training_backend == "jax":
        env.update(JAX_PLATFORMS="cuda", XLA_PYTHON_CLIENT_PREALLOCATE="false")
        fraction = env.pop("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.5")
        env["XLA_CLIENT_MEM_FRACTION"] = str(min(.5, float(env.get("XLA_CLIENT_MEM_FRACTION", fraction))))
    log = folder / "trial.log"
    start = perf_counter()
    with log.open("w") as stream:
        process = subprocess.run([sys.executable, "-m", "curator.api.tuning", str(folder)],
                                 env=env, stdout=stream, stderr=subprocess.STDOUT)
    if process.returncode:
        raise RuntimeError(f"Bucket trial failed, stopping further trials. See {log}")
    return dict(read_json(folder / "measurement.json"), wall_seconds=perf_counter() - start)


def tune_buckets(cfg=None, *, overrides=None, out, batch_sizes=None, max_buckets=None,
                 epochs=3, device="cpu", max_peak_mib=None, include_baseline=False, dry_run=False):
    """Measure complete epochs on one device, then recommend training overrides.

    The first epoch warms up each process. Ranking uses median subsequent epoch
    time including validation and checkpointing. max_peak_mib filters measured
    accelerator allocations after the run. It is not an allocator limit.
    """
    epochs = _count("epochs", epochs, 2)
    if device not in ("cpu", "cuda"):
        raise ValueError("device must be cpu or cuda")
    if max_peak_mib is not None:
        if device != "cuda":
            raise ValueError("max_peak_mib requires device=cuda")
        max_peak_mib = _count("max_peak_mib", max_peak_mib, 1)
    config = prepare_config("train", cfg, overrides)
    _pilot_config(config, device, epochs)
    sizes = _choices("batch_sizes", [config.data.batch_size] if batch_sizes is None else batch_sizes)
    limits = _choices("max_buckets", [1, config.data.bucketing.max_buckets] if max_buckets is None else max_buckets)
    if include_baseline:
        limits.append(None)
    candidates = [dict(batch_size=b, max_buckets=k) for b, k in product(sizes, limits)]
    root = Path(out).expanduser().resolve()
    report = dict(ok=True, status="preview", command="tune_buckets", backend=config.training_backend,
                  device=device, epochs=epochs, warmup_epochs=1, max_peak_mib=max_peak_mib,
                  out=str(root), candidates=candidates, trials=[])
    if dry_run:
        return report
    root.mkdir(parents=True, exist_ok=False)
    trials = report["trials"]
    for choice in candidates:
        config.data.batch_size = size = choice["batch_size"]
        limit = choice["max_buckets"]
        config.data.batching = "auto" if limit else None
        if limit:
            config.data.bucketing.max_buckets = limit
        row = _trial(config, root / f"batch-{size}-buckets-{limit or 'baseline'}")
        if trials and any(row[key] != trials[0][key] for key in ("frames_per_epoch", "split_hash")):
            raise RuntimeError("Training splits changed between trials. Specify a fixed data.split_file.")
        peak = row["peak_mib"]
        eligible = max_peak_mib is None or (peak is not None and peak <= max_peak_mib)
        trials.append(dict(**choice, **row, eligible=eligible))
    best = max((r for r in trials if r["eligible"]), key=lambda r: r["frames_per_second"], default=None)
    recommendation = []
    if best:
        recommendation = [f"data.batch_size={best['batch_size']}"]
        if best["max_buckets"]:
            recommendation += ["data.batching=auto", f"++data.bucketing.max_buckets={best['max_buckets']}"]
        else:
            recommendation += ["data.batching=null", "++data.bucketing.mode=null"]
    report.update(ok=bool(best), status="completed" if best else "no_eligible_trial",
                  recommended_overrides=recommendation)
    write_json(root / "tuning.json", report, atomic=True)
    return report


if __name__ == "__main__":
    _worker(Path(sys.argv[1]))
