"""Run Curator commands in process and return their actual results."""
from __future__ import annotations

import os
from contextlib import contextmanager
from glob import escape, glob
from numbers import Integral
from pathlib import Path
from tempfile import mkdtemp
from threading import RLock

from omegaconf import ListConfig

from ..core.artifacts import read_json, to_jsonable, training_section
from .config import prepare_config

# Command log handlers and the Slurm environment are process-wide.
_command_lock = RLock()


@contextmanager
def _command_context():
    """Keep command file handlers and Slurm environment changes local to the call."""
    from ..commands.common import log

    handlers, propagate = log.handlers, log.propagate
    log.handlers = []
    slurm = {key: os.environ.get(key) for key in ("SLURM_NTASKS", "SLURM_JOB_NAME")}
    try:
        yield
    finally:
        for handler in log.handlers:
            handler.close()
        log.handlers, log.propagate = handlers, propagate
        for key, value in slurm.items():
            if value is not None:
                os.environ[key] = value


def _stamp(path):
    """Detect newly written or atomically replaced files in a reused run directory."""
    try:
        stat = path.stat()
    except FileNotFoundError:
        return None
    return stat.st_ino, stat.st_mtime_ns, stat.st_size


def _training(config, temporary):
    from ..commands.train import run_tmp_train_config, run_train_config

    root = Path(config.run_path)
    manifest = root / "manifest.json"
    compiled = root / "compiled_model.pt"
    # A common input filename is also the default output snapshot name.
    # Refuse to truncate it or another run's training files during startup.
    targets = [root / "config.yaml", root / "training.log"]
    if config.get("deploy_model"):
        targets.append(compiled)
    if temporary:
        targets.append(root / "best_model.pth")
    _require_new(targets)
    previous, deployed = _stamp(manifest), _stamp(compiled)
    runner = run_tmp_train_config if temporary else run_train_config
    runner(config)
    if not manifest.is_file() or _stamp(manifest) == previous:
        raise RuntimeError(f"Training did not write a new manifest at {manifest}")
    metadata = read_json(manifest)
    training = training_section(metadata, backend=config.training_backend)
    if training.get("status") != "completed":
        raise RuntimeError(f"Missing or incomplete training record in {manifest}")
    artifacts = {"manifest": manifest}
    for key, path in training["artifacts"].items():
        if path and (root / path).is_file():
            artifacts[key] = (root / path).resolve()
    if compiled.is_file() and _stamp(compiled) != deployed:
        artifacts["compiled_model"] = compiled
    return dict(
        backend=config.training_backend, training=training, metrics=training["metrics"],
        best_checkpoint=artifacts.get("best_checkpoint"), last_checkpoint=artifacts.get("last_checkpoint"),
        artifacts=artifacts,
        **{k: metadata[k] for k in ("bucketing", "bucket_utilization", "epoch_seconds", "compilation_cache")
           if k in metadata},
    )


def _require_new(paths):
    for path in paths:
        if path.exists() or path.is_symlink():
            raise FileExistsError(f"Output already exists: {path}. Choose a new output directory.")


def _simulation_outputs(config):
    """Include callback paths such as trajectory_sys{i}.traj, even for one system."""
    root = Path(config.run_path)
    yield "config", root / "config.yaml"
    yield "log", root / "simulation.log"
    simulator = config.simulator
    engine = simulator.get("engine") or {}
    if engine.get("outputs"):
        for key, path in engine.outputs.items():
            if path and key != "raw_dir":
                yield key, root / path
    for callback in simulator.get("callbacks") or []:
        target = callback.get("_target_", "").split(".")[-1]
        if target == "TrajectoryWriter":
            path = callback.path
            if callback.get("per_system"):
                if "{i}" not in path:
                    base = Path(path)
                    path = str(base.with_name(base.stem + "_sys{i}" + (base.suffix or ".traj")))
                batch = simulator.get("batch")
                if batch is None:
                    batch = any(isinstance(item, ListConfig) and len(item) > 1 for item in
                                (simulator.get("init_traj"), simulator.get("start_index")))
                if batch:
                    for name in sorted(glob(escape(path).replace("{i}", "[0-9]*"))):
                        yield "trajectories", Path(name)
                else:
                    yield "trajectories", Path(path.format(i=0))
            else:
                yield "trajectories", Path(path)
        elif target == "SimulationSummaryWriter":
            yield "summary", Path(callback.get("path", "simulation_summary.json"))
        if target == "ThermoWithUncertainty":
            save_path = callback.get("save_path", "warning_struct.traj")
            if save_path:
                yield "uncertain_set", Path(save_path)


def _simulation(config):
    from ..commands.simulate import run_simulate_config

    _require_new(path for _, path in _simulation_outputs(config))
    declared = {key: Path(path) for key, path in (config.get("outputs") or {}).items()
                if path and key != "raw_dir"}
    before = {path: _stamp(path) for path in declared.values()}
    result = run_simulate_config(config)
    artifacts = {key: path for key, path in declared.items()
                 if path.is_file() and _stamp(path) != before[path]}
    for key, path in _simulation_outputs(config):
        if path.is_file():
            if key == "trajectories":
                artifacts.setdefault(key, []).append(path.resolve())
            else:
                artifacts[key] = path.resolve()
    if len(artifacts.get("trajectories", [])) == 1:
        artifacts.setdefault("pool_set", artifacts["trajectories"][0])
    return dict(result, artifacts=artifacts)


def _execute(command, config, *, model=None):
    config.run_path = str(Path(config.run_path).expanduser().resolve())
    with _command_lock, _command_context():
        if command in ("train", "tmptrain"):
            result = _training(config, command == "tmptrain")
        elif command == "simulate":
            result = _simulation(config)
        elif command == "label":
            from ..commands.label import run_label_config

            root = Path(config.run_path)
            if not (root / "dft_structures.db").is_file():
                _require_new([root / "config.yaml", root / "labelling.log"])
            result = run_label_config(config)
        else:
            from ..commands.select import run_select_config, selection_outputs

            if config.compute_features_only and not config.save_features:
                config.save_features = True
            outputs = selection_outputs(config)
            if len({path.resolve() for path in outputs.values()}) != len(outputs):
                raise ValueError("Selection outputs must use distinct paths")
            _require_new(outputs.values())
            result = run_select_config(config, model=model)
    artifacts = result["artifacts"]
    artifacts["config"] = Path(config.run_path) / "config.yaml"
    result["artifacts"] = {
        key: value if isinstance(value, list) else Path(value).resolve()
        for key, value in artifacts.items() if value
    }
    if command in ("select", "extract_features"):
        result["features"] = result["artifacts"].get("features")
    return to_jsonable(dict(ok=True, status="completed", command=command, run_path=config.run_path, **result))


def run_operation(command, cfg=None, overrides=None) -> dict:
    """Run a config-driven operation with the same overrides as the corresponding CLI."""
    if command not in ("train", "tmptrain", "simulate", "label", "select"):
        raise ValueError(f"Unsupported operation {command!r}")
    return _execute(command, prepare_config(command, cfg, overrides))


def train(cfg=None, *, overrides=None, temporary=False) -> dict:
    """Fit a model and report checkpoint paths and metrics from the training manifest."""
    return run_operation("tmptrain" if temporary else "train", cfg, overrides)


def simulate(cfg=None, *, overrides=None) -> dict:
    """Run one simulator in a fresh run directory and report its output files."""
    return run_operation("simulate", cfg, overrides)


def label(cfg=None, *, overrides=None) -> dict:
    """Run the configured annotator, including any external calculator it starts."""
    return run_operation("label", cfg, overrides)


def _selection(model, data, *, budget, method, device, out, cfg, overrides):
    config = prepare_config("select", cfg, overrides)
    config.pool_set = os.fspath(data)
    config.data_url = None
    config.device = str(device)
    if isinstance(model, (str, os.PathLike)):
        config.model_path = os.fspath(model)
        model = None
    elif isinstance(model, (list, tuple)) and all(isinstance(m, (str, os.PathLike)) for m in model):
        config.model_path = [os.fspath(m) for m in model]
        model = None
    else:
        config.model_path = None

    if out is not None:
        config.run_path = os.fspath(out)
    elif config.run_path == ".":
        config.run_path = mkdtemp(prefix="curator-select-")
    config.compute_features_only = budget is None
    if budget is not None:
        config.select_batch_size = int(budget)
        if method is not None:
            config.method = method
    command = "extract_features" if budget is None else "select"
    return _execute(command, config, model=model)


def select(model, data, *, budget, method=None, device="cpu", out=None, cfg=None, overrides=None) -> dict:
    """Select original frame indices from a trajectory with a Torch model or model path.

    Explicit arguments take precedence over cfg and overrides. Use fresh output
    paths. Without out or a configured run path, artifacts go to a temporary directory.
    """
    if isinstance(budget, bool) or not isinstance(budget, Integral) or budget <= 0:
        raise ValueError("budget must be a positive integer")
    return _selection(model, data, budget=budget, method=method, device=device, out=out, cfg=cfg, overrides=overrides)


def extract_features(model, data, *, device="cpu", out=None, cfg=None, overrides=None) -> dict:
    """Export a trajectory's features to HDF5 without selecting any frames.

    Under the same output-directory rules as select(), the default file is
    features.h5. The returned features value is the absolute path to the store.
    """
    return _selection(model, data, budget=None, method=None, device=device, out=out, cfg=cfg, overrides=overrides)
