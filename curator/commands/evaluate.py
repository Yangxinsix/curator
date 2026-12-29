"""Evaluate via legacy Hydra overrides or explicit CLI options."""
import logging
import sys
from pathlib import Path
from typing import List, Optional

from omegaconf import DictConfig, OmegaConf

from .common import (
    argcomplete,
    configure_cli_logger,
    ensure_cli_stream_logger,
    ensure_resolvers,
    log,
    prepare_cli_environment,
    prepare_run_path,
)
from .hydra_entrypoints import evaluate
from .tool_io import ArgumentParser, run_cli
from ..api.config import prepare_config, resolve_config
from ..api.evaluation import evaluate_config
from ..config_utils import command_config


def run_evaluate_config(config: DictConfig):
    """Keep Hydra's legacy logging and config snapshot outside the Python API."""
    prepare_cli_environment()
    ensure_resolvers()
    config = command_config(config, "evaluate")
    if config.training_backend == "jax":
        return evaluate_config(config)
    root = Path(config.run_path).expanduser().resolve()
    prepare_run_path(root)
    config_path, log_path = root / "config.yaml", root / "predict.log"
    # A Hydra input file itself can be named config.yaml in the run directory.
    if any(path.exists() or path.is_symlink() for path in (config_path, log_path)):
        ensure_cli_stream_logger(log)
        log.warning("Preserving existing config or log in %s. Logging to the console only.", root)
        return evaluate_config(config)
    OmegaConf.save(config, config_path, resolve=False)
    configure_cli_logger(
        log, str(log_path), logging.Formatter("%(asctime)s - %(levelname)7s - %(message)s"),
        stream=True,
    )
    log.info("Evaluating datapath=%s", config.datapath)
    log.info("Evaluating model_path=%s", config.model_path)
    result = evaluate_config(config)
    result["artifacts"].update(config=str(config_path), log=str(log_path))
    return result


def _is_hydra_args(args: List[str]) -> bool:
    # Values such as best_epoch=4.ckpt and adapter:resource?key=value belong
    # to the explicit option or positional argument that precedes them.
    flags = {
        "-h", "--help", "--domain", "--properties", "--training-backend", "--wrapper-backend",
        "-d", "--data", "-m", "--model", "--device", "--out", "--no-plot",
        "--save-data", "--batch-size", "--num-workers", "--pin-memory",
        "--benchmark", "--benchmark-warmup-batches",
        "--compilation-cache-dir", "--compilation-cache-min-compile-time-secs",
    }
    if any(arg.partition("=")[0] in flags for arg in args):
        return False
    first = next((arg for arg in args if arg not in ("--json", "--dry-run")), "")
    return (
        first.startswith(("--", "+"))
        or first.startswith("~") and not first.startswith("~/")
        or "=" in first and not (":" in first and "?" in first)
    )


def _parse_args(args):
    parser = ArgumentParser(
        description="Evaluate a Curator model on a labeled dataset",
        epilog="Alternatively pass cfg=FILE and Hydra key=value overrides. Use --hydra-help for Hydra options.",
        fromfile_prefix_chars="+",
    )
    parser.add_argument("dataset", nargs="?", help="Dataset path (extxyz/xyz/traj); optional if --data is set")
    parser.add_argument("model", nargs="?", help="Model checkpoint/run directory; optional if --model is set")
    parser.add_argument("-d", "--data", dest="datapath", nargs="+", help="Dataset path(s)")
    parser.add_argument("-m", "--model", dest="model_path", nargs="+", help="Model checkpoint or run directory path(s)")
    parser.add_argument("--training-backend", choices=["torch", "jax"], default="torch")
    parser.add_argument("--wrapper-backend", choices=["auto", "e3nn", "cueq"], help="JAX MACE tensor products")
    parser.add_argument("--domain", help="Readout name for a multi-domain JAX model")
    parser.add_argument("--properties", nargs="+", help="JAX observables to evaluate")
    parser.add_argument("--compilation-cache-dir", help="Trusted local directory for the persistent JAX cache")
    parser.add_argument("--compilation-cache-min-compile-time-secs", type=float,
                        help="Minimum compilation time in seconds for JAX to cache an executable")
    parser.add_argument("--device", default=None, help="Device for evaluation (Torch defaults to cuda, JAX to cpu)")
    parser.add_argument("--out", default="evaluate", help="Base output directory (default: ./evaluate)")
    parser.add_argument("--no-plot", action="store_true", help="Disable plotting")
    parser.add_argument("--save-data", action="store_true", help="Save raw predictions/targets to results.npz")
    parser.add_argument("--batch-size", type=int, default=8, help="Batch size for evaluation (default: 8)")
    parser.add_argument("--num-workers", type=int, default=0, help="DataLoader workers (default: 0)")
    parser.add_argument("--pin-memory", action="store_true", help="Enable DataLoader pin_memory")
    parser.add_argument("--benchmark", action="store_true", help="Measure synchronized model throughput")
    parser.add_argument("--benchmark-warmup-batches", type=int, default=3, help="Warmup batches excluded from throughput")
    parser.add_argument("--dry-run", action="store_true", help="Show the resolved config without loading a model")
    parser.add_argument("--json", action="store_true", help="Write one JSON result to stdout")
    if argcomplete:
        argcomplete.autocomplete(parser)
    return parser.parse_args(args)


def evaluate_main(argv: Optional[List[str]] = None):
    args = list(sys.argv[1:] if argv is None else argv)
    if _is_hydra_args(args):
        if "--dry-run" in args or "--json" in args:
            from .tools import _configured

            return _configured("evaluate", args)
        return evaluate()
    options = _parse_args(args)

    def execute():
        if options.training_backend != "jax" and options.wrapper_backend:
            raise ValueError("--wrapper-backend requires --training-backend jax")
        if options.training_backend != "jax" and (options.domain or options.properties):
            raise ValueError("--domain and --properties require --training-backend jax")
        if options.training_backend != "jax" and (options.compilation_cache_dir is not None
                                                  or options.compilation_cache_min_compile_time_secs is not None):
            raise ValueError("--compilation-cache-dir and --compilation-cache-min-compile-time-secs "
                             "require --training-backend jax")
        config = {
            "training_backend": options.training_backend,
            "wrapper": {"backend": options.wrapper_backend},
            "jax": {
                "domain": options.domain, "properties": options.properties or [],
                "compilation_cache_dir": options.compilation_cache_dir,
                "compilation_cache_min_compile_time_secs": options.compilation_cache_min_compile_time_secs,
            },
            "device": options.device,
            "run_path": options.out,
            "datapath": options.datapath or options.dataset,
            "model_path": options.model_path or options.model,
            "evaluator": {
                "output_dir": options.out, "batch_size": options.batch_size,
                "save_data": options.save_data, "benchmark": options.benchmark,
                "benchmark_warmup_batches": options.benchmark_warmup_batches,
                "plot_figure": options.training_backend == "torch" and not options.no_plot,
                "num_workers": options.num_workers, "pin_memory": options.pin_memory,
            },
        }
        if options.dry_run:
            return resolve_config("evaluate", config)
        if not config["datapath"] or not config["model_path"]:
            raise ValueError("Both dataset and model are required for evaluation")
        cfg = prepare_config("evaluate", config)
        return evaluate_config(cfg) if options.json else run_evaluate_config(cfg)

    if options.json or options.dry_run:
        return run_cli(execute, json_output=options.json)
    execute()
