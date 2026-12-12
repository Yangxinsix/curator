import argparse
import logging
import os
import socket
import sys
from typing import List, Optional

from omegaconf import DictConfig, ListConfig, OmegaConf

from .common import (
    argcomplete,
    configure_cli_logger,
    ensure_resolvers,
    log,
    prepare_cli_environment,
    prepare_run_path,
)
from .deploy import deploy
from .hydra_entrypoints import evaluate
from ..config_utils import command_config


def run_evaluate_config(config: DictConfig):
    prepare_cli_environment()
    ensure_resolvers()
    config = command_config(config, "evaluate")
    if config.get("training_backend") == "jax":
        from ..backends.jax import runner

        return runner.evaluate(config)

    import torch
    from hydra.utils import instantiate

    from ..model import EnsembleModel
    from ..utils import load_models

    if config.model_path is None or config.datapath is None:
        raise RuntimeError("Both model_path and datapath are required for evaluation.")
    prepare_run_path(config.run_path)

    OmegaConf.save(config, f"{config.run_path}/config.yaml", resolve=False)
    configure_cli_logger(
        log,
        os.path.join(config.run_path, "predict.log"),
        logging.Formatter("%(asctime)s - %(levelname)7s - %(message)s"),
        stream=True,
    )
    log.debug("Running on host: " + str(socket.gethostname()))
    log.info("Evaluating datapath=%s", config.datapath)
    log.info("Evaluating model_path=%s", config.model_path)
    if isinstance(config.device, str) and config.device.startswith("cuda"):
        try:
            cuda_ok = torch.cuda.is_available()
        except Exception:
            log.warning("CUDA check failed; falling back to CPU.")
            config.device = "cpu"
        else:
            if not cuda_ok:
                log.warning("CUDA not available; falling back to CPU.")
                config.device = "cpu"

    log.debug("Using model from <{}>".format(config.model_path))
    if config.deploy is not None:
        model = deploy(
            config.model_path,
            load_weights_only=config.deploy.load_weights_only,
            uncertainty_spec=OmegaConf.select(config, "deploy.uncertainty", default=None),
            return_model=True,
            device=config.device,
        )
    else:
        model = load_models(config.model_path, config.device)
        model = EnsembleModel(model) if len(model) > 1 else model[0]

    evaluator = instantiate(config.evaluator, model=model)
    paths = list(config.datapath) if isinstance(config.datapath, ListConfig) else config.datapath
    evaluator.evaluate(paths)


def evaluate_main(argv: Optional[List[str]] = None):
    prepare_cli_environment()

    def _is_hydra_args(args: List[str]) -> bool:
        argparse_flags = {
            "--domain", "--properties", "--training-backend", "-d", "--data", "-m", "--model", "--device", "--out", "--no-plot",
            "--save-data", "--batch-size", "--num-workers", "--pin-memory",
            "--benchmark", "--benchmark-warmup-batches",
        }
        if any(arg.split("=", 1)[0] in argparse_flags for arg in args):
            return False
        if any(arg.startswith("--") for arg in args):
            return True
        for arg in args:
            if not arg:
                continue
            if arg.startswith(("+", "~")):
                return True
            if "=" in arg and not arg.startswith("-") and not (":" in arg and "?" in arg):
                return True
        return False

    def _parse_args(args: Optional[List[str]] = None):
        parser = argparse.ArgumentParser(
            description="Evaluate a Curator model on a dataset",
            fromfile_prefix_chars="+",
        )
        parser.add_argument("dataset", nargs="?", help="Dataset path (extxyz/xyz/traj); optional if --data is set")
        parser.add_argument("model", nargs="?", help="Model checkpoint/run directory; optional if --model is set")
        parser.add_argument("-d", "--data", dest="datapath", nargs="+", help="Dataset path(s)")
        parser.add_argument("-m", "--model", dest="model_path", nargs="+", help="Model checkpoint or run directory path(s)")
        parser.add_argument("--training-backend", choices=["torch", "jax"], default="torch")
        parser.add_argument("--domain", help="Readout name for a multi-domain JAX model")
        parser.add_argument("--properties", nargs="+", help="JAX observables to evaluate")
        parser.add_argument("--device", type=str, default=None, help="Device for evaluation (Torch defaults to cuda, JAX to cpu)")
        parser.add_argument("--out", type=str, default="evaluate", help="Base output directory (default: ./evaluate)")
        parser.add_argument("--no-plot", action="store_true", help="Disable plotting")
        parser.add_argument("--save-data", action="store_true", help="Save raw predictions/targets to results.npz")
        parser.add_argument("--batch-size", type=int, default=8, help="Batch size for evaluation (default: 8)")
        parser.add_argument("--num-workers", type=int, default=0, help="DataLoader workers (default: 0)")
        parser.add_argument("--pin-memory", action="store_true", help="Enable DataLoader pin_memory")
        parser.add_argument("--benchmark", action="store_true", help="Measure synchronized model throughput")
        parser.add_argument("--benchmark-warmup-batches", type=int, default=3, help="Warmup batches excluded from throughput")
        if argcomplete:
            argcomplete.autocomplete(parser)
        return parser.parse_args(args)

    if argv is None:
        argv = sys.argv[1:]
    if _is_hydra_args(argv):
        return evaluate()
    args = _parse_args(argv)

    ensure_resolvers()
    if args.training_backend != "jax" and (args.domain or args.properties):
        raise ValueError("--domain and --properties require --training-backend jax")

    datapath = args.datapath or args.dataset
    model_path = args.model_path or args.model
    if datapath is None or model_path is None:
        raise RuntimeError("Both dataset and model are required for evaluation.")

    from ..config_utils import read_user_config

    # Both CLI styles and Python use the same backend dispatch, device fallback,
    # reader and result writer. Keep the argparse output directory convention.
    cfg = read_user_config({
        "training_backend": args.training_backend,
        "jax": {"domain": args.domain, "properties": args.properties or []},
        "device": args.device,
        "run_path": args.out,
        "datapath": datapath,
        "model_path": model_path,
        "evaluator": {
            "output_dir": args.out,
            "batch_size": args.batch_size,
            "save_data": args.save_data,
            "benchmark": args.benchmark,
            "benchmark_warmup_batches": args.benchmark_warmup_batches,
            "plot_figure": args.training_backend == "torch" and not args.no_plot,
            "num_workers": args.num_workers,
            "pin_memory": args.pin_memory,
        },
    }, config_name="evaluate")
    run_evaluate_config(cfg)
