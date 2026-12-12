"""Console entry points for the public Curator API."""
from __future__ import annotations

import sys

from .. import api
from .tool_io import ArgumentParser, run_cli


def doctor_main(argv=None):
    parser = ArgumentParser(description="Inspect the interpreter, backends and Curator launchers.")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    return run_cli(api.doctor, json_output=args.json)


def inspect_main(argv=None):
    parser = ArgumentParser(description="Inspect data, local models or the offline model registry.")
    sub = parser.add_subparsers(dest="kind", required=True)
    dataset = sub.add_parser("dataset", help="Summarize a trajectory without running a calculator")
    dataset.add_argument("data", help="ASE file, optionally suffixed by @start:stop:step")
    size = dataset.add_mutually_exclusive_group()
    size.add_argument("--limit", type=int, default=100, help="Maximum number of frames (default 100)")
    size.add_argument("--all", action="store_true", help="Inspect the entire input")
    models = sub.add_parser("models", help="List available foundation model specifications offline")
    models.add_argument("--elements", nargs="+")
    models.add_argument("--backend")
    model = sub.add_parser("model", help="Inspect a model identifier, checkpoint or training run")
    model.add_argument("model")
    model.add_argument("--load", action="store_true", help="Load trusted local weights for a deeper probe")
    for command in (dataset, models, model):
        command.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)

    def inspect():
        if args.kind == "dataset":
            return api.inspect_dataset(args.data, limit=None if args.all else args.limit)
        if args.kind == "models":
            return api.list_models(elements=args.elements, backend=args.backend)
        return api.inspect_model(args.model, load=args.load)

    return run_cli(inspect, json_output=args.json)


def predict_main(argv=None):
    parser = ArgumentParser(description="Predict properties of unlabeled ASE structures.")
    parser.add_argument("-m", "--model", required=True, help="Trusted model or training directory")
    parser.add_argument("-d", "--data", required=True, help="ASE file, optionally with @slice")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--properties", nargs="+", help="Default: energy forces")
    parser.add_argument("--cutoff", type=float, help="Neighbor cutoff in angstroms")
    parser.add_argument("--limit", type=int, help="Maximum number of input frames")
    parser.add_argument("--out", help="Stream predictions.jsonl into this directory")
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="Show inputs without loading a model")
    options = vars(parser.parse_args(argv))
    json_output = options.pop("json")
    return run_cli(lambda: api.predict(**options), json_output=json_output)


def _configured(command, argv=None):
    """Leave the native Hydra path intact for ordinary runs, help and multirun."""
    args = list(sys.argv[1:] if argv is None else argv)
    if "-h" in args or "--help" in args:
        print("Curator options: --dry-run previews one resolved job without running it.\n"
              "                 --json writes a single result to stdout.\n"
              "Pass cfg=FILE followed by Hydra overrides such as run_path=out.\n")
    elif "--dry-run" in args or "--json" in args:
        def execute():
            cfg, overrides = None, []
            for arg in args:
                if arg in ("--json", "--dry-run"):
                    continue
                if arg.startswith("cfg="):
                    if cfg is not None:
                        raise ValueError("Supply cfg=FILE once")
                    cfg = arg[4:]
                elif arg.startswith("-"):
                    raise ValueError(f"Unexpected option {arg}. Use Hydra key=value overrides for a single job.")
                else:
                    overrides.append(arg)
            if "--dry-run" in args:
                return api.resolve_config(command, cfg, overrides)
            if command == "evaluate":
                return api.evaluate_config(api.prepare_config(command, cfg, overrides))
            from ..api.operations import run_operation

            return run_operation(command, cfg, overrides)

        return run_cli(execute, json_output="--json" in args)
    from . import hydra_entrypoints

    getattr(hydra_entrypoints, command)()


def train_main():
    return _configured("train")


def tmptrain_main():
    return _configured("tmptrain")


def simulate_main():
    return _configured("simulate")


def select_main():
    return _configured("select")


def label_main():
    return _configured("label")
