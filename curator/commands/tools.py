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
    buckets = sub.add_parser(
        "buckets", help="Preview graph buckets for the selected frames",
        description="Count directed neighbors on CPU for all selected frames without splitting train and validation.",
    )
    buckets.add_argument("datapath", metavar="DATA", nargs="+", help="ASE or Curator SQLite file, optionally @slice")
    buckets.add_argument("--batch-size", type=int, default=8, help="Maximum frames per batch (default 8)")
    buckets.add_argument("--cutoff", type=float, default=5.0, help="Neighbor cutoff in angstroms (default 5)")
    buckets.add_argument("--max-buckets", type=int, default=6, help="Maximum graph shapes (default 6)")
    buckets.add_argument("--target-utilization", type=float, default=0.85, help="Desired utilization (default 0.85)")
    buckets.add_argument("--max-atoms-per-batch", type=int)
    buckets.add_argument("--max-edges-per-batch", type=int, help="Maximum directed edges per batch")
    buckets.add_argument("--bucket-by-pbc", action="store_true", help="Group by periodic axes")
    buckets.add_argument("--bucket-width", type=int, help="Group by atom count in bins of this width")
    buckets.add_argument("--max-neighbors", type=int, help="Limit neighbors per atom before counting edges")
    models = sub.add_parser("models", help="List available foundation model specifications offline")
    models.add_argument("--elements", nargs="+")
    models.add_argument("--backend")
    model = sub.add_parser("model", help="Inspect a model ID, checkpoint, run, LAMMPS package or CDESC file")
    model.add_argument("model")
    model.add_argument("--load", action="store_true", help="Load trusted local weights for a deeper probe")
    for command in (dataset, buckets, models, model):
        command.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)

    def inspect():
        if args.kind == "dataset":
            return api.inspect_dataset(args.data, limit=None if args.all else args.limit)
        if args.kind == "buckets":
            return api.plan_buckets(**{k: v for k, v in vars(args).items() if k not in ("kind", "json")})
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
    if command == "train" and "--tune-buckets" in args:
        return _tune_buckets(args)
    if "-h" in args or "--help" in args:
        if command == "train":
            print("Use curator-train --tune-buckets --help to compare automatic bucket policies.")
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


def _tune_buckets(argv):
    def numbers(value):
        return [int(n) for n in value.split(",")]

    parser = ArgumentParser(description="Compare automatic bucket policies in serial one-device training runs.")
    parser.add_argument("--tune-buckets", action="store_true", help="Run one trial per candidate")
    parser.add_argument("--out", required=True, help="New directory for trial runs and tuning.json")
    parser.add_argument("--batch-sizes", type=numbers, help="Comma-separated sizes, defaults to data.batch_size")
    parser.add_argument("--max-buckets", type=numbers, help="Comma-separated limits, defaults to 1 and configured limit")
    parser.add_argument("--include-baseline", action="store_true", help="Also try the default batching policy at each size")
    parser.add_argument("--epochs", type=int, default=3, help="Full epochs per trial, including one warm-up")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--max-peak-mib", type=int, help="Filter by measured peak GPU allocation after each trial")
    parser.add_argument("--dry-run", action="store_true", help="Preview candidates without starting workers")
    parser.add_argument("--json", action="store_true")
    parser.add_argument("overrides", nargs="*", help="cfg=FILE and training overrides")
    parser.json_output = "--json" in argv
    namespace, unknown = parser.parse_known_intermixed_args(argv)
    if unknown:
        parser.json_output = "--json" in argv
        parser.error("unrecognized arguments: " + " ".join(unknown))
    args = vars(namespace)
    args.pop("tune_buckets")
    json_output = args.pop("json")

    def execute():
        files = [v[4:] for v in args["overrides"] if v.startswith("cfg=")]
        if len(files) > 1:
            raise ValueError("Supply cfg=FILE once")
        args["overrides"] = [v for v in args["overrides"] if not v.startswith("cfg=")]
        return api.tune_buckets(files[0] if files else None, **args)

    return run_cli(execute, json_output=json_output)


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
