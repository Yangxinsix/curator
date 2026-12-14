from typing import List, Optional

from ..api.export import _CONVERSION_SUFFIXES, convert_checkpoint
from .common import argcomplete, prepare_cli_environment
from .tool_io import ArgumentParser, run_cli


def _convert_parse_args(argv: Optional[List[str]] = None):
    parser = ArgumentParser(
        description="Convert model checkpoints between Curator and external formats, or change Curator model structure.",
        fromfile_prefix_chars="+",
    )
    parser.add_argument("ckpt_path", metavar="INPUT_FILE", type=str, help="Path to a MACE or Curator checkpoint to convert")
    parser.add_argument("--json", action="store_true", help="Emit a single JSON result on stdout.")
    parser.add_argument("--dry-run", action="store_true", help="Preview conversion without loading weights or writing files.")
    parser.add_argument("--mode", help="Conversion mode, equivalent to one flag. Legacy default is mace-to-curator.")
    parser.add_argument("-o", "--output", "--out", type=str, help="Output path for the converted checkpoint (default: alongside input with _converted suffix)")
    parser.add_argument("--device", type=str, default="cpu", help="Device for loading the checkpoint; defaults to CPU so conversion works without GPUs")
    parser.add_argument("-u", "--update", action="store_true", help="Update an old CURATOR checkpoint by rebuilding the stored model.")
    parser.add_argument(
        "--upgrade-energy-scaling", action="store_true",
        help="Save a v1 potential. Explicitly compare historical main v0 inference with v1 on the same input.",
    )
    parser.add_argument("--comparison-data", help="ASE trajectory for --upgrade-energy-scaling, e.g. example/LiFePO4.traj@0:4")
    parser.add_argument("--comparison-report", help="Output JSON for the v0/v1 comparison.")
    parser.add_argument("--comparison-cutoff", type=float, help="Neighbor radius if unavailable in the potential.")
    parser.add_argument("--e3nn-to-cueq", action="store_true", help="Convert a Curator e3nn model checkpoint to cuequivariance backend.")
    parser.add_argument("--cueq-to-e3nn", action="store_true", help="Convert a Curator cuequivariance model checkpoint back to e3nn backend.")
    parser.add_argument("--mace-to-curator", action="store_true", help="Convert an original MACE checkpoint to a Curator MACE checkpoint.")
    parser.add_argument("--curator-to-mace", action="store_true", help="Convert a Curator MACE checkpoint back to an original MACE checkpoint.")
    parser.add_argument("--single-to-multi", action="store_true", help="Convert a Curator single-domain model to MultiDomainPotential.")
    parser.add_argument(
        "--multi-to-single",
        action="store_true",
        help="Convert a Curator multi-domain model to single-domain. If multiple domains are selected, keep only those domains.",
    )
    parser.add_argument(
        "--domains",
        nargs="*",
        default=None,
        help="Domains to keep for --multi-to-single. Accepts names or positional indices, e.g. --domains replay lifepo4 or --domains 0,1.",
    )
    if argcomplete:
        argcomplete.autocomplete(parser)
    return parser.parse_args(argv)


def _parse_domain_selectors(domains):
    selectors = []
    for value in domains or ():
        for part in str(value).split(","):
            token = part.strip()
            if token:
                try:
                    selectors.append(int(token))
                except ValueError:
                    selectors.append(token)
    return selectors or None


def convert_main(argv: Optional[List[str]] = None) -> int:
    args = _convert_parse_args(argv)

    def convert():
        modes = [name for name in _CONVERSION_SUFFIXES if getattr(args, name.replace("-", "_"))]
        if args.mode is not None:
            modes.append(args.mode)
        if len(modes) > 1:
            raise ValueError("Choose only one conversion mode at a time.")
        if not args.dry_run and not args.json:
            prepare_cli_environment()
        return convert_checkpoint(
            args.ckpt_path,
            # Keep the original command's implicit MACE conversion for existing scripts.
            mode=modes[0] if modes else "mace-to-curator",
            out=args.output,
            device=args.device,
            domains=_parse_domain_selectors(args.domains),
            comparison_data=args.comparison_data,
            comparison_report=args.comparison_report,
            comparison_cutoff=args.comparison_cutoff,
            dry_run=args.dry_run,
        )

    if args.json or args.dry_run:
        return run_cli(convert, json_output=args.json)
    result = convert()
    artifacts = result["artifacts"]
    if "comparison_report" in artifacts:
        print(f"Scaling v0/v1 comparison saved to {artifacts['comparison_report']}")
        print(result["warning"])
    print(f"Converted checkpoint saved to {artifacts['model']}")
    return 0
