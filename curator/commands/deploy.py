import argparse
from pathlib import Path
from typing import Any, List, Mapping, Optional, Union

from omegaconf import DictConfig, OmegaConf

from .common import (
    argcomplete,
    ensure_cli_stream_logger,
    ensure_resolvers,
    ensure_torch_safe_globals,
    log,
    prepare_cli_environment,
)
from .tool_io import ArgumentParser, run_cli


def _as_plain_mapping(spec: Optional[Any]) -> dict:
    if spec is None:
        return {}
    if isinstance(spec, DictConfig):
        spec = OmegaConf.to_container(spec, resolve=False)
    if not isinstance(spec, Mapping):
        raise TypeError(f"deploy.uncertainty must be a mapping, got {type(spec)}")
    return dict(spec)


def _resolve_target_path(
    target_path: str, *, lammps_mliap: bool, python_object: bool = False, lammps_desc: bool = False,
) -> str:
    if lammps_desc and target_path == "compiled_model.pt":
        return "curator_desc_model.cdesc"
    if python_object and target_path == "compiled_model.pt":
        return "python_model.pth"
    if lammps_mliap and target_path == "compiled_model.pt":
        return "mliap_model.pt"
    return target_path


def _check_cdesc_request(sources, uncertainty_spec, element_types) -> None:
    if len(sources) != 1 or (uncertainty_spec or {}).get("method", "none") != "none":
        raise ValueError("Raw CDESC requires one potential without uncertainty.")
    if element_types is not None:
        raise ValueError("Raw CDESC uses the trained species order. Use --target lammps for --element-types.")
    if _jax_input(sources[0]):
        raise ValueError("Raw CDESC requires a supported Torch descriptor model.")


def resolve_uncertainty_spec(
    *,
    base_spec: Optional[Any] = None,
    override_spec: Optional[Any] = None,
    method: Optional[str] = None,
    dataset: Optional[str] = None,
    lammps_mliap: bool = False,
    python_object: bool = False,
    allow_partial: bool = False,
) -> Optional[dict]:
    def merge(base: dict, override: dict) -> dict:
        merged = dict(base)
        for key, value in override.items():
            if value is None:
                continue
            if isinstance(value, Mapping) and isinstance(merged.get(key), Mapping):
                nested = dict(merged[key])
                for nested_key, nested_value in value.items():
                    if nested_value is not None:
                        nested[nested_key] = nested_value
                merged[key] = nested
            else:
                merged[key] = value
        return merged

    base_plain = _as_plain_mapping(base_spec)
    override_plain = _as_plain_mapping(override_spec)

    if method is not None:
        override_plain["method"] = method

    if dataset is not None:
        override_plain["dataset"] = dataset

    merged = merge(base_plain, override_plain)
    if not merged:
        return None
    normalized_method = str(merged.get("method", "none")).strip().lower()
    if normalized_method not in {"", "none", "null", "ensemble", "mahalanobis"}:
        raise ValueError(f"Unknown uncertainty preset {normalized_method!r}.")
    if override_plain.get("dataset") and normalized_method != "mahalanobis":
        if allow_partial and "method" not in merged:
            return merged
        raise ValueError("--dataset requires --uncertainty mahalanobis or its configuration equivalent.")
    if normalized_method in ("", "none", "null"):
        return {"method": "none"}
    merged["method"] = normalized_method

    if normalized_method == "ensemble":
        merged.setdefault("output_keys", None)
        return merged

    if normalized_method == "mahalanobis":
        merged.setdefault("output_keys", None)
        maha_cfg = dict(merged.get("maha") or {})
        default_kernel = "local-full-g" if lammps_mliap or python_object else "local-gnn"
        maha_cfg.setdefault("kernel", default_kernel)
        maha_cfg.setdefault("max_structures", None)
        maha_cfg.setdefault("regularization", 1e-6)
        maha_cfg.setdefault("streaming", False)
        merged["maha"] = maha_cfg

    if not allow_partial and normalized_method == "mahalanobis" and merged.get("dataset") in (None, "", "none", "null"):
        raise ValueError(
            "Mahalanobis deploy needs a reference dataset. "
            "Pass --dataset or set deploy.uncertainty.dataset in cfg."
        )
    return merged


def _parse_args(argv: Optional[List[str]] = None):
    from ..simulate.lammps_package.manifest import BACKENDS

    parser = ArgumentParser(
        description=(
            "Export Curator checkpoints as a LAMMPS model package, "
            "a standalone TorchScript file or a Python model."
        ),
        epilog=(
            "Examples:\n"
            "  LAMMPS model package (Torch or single-domain JAX)\n"
            "    curator-deploy model.ckpt --target lammps --element-types Li O P Fe --target-path potential\n"
            "    curator-deploy jax-run --target lammps --backend jax --element-types H O --target-path potential\n"
            "    curator-deploy jax-run --target lammps --backend pjrt --max-atoms 128 --max-edges 8192\n"
            "    curator-deploy best.npz --target lammps --backend torchscript --element-types Li O P Fe\n"
            "\n"
            "  standalone pair_style curator\n"
            "    curator-deploy model.ckpt --target_path compiled_model.pt\n"
            "\n"
            "  mliap:\n"
            "    curator-deploy model.ckpt --mliap \\\n"
            "      --element-types Fe Li O P --target_path mliap_model.pt\n"
            "\n"
            "  mliap + mahalanobis:\n"
            "    curator-deploy model.ckpt --mliap \\\n"
            "      --element-types Fe Li O P --uncertainty mahalanobis \\\n"
            "      --dataset reference.traj --target_path mliap_model.pt\n"
            "\n"
            "  Python object for curator-simulate + mahalanobis:\n"
            "    curator-deploy model.ckpt --python-object \\\n"
            "      --uncertainty mahalanobis --dataset reference.traj \\\n"
            "      --target_path model_with_maha.pth\n"
            "\n"
            "  ensemble:\n"
            "    curator-deploy ckpt1.ckpt ckpt2.ckpt ckpt3.ckpt \\\n"
            "      --uncertainty ensemble --target_path compiled_ensemble.pt\n"
            "\n"
            "Notes:\n"
            "  - passing multiple INPUT_FILE values creates an EnsembleModel\n"
            "  - --mliap requires --element-types\n"
            "  - --python-object saves a torch.save model object for Python simulation callbacks\n"
            "  - --dataset is only needed for Mahalanobis\n"
            "  - use --cfg_path for advanced deploy.uncertainty settings"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        fromfile_prefix_chars="+",
    )
    parser.add_argument("model_path", metavar="INPUT_FILE", type=str, nargs="+", help="One or more checkpoint/model paths to export")
    parser.add_argument(
        "--target_path", "--target-path", "--out", "-o",
        type=str,
        default="compiled_model.pt",
        help="Output path for the exported model; if left unchanged, --mliap rewrites compiled_model.pt to mliap_model.pt",
    )
    parser.add_argument("--format", help="torchscript (default), python-object, mliap, cdesc or lammps.")
    parser.add_argument("--json", action="store_true", help="Emit a single JSON result on stdout.")
    parser.add_argument("--dry-run", action="store_true", help="Preview export without loading weights or writing files.")
    parser.add_argument("--device", type=str, default=None, help="Model loading device for export (default: cpu)")
    parser.add_argument("--load_weights_only", "--load-weights-only", action="store_true", help="Rebuild the model from config/checkpoint metadata and load weights only")
    parser.add_argument("--cfg_path", "--cfg-path", type=str, help="Optional config file; use deploy.uncertainty there for detailed deploy tuning")
    parser.add_argument("--uncertainty", type=str, choices=["none", "ensemble", "mahalanobis"], default=None, help="Convenience uncertainty preset; keep detailed tuning in cfg_path")
    parser.add_argument("--dataset", type=str, default=None, help="Reference dataset for Mahalanobis fitting; not needed for ensemble")
    parser.add_argument("--target", choices=["lammps"], help="Create a model.json deployment package")
    parser.add_argument("--backend", choices=BACKENDS,
                        help="LAMMPS executor. auto uses ML-IAP (converting JAX PaiNN to Torch). "
                             "Use jax for NPZ or pjrt for CUDA StableHLO.")
    parser.add_argument("--max-atoms", type=int, help="PJRT only. Maximum atoms per rank, including MPI ghosts.")
    parser.add_argument("--max-edges", type=int, help="PJRT only. Maximum directed edges per rank inside cutoff.")
    parser.add_argument("--head", type=int, help="Domain ID for a multi-domain ML-IAP package")
    parser.add_argument("--no-reference-fallback", action="store_true",
                        help="Omit the ML-IAP reference payload for a native CUDA package")
    parser.add_argument("--lammps-desc", action="store_true", help="Alias for --format cdesc (raw native tensor file)")
    parser.add_argument("--mliap", action="store_true", help="Export an mliap unified model instead of TorchScript pair_style curator output")
    parser.add_argument("--python-object", action="store_true", help="Save a Python torch model object instead of TorchScript; useful for curator-simulate uncertainty callbacks")
    parser.add_argument("--element-types", type=str, nargs="+", default=None, help="Element symbols in LAMMPS type order; required when --mliap is set")
    if argcomplete:
        argcomplete.autocomplete(parser)
    args = parser.parse_args(argv)
    if args.format == "lammps" and not args.target:
        args.format, args.target = None, "lammps"
    if args.target and (args.mliap or args.python_object or args.lammps_desc or args.format is not None):
        parser.error("--target lammps cannot be combined with --mliap, --lammps-desc, --python-object or --format")
    if not args.target and (args.backend or args.head is not None or args.no_reference_fallback):
        parser.error("--backend, --head and --no-reference-fallback require --target lammps")
    if args.no_reference_fallback and args.backend != "native_cuda":
        parser.error("--no-reference-fallback requires --backend native_cuda")
    return args


def _disable_internal_neighborlists(model_obj) -> int:
    from ..layer import PairwiseDistance

    disabled = 0
    for module in model_obj.modules():
        if isinstance(module, PairwiseDistance):
            module.compute_neighbor_list = False
            module.batch_nl = None
            module.compute_distance_from_R = False
            # Preserve the potential's derivative policy. Direct-force models
            # do not require a graph through the supplied edge vectors.
            disabled += 1
    return disabled


def _prepare_torchscript_model(model, *, lammps: bool = False) -> None:
    readout = getattr(getattr(model, "representation", None), "readout", None)
    if hasattr(readout, "domain_modules"):
        domain_modules = list(readout.domain_modules.values())
        if len(domain_modules) == 1:
            model.representation.readout = domain_modules[0]

    if hasattr(model, "output_modules"):
        for i, module in enumerate(model.output_modules):
            if hasattr(module, "domain_modules"):
                domain_modules = list(module.domain_modules.values())
                if len(domain_modules) == 1:
                    model.output_modules[i] = domain_modules[0]

    _prepare_energy_outputs(model, lammps=lammps)


def _prepare_energy_outputs(model, *, lammps: bool) -> None:
    """Expose strain derivatives from the same edge gradient as the forces."""
    from ..data import properties as p
    from ..layer import GradientOutput, Strain
    from ..model import NeuralNetworkPotential

    if not isinstance(model, NeuralNetworkPotential):
        if lammps:
            raise ValueError("LAMMPS TorchScript requires a single Curator potential.")
        return
    gradients = [m for m in model.output_modules if isinstance(m, GradientOutput)]
    gradient = gradients[0] if len(gradients) == 1 else None
    if gradient is None or not gradient.grad_on_edge_diff or gradient.compute_edge_forces_only:
        if lammps:
            raise ValueError("LAMMPS TorchScript requires conservative edge gradients.")
        return
    if model.energy_derivative_scaling_version != 1:
        if lammps:
            raise ValueError("LAMMPS TorchScript requires energy derivative scaling version 1.")
        log.warning("Legacy derivative scaling prevents automatic virial export.")
        return

    if lammps:
        if any(hasattr(m, "domain_modules") for m in model.modules()):
            raise ValueError("Select a single domain before exporting LAMMPS TorchScript.")
        if p.energy not in model.model_outputs:
            raise ValueError("LAMMPS TorchScript requires an energy output.")
        # LAMMPS supplies image-corrected edge vectors, without a cell or positions.
        # It computes pressure from the global virial with its own volume.
        for i in reversed(range(len(model.input_modules))):
            if isinstance(model.input_modules[i], Strain):
                del model.input_modules[i]
        gradient.model_outputs = [k for k in gradient.model_outputs if k != p.stress]
        model.model_outputs = [k for k in model.model_outputs if k != p.stress]
        if p.forces not in gradient.model_outputs:
            gradient.model_outputs.append(p.forces)

        # Descriptor models already write atomic_energy. AtomwiseNN can omit
        # the local values unless requested before calibration and reduction.
        readout = getattr(model.representation, "readout", None)
        if hasattr(readout, "per_atom_flags"):
            for i, key in enumerate(readout.model_outputs):
                if key == p.energy:
                    if readout.aggregation_modes[i] != "sum":
                        raise ValueError("LAMMPS atomic energies must sum to the total energy.")
                    readout.per_atom_flags[i] = True
                    readout.per_atom_keys[i] = p.atomic_energy
        if p.atomic_energy not in model.model_outputs:
            model.model_outputs.append(p.atomic_energy)
    elif (
        p.energy not in model.model_outputs or p.forces not in model.model_outputs
        or p.forces not in gradient.model_outputs or p.virial in model.model_outputs
    ):
        return

    if p.virial not in gradient.model_outputs:
        gradient.model_outputs.append(p.virial)
    # Rebind the energy scale *after* selecting derivatives, including for
    # checkpoints with the rescale module before the gradient module.
    model.collect_outputs()


def _compile_torchscript(model, uncertainty_spec, *, lammps: bool):
    from e3nn.util.jit import script

    from ..simulate.uncertainty._deploy import prepare_deploy_uncertainty

    _prepare_torchscript_model(model, lammps=lammps)
    prepare_deploy_uncertainty(model, uncertainty_spec, lammps_mliap=False)
    return script(model.eval())


def prepare_lammps_torchscript(model, *, uncertainty_spec=None):
    """Prepare an eager model in place for a LAMMPS package and its graph probe."""
    from ..simulate.lammps_package.export import require_conservative_forces

    require_conservative_forces(model)
    _disable_internal_neighborlists(model)
    scripted = _compile_torchscript(model, uncertainty_spec, lammps=True)
    return scripted, list(model.model_outputs)


def deploy_cli() -> int:
    result = deploy_main()
    return 0 if isinstance(result, Path) else result


def deploy_main(argv: Optional[List[str]] = None) -> Union[int, Path]:
    args = _parse_args(argv)

    def export():
        from ..api.export import deploy as export_model

        formats = [name for name, enabled in (
            (args.format, args.format is not None), ("mliap", args.mliap),
            ("python-object", args.python_object), ("cdesc", args.lammps_desc),
        ) if enabled]
        if len(formats) > 1:
            raise ValueError("Choose only one of --format, --mliap, --lammps-desc or --python-object.")
        if not args.dry_run and not args.json:
            prepare_cli_environment()
            ensure_cli_stream_logger(log)
        return export_model(
            args.model_path,
            backend=args.backend or "auto",
            head=args.head,
            reference_fallback=not args.no_reference_fallback,
            max_atoms=args.max_atoms, max_edges=args.max_edges,
            format=args.target or (formats[0] if formats else "torchscript"),
            out=args.target_path,
            device=args.device or "cpu",
            load_weights_only=args.load_weights_only,
            cfg_path=args.cfg_path,
            element_types=args.element_types,
            uncertainty=args.uncertainty,
            dataset=args.dataset,
            dry_run=args.dry_run,
        )

    if args.json or args.dry_run:
        return run_cli(export, json_output=args.json)
    result = export()
    print(f"Deploy succeeded: type={result['format']} output={result['artifacts']['model']}")
    if result["format"] == "lammps":
        return Path(result["artifacts"]["model"])
    return 0


def _jax_input(source) -> bool:
    if not isinstance(source, (str, Path)):
        return False
    path = Path(source).expanduser()
    return path.suffix == ".npz" or (path.is_dir() and any((path / "checkpoints").glob("*.npz")))


def _check_jax_source(sources, load_weights_only):
    if len(sources) != 1 or load_weights_only:
        raise ValueError("JAX deployment expects one JAX checkpoint or run, without --load_weights_only.")
    source = sources[0]
    if not isinstance(source, (str, Path)) or not (
        Path(source).suffix == ".npz" or Path(source).expanduser().is_dir()
    ):
        raise ValueError("JAX deployment requires a JAX run directory or .npz checkpoint.")


def _load_jax_potential(source):
    """Use the same EMA and calibration as curator-jax-convert on the CPU."""
    import jax

    from ..backends.jax.interop import load_for_torch, to_torch
    from ..backends.jax.models import enable_x64

    with enable_x64(), jax.default_device(jax.devices("cpu")[0]):
        return to_torch(*load_for_torch(source, require_full_neighbors=True))


def deploy(
    model_path: Union[str, list],
    target_path: str = "compiled_model.pt",
    load_weights_only: bool = False,
    cfg_path: Optional[Union[str, DictConfig]] = None,
    return_model: bool = False,
    lammps_mliap: bool = False,
    python_object: bool = False,
    element_types: Optional[List[str]] = None,
    uncertainty_spec: Optional[dict] = None,
    device: Optional[str] = None,
    *,
    target: Optional[str] = None,
    backend: str = "auto",
    head: Optional[int] = None,
    reference_fallback: bool = True,
    replace_manifest: bool = True,
    lammps_desc: bool = False,
    max_atoms: Optional[int] = None,
    max_edges: Optional[int] = None,
):
    from ..simulate.lammps_package.manifest import JAX_BACKENDS, deployment_capacities

    ensure_resolvers()
    package = target == "lammps"
    if target is not None and not package:
        raise ValueError(f"Unknown deploy target {target!r}")
    if package and (lammps_mliap or python_object or lammps_desc or return_model):
        raise ValueError("LAMMPS package deployment returns the manifest path and requires no legacy flags.")
    if not package and (backend != "auto" or head is not None or not reference_fallback):
        raise ValueError("A deployment backend, head or reference fallback requires target='lammps'.")
    capacities = deployment_capacities(backend, max_atoms, max_edges)
    jax_package = backend in JAX_BACKENDS
    if not reference_fallback and backend != "native_cuda":
        raise ValueError("Only native_cuda deployments support disabling reference fallback.")
    if package and target_path == "compiled_model.pt":
        target_path = "lammps_model"
    if sum((python_object, lammps_mliap, lammps_desc)) > 1:
        raise ValueError("Choose only one of python_object, lammps_mliap and lammps_desc.")

    target_path = _resolve_target_path(
        target_path, lammps_mliap=lammps_mliap, python_object=python_object, lammps_desc=lammps_desc,
    )

    cfg = None
    cfg_uncertainty_spec = None
    if cfg_path is not None:
        from ..config_utils import command_config, read_user_config

        if isinstance(cfg_path, DictConfig):
            cfg = cfg_path if jax_package else command_config(cfg_path, "train")
        else:
            cfg = read_user_config(cfg_path, config_name="train", prune_targets=not jax_package)
        cfg_uncertainty_spec = OmegaConf.select(cfg, "deploy.uncertainty", default=None)

    uncertainty_spec = resolve_uncertainty_spec(
        base_spec=cfg_uncertainty_spec,
        override_spec=uncertainty_spec,
        lammps_mliap=lammps_mliap or package,
        python_object=python_object,
    )

    sources = model_path if isinstance(model_path, (list, tuple)) else [model_path]
    if lammps_desc:
        _check_cdesc_request(sources, uncertainty_spec, element_types)
    uncertainty_method = str((uncertainty_spec or {}).get("method", "none")).strip().lower()
    if jax_package or (package and any(_jax_input(source) for source in sources)):
        _check_jax_source(sources, load_weights_only)
        model = sources[0] if jax_package else _load_jax_potential(sources[0])
    else:
        ensure_torch_safe_globals()
        from ..model import EnsembleModel
        from ..utils import load_models

        models = load_models(
            model_path, device="cpu" if (package or lammps_desc) and device is None else device,
            load_compiled=False, load_weights_only=load_weights_only, cfg=cfg,
            require_full_neighbors=package or lammps_desc,
        )
        if len(models) > 1:
            model = EnsembleModel(
                models,
                per_atom_uncertainty=bool(package or lammps_mliap or uncertainty_method == "ensemble"),
            )
        else:
            model = models[0]

    if lammps_desc:
        from ..model.descriptor.cdesc import export_cdesc, read_cdesc

        export_cdesc(model.eval(), target_path)
        return read_cdesc(target_path) if return_model else None

    if uncertainty_method not in ("", "none", "null"):
        log.info("Preparing deploy uncertainty via unified registry: %s", uncertainty_method)

    if package:
        from ..simulate.lammps_package import export_lammps_package

        return export_lammps_package(
            model, target_path, backend=backend, species=element_types, head=head,
            uncertainty_spec=uncertainty_spec, reference_fallback=reference_fallback,
            replace_manifest=replace_manifest, **capacities,
        )

    import torch
    from ..layer.utils import find_layer_by_name_recursive
    from ..simulate.uncertainty._deploy import prepare_deploy_uncertainty

    disabled_neighborlist_modules = _disable_internal_neighborlists(model)

    if lammps_mliap:
        prepare_deploy_uncertainty(model, uncertainty_spec, lammps_mliap=True)
        if not element_types:
            raise ValueError("element_types must be provided when exporting LAMMPS MLIAP models.")
        from ..simulate.lammps_mliap_interface import LAMMPS_MLIAP

        lmp_model = LAMMPS_MLIAP(model, element_types)
        torch.save(lmp_model, target_path)
        if disabled_neighborlist_modules:
            log.info(
                "Disabled internal PairwiseDistance neighbor-list construction in %d module(s) before LAMMPS MLIAP export.",
                disabled_neighborlist_modules,
            )
        return lmp_model

    if python_object:
        prepare_deploy_uncertainty(model, uncertainty_spec, lammps_mliap=False, torchscript=False)
        torch.save(model, target_path)
        log.debug(f"Deploying Python model object at <{target_path}> from <{model_path}>")
        if return_model:
            return model
        return None

    if disabled_neighborlist_modules:
        log.info(
            "Disabled internal PairwiseDistance neighbor-list construction in %d module(s) before deploy.",
            disabled_neighborlist_modules,
        )

    model_compiled = _compile_torchscript(model, uncertainty_spec, lammps=False)
    metadata = {"cutoff": str(find_layer_by_name_recursive(model_compiled, "cutoff")).encode("ascii")}
    model_compiled.save(target_path, _extra_files=metadata)
    log.debug(f"Deploying compiled model at <{target_path}> from <{model_path}>")
    if return_model:
        return model_compiled
