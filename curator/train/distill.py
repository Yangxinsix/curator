import logging
from pathlib import Path
from typing import Dict, Iterable, Optional

import torch
from omegaconf import DictConfig, ListConfig, OmegaConf, open_dict

from curator.data import properties


log = logging.getLogger(__name__)
DISTILL_OUTPUT_TARGET = "curator.train.model_output.DistillOutput"

# Get all distillation outputs from the config, skipping defaults and non-distillation outputs.
def iter_distill_outputs(outputs: Optional[DictConfig]) -> Iterable[DictConfig]:
    if outputs is None:
        return
    if isinstance(outputs, DictConfig):
        iterable = outputs.items()
    elif isinstance(outputs, (ListConfig, list)):
        iterable = enumerate(outputs)
    else:
        return
    for name, cfg in iterable:
        if name == "defaults" or not isinstance(cfg, DictConfig):
            continue
        if str(cfg.get("_target_", "")) == DISTILL_OUTPUT_TARGET:
            yield cfg


def distill_output_source_property(cfg: DictConfig) -> str:
    student_property = str(cfg.get("student_property") or cfg.get("name"))
    return str(cfg.get("teacher_output_property") or student_property)


def is_offline_distill_output(cfg: DictConfig) -> bool:
    student_property = str(cfg.get("student_property") or cfg.get("name"))
    teacher_output_property = distill_output_source_property(cfg)
    sampling_enabled = any(
        cfg.get(key) is not None
        for key in ("num_samples", "sample_indices", "sample_index_key", "sample_fn")
    )
    if not sampling_enabled:
        return True
    return teacher_output_property != student_property


def _force_index(model):
    from curator.layer import ForceOutput

    return next((i for i, output in enumerate(model.output_modules)
                 if isinstance(output, ForceOutput) and output.produces_forces), None)


def _enable_position_gradients(model, *, required=True):
    from curator.layer import PairwiseDistance

    pairwise = next((m for m in getattr(model, "input_modules", [])
                     if isinstance(m, PairwiseDistance)), None)
    if pairwise is None:
        if required:
            raise ValueError("Position derivatives require a PairwiseDistance input module.")
        # A teacher can differentiate positions directly without graph inputs.
        return
    pairwise.compute_distance_from_R = True
    pairwise.compute_forces = True
    builder = getattr(getattr(pairwise, "batch_nl", None), "neighbor_list", None)
    if hasattr(builder, "return_cell_displacements"):
        builder.return_cell_displacements = True


def add_hessian_output(model, module, *, append=False):
    """Insert the Hessian after the primary force head, preserving all other outputs."""
    from curator.layer import EnergyHessianOutput

    if not isinstance(module, EnergyHessianOutput):
        raise TypeError(f"Expected EnergyHessianOutput, got {type(module)}.")
    outputs = model.output_modules
    if any(isinstance(out, EnergyHessianOutput) for out in outputs):
        raise ValueError("Model already has an EnergyHessianOutput.")
    index = _force_index(model)
    if index is None:
        raise ValueError("EnergyHessianOutput requires an atomic force-producing output.")
    _enable_position_gradients(model)
    # During fine-tuning an appended head leaves the indices of calibrated
    # parameters unchanged, matching the Hydra preset on checkpoint resume.
    outputs.insert(len(outputs) if append else index + 1, module.train(model.training))
    return model


def configure_distillation_outputs(model, model_config):
    """Attach explicitly requested auxiliary heads to a loaded student."""
    from hydra.utils import instantiate
    from curator.layer import EnergyGradientOutput, EnergyHessianOutput, FeatureProjection, GradientOutput

    configs = model_config.get("output_modules") or []
    if isinstance(configs, (DictConfig, dict)):
        configs = configs.values()
    for cfg in configs:
        if not hasattr(cfg, "get"):
            continue
        kind = str(cfg.get("_target_", "")).rsplit(".", 1)[-1]
        if kind not in {"EnergyHessianOutput", "EnergyGradientOutput", "FeatureProjection"}:
            continue
        outputs = model.output_modules
        if kind == "EnergyHessianOutput":
            current = next((m for m in outputs if isinstance(m, EnergyHessianOutput)), None)
            if current is None:
                add_hessian_output(model, instantiate(cfg, _convert_="all"), append=True)
            elif not set(cfg.get("model_outputs") or [properties.energy_hessian]) <= set(current.model_outputs):
                raise ValueError(
                    "The checkpoint has a different EnergyHessianOutput. "
                    "Use model_path.mode=weights to select another Hessian task."
                )
        elif kind == "EnergyGradientOutput":
            index = _force_index(model)
            if index is None or isinstance(outputs[index], GradientOutput):
                raise ValueError(
                    "Energy gradient supervision needs direct forces. Select "
                    "model_path.transform=[direct_force] or use model_path.mode=weights."
                )
            _enable_position_gradients(model)
            if not any(isinstance(m, EnergyGradientOutput) for m in outputs):
                outputs.append(instantiate(cfg, _convert_="all").train(model.training))
        elif not any(isinstance(m, FeatureProjection) for m in outputs):
            projection = instantiate(cfg, _convert_="all")
            width = getattr(model.representation, "num_features", None)
            if width and projection.linear.in_features != width:
                raise ValueError(
                    f"Set model.representation.num_features={width} to match the student checkpoint."
                )
            outputs.append(projection.train(model.training))


def prepare_teacher_model_for_offline_distillation(
    model,
    output_columns: Dict[str, str],
    *,
    projected_hessian: Optional[DictConfig] = None,
) -> None:
    # Internal features are normally omitted by extract_outputs. Avoid
    # exposing arbitrary missing labels from the teacher input as predictions.
    if (properties.node_final_feature in output_columns
            and properties.node_final_feature not in model.model_outputs):
        model.model_outputs = [*model.model_outputs, properties.node_final_feature]

    requested = [key for key in (properties.energy_hessian, properties.energy_hessian_projected,
                                properties.energy_hessian_probe_vectors) if key in output_columns]
    if not requested:
        return
    if any(not hasattr(model, attr) for attr in ("output_modules", "model_outputs", "register_callbacks")):
        raise TypeError("Offline Hessian distillation requires teacher models with mutable output modules.")
    from curator.layer import EnergyHessianOutput, GradientOutput

    _enable_position_gradients(model, required=False)
    outputs = model.output_modules
    force_index = _force_index(model)
    if force_index is None and properties.forces not in model.model_outputs:
        force_index = len(outputs)
        outputs.append(GradientOutput(grad_on_edge_diff=False, grad_on_positions=True).train(model.training))
    if force_index is not None and isinstance(outputs[force_index], GradientOutput):
        # Keep an edge derivative path for teachers that also emit strain
        # or edge outputs. PairwiseDistance already connects edges to positions.
        gradient = outputs[force_index]
        if not set(gradient.model_outputs).intersection(
            {properties.stress, properties.virial, properties.edge_forces}
        ):
            gradient.grad_on_edge_diff = False
            gradient.grad_on_positions = True

    hessian = next((m for m in outputs if isinstance(m, EnergyHessianOutput)), None)
    if hessian is None:
        hessian = EnergyHessianOutput(model_outputs=requested)
        outputs.insert(len(outputs) if force_index is None else force_index + 1, hessian.train(model.training))
    else:
        # A training-only student may subsequently become an evaluation-mode teacher.
        hessian.only_train = False
        hessian.update_model_outputs([key for key in requested if key not in hessian.model_outputs])
    hessian.vectorize = False
    if properties.energy_hessian_projected in requested:
        options = projected_hessian or {}
        hessian.num_probes = options.get("num_probes")
        hessian.normalize_probes = bool(options.get("normalize", False))
        hessian.probe_distribution = str(options.get("distribution", "gaussian"))


# Collect the mapping of student properties to teacher properties from the distillation outputs.
def collect_distill_output_columns(outputs: Optional[DictConfig]) -> Dict[str, str]:
    columns: Dict[str, str] = {}
    for cfg in iter_distill_outputs(outputs):
        if not is_offline_distill_output(cfg):
            continue
        source_property = distill_output_source_property(cfg)
        teacher_property = str(cfg.get("teacher_property") or source_property)
        existing = columns.get(source_property)
        if existing is not None and existing != teacher_property:
            raise ValueError(
                f"Distill outputs map '{source_property}' to multiple teacher columns: "
                f"'{existing}' and '{teacher_property}'."
            )
        columns[source_property] = teacher_property
        if source_property == properties.energy_hessian_projected:
            columns.setdefault(
                properties.energy_hessian_probe_vectors,
                properties.energy_hessian_probe_vectors,
            )
    return columns


def resolve_distill_sqlite_paths(
    data_cfg: DictConfig,
    run_path: str,
) -> Dict[str, Path]:
    has_datapath = getattr(data_cfg, "datapath", None) is not None
    split_keys = [
        key for key in ("train_path", "val_path", "test_path") if getattr(data_cfg, key, None) is not None
    ]
    run_dir = Path(run_path).expanduser()
    if not run_dir.is_absolute():
        run_dir = run_dir.resolve()
    distill_dir = run_dir / "distill_dataset"

    if not has_datapath and not split_keys:
        raise ValueError("Distillation requires `data.datapath` or explicit `data.train_path` / `val_path` / `test_path`.")
    if has_datapath and split_keys:
        raise ValueError("Use either `data.datapath` or split paths for distillation, not both.")
    if has_datapath:
        return {"datapath": distill_dir / "dataset.sqlite"}
    return {key: distill_dir / f"{key.replace('_path', '')}.sqlite" for key in split_keys}


def resolve_teacher_labels_path(
    data_cfg: DictConfig,
    run_path: str,
    teacher_labels_path: Optional[str],
    logger: logging.Logger,
) -> Dict[str, Path]:
    # Default output lives under run_path/distill_dataset; teacher_labels_path only overrides that location.
    sqlite_paths = resolve_distill_sqlite_paths(data_cfg, run_path)
    if teacher_labels_path is None:
        logger.info("Using default offline distillation sqlite path at %s", next(iter(sqlite_paths.values())).parent)
        return sqlite_paths

    teacher_labels_path = Path(teacher_labels_path).expanduser()
    if not teacher_labels_path.is_absolute():
        teacher_labels_path = Path(run_path) / teacher_labels_path
    teacher_labels_path = teacher_labels_path.resolve()
    if "datapath" in sqlite_paths:
        if teacher_labels_path.suffix != ".sqlite":
            raise ValueError(
                "`task.distill.teacher_labels_path` must be a sqlite file when using `data.datapath`."
            )
        sqlite_paths["datapath"] = teacher_labels_path
        return sqlite_paths
    if teacher_labels_path.suffix == ".sqlite":
        raise ValueError(
            "`task.distill.teacher_labels_path` must be a directory when using split datasets "
            "(`data.train_path` / `val_path` / `test_path`)."
        )
    for key in sqlite_paths:
        sqlite_paths[key] = teacher_labels_path / sqlite_paths[key].name
    return sqlite_paths


def resolve_distill_split_sqlite_paths(run_path: str) -> Dict[str, Path]:
    run_dir = Path(run_path).expanduser()
    if not run_dir.is_absolute():
        run_dir = run_dir.resolve()
    distill_dir = run_dir / "distill_dataset"
    return {
        "train_path": distill_dir / "train.sqlite",
        "val_path": distill_dir / "val.sqlite",
        "test_path": distill_dir / "test.sqlite",
    }


def should_generate_split_sqlites(
    data_cfg: DictConfig,
    teacher_labels_path: Optional[str],
    label_scope: str = "dataset",
) -> bool:
    label_scope = str(label_scope or "dataset").strip().lower()
    if label_scope not in {"dataset", "split"}:
        raise ValueError(
            f"Unknown offline distillation label_scope '{label_scope}'. "
            "Expected 'dataset' or 'split'."
        )
    return (
        label_scope == "split"
        and getattr(data_cfg, "datapath", None) is not None
        and teacher_labels_path is None
    )


def build_distill_split_sources(data_cfg: DictConfig, logger: logging.Logger) -> Dict[str, object]:
    from hydra.utils import instantiate

    datamodule = instantiate(data_cfg)
    datamodule.setup()
    if hasattr(datamodule, "domain_modules"):
        raise NotImplementedError(
            "Offline distillation from a single `data.datapath` does not yet support "
            "multi-domain datamodules. Provide explicit split sqlite labels or split paths."
        )

    sources = {
        "train_path": getattr(datamodule, "train_dataset", None),
        "val_path": getattr(datamodule, "val_dataset", None),
        "test_path": getattr(datamodule, "test_dataset", None),
    }
    sources = {
        key: dataset
        for key, dataset in sources.items()
        if dataset is not None and len(dataset) > 0
    }
    if not sources:
        raise ValueError("Offline distillation produced no non-empty train/val/test splits.")
    logger.info(
        "Offline distillation will label split datasets: %s",
        ", ".join(f"{key}={len(dataset)}" for key, dataset in sources.items()),
    )
    return sources


def validate_distillation_sqlite(
    sqlite_path: Path,
    output_columns: Dict[str, str],
    logger: logging.Logger,
) -> None:
    from curator.data.sql_database import Sqlite3Dataset

    dataset = Sqlite3Dataset(
        str(sqlite_path),
        compute_neighbor_list=False,
        return_atoms_data=False,
    )
    teacher_columns = sorted(set(output_columns.values()))
    checked = {column: 0 for column in teacher_columns}
    for idx in range(len(dataset)):
        sample = dataset[idx]
        for column in teacher_columns:
            if column not in sample:
                raise KeyError(
                    f"Offline distillation sqlite '{sqlite_path}' is missing teacher column "
                    f"'{column}' at row {idx}."
                )
            value = sample[column]
            if torch.is_tensor(value) and value.is_floating_point():
                if not torch.isfinite(value).all():
                    raise ValueError(
                        f"Offline distillation sqlite '{sqlite_path}' contains non-finite "
                        f"values in teacher column '{column}' at row {idx}."
                    )
            checked[column] += 1
    logger.info(
        "Validated offline distillation sqlite %s (%s)",
        sqlite_path,
        ", ".join(f"{column}={count}" for column, count in checked.items()),
    )


def _prepare_online(config: DictConfig, settings: DictConfig) -> None:
    """Wire one lazily loaded teacher to all outputs sharing its batch cache."""
    outputs = list(iter_distill_outputs(config.task.outputs))
    if not outputs:
        raise ValueError("task.distill requires distillation outputs")
    paths = {str(cfg.teacher_model_path) for cfg in [settings, *outputs] if cfg.get("teacher_model_path")}
    if len(paths) != 1 or settings.get("teacher_labels_path"):
        raise ValueError("Online task.distill needs one teacher_model_path and no teacher_labels_path")
    columns = collect_distill_output_columns(config.task.outputs)
    if properties.energy_hessian_projected in columns:
        # The student draws the probes. The teacher must see the same vectors.
        modules = config.model.output_modules
        for module in modules.values() if isinstance(modules, DictConfig) else modules:
            if module.get("_target_") == "curator.layer.EnergyHessianOutput":
                if properties.energy_hessian_probe_vectors not in module.model_outputs:
                    module.model_outputs.append(properties.energy_hessian_probe_vectors)
                probes = config.task.get("projected_hessian") or {}
                with open_dict(module):
                    module.normalize_probes = probes.get("normalize", True)
                    module.probe_distribution = probes.get("distribution", "rademacher")
    for output in outputs:
        with open_dict(output):
            output.teacher_model_path = next(iter(paths))
            output.online_teacher_columns = columns
            if settings.get("teacher_cfg") is not None:
                output.teacher_cfg = settings.teacher_cfg


def prepare_distillation(config: DictConfig, logger: Optional[logging.Logger] = None) -> None:
    logger = logger or log
    distill_cfg = getattr(config.task, "distill", None)
    if distill_cfg is not None and distill_cfg.get("mode") == "online":
        _prepare_online(config, distill_cfg)
        return
    output_columns = collect_distill_output_columns(getattr(config.task, "outputs", None))
    if not output_columns:
        return

    if distill_cfg is None:
        raise ValueError("Distill outputs require `task.distill` to be configured.")

    teacher_labels_path = distill_cfg.get("teacher_labels_path")
    label_scope = str(distill_cfg.get("label_scope", "dataset") or "dataset").strip().lower()
    split_single_datapath = should_generate_split_sqlites(
        config.data,
        teacher_labels_path,
        label_scope=label_scope,
    )
    if split_single_datapath:
        sqlite_paths = resolve_distill_split_sqlite_paths(config.run_path)
        logger.info(
            "Using default split offline distillation sqlite path at %s",
            next(iter(sqlite_paths.values())).parent,
        )
    else:
        sqlite_paths = resolve_teacher_labels_path(
            config.data,
            config.run_path,
            teacher_labels_path,
            logger,
        )
        if getattr(config.data, "datapath", None) is not None:
            logger.info("Offline distillation label_scope=dataset; labeling full datapath once.")
    teacher_model_path = distill_cfg.get("teacher_model_path")
    overwrite = bool(distill_cfg.get("overwrite", False))
    resume = bool(distill_cfg.get("resume", False))
    if split_single_datapath:
        distill_sources = build_distill_split_sources(config.data, logger)
        sqlite_paths = {key: path for key, path in sqlite_paths.items() if key in distill_sources}
    else:
        distill_sources = {
            key: getattr(config.data, key)
            for key in sqlite_paths
        }

    if teacher_model_path is not None:
        from curator.evaluate import Evaluator
        from curator.model import EnsembleModel
        from curator.utils import load_models

        device = config.device
        if isinstance(device, str) and device.startswith("cuda") and not torch.cuda.is_available():
            logger.warning("CUDA is not available; generating distillation labels on CPU.")
            device = "cpu"

        models = load_models(
            teacher_model_path,
            device=device,
            load_compiled=False,
            load_weights_only=False,
            cfg=distill_cfg.get("teacher_cfg"),
        )
        for teacher_model in models:
            prepare_teacher_model_for_offline_distillation(
                teacher_model,
                output_columns,
                projected_hessian=OmegaConf.select(config, "task.projected_hessian", default=None),
            )
        model = EnsembleModel(models) if len(models) > 1 else models[0]
        evaluator = Evaluator(
            model=model,
            save_data=False,
            plot_figure=False,
            output_dir=Path(config.run_path) / "distill",
            device=device,
            batch_size=int(
                distill_cfg.get("batch_size")
                or getattr(config.data, "batch_size", 8)
            ),
            num_workers=int(getattr(config.data, "num_workers", 0)),
            pin_memory=bool(getattr(config.data, "pin_memory", False)),
        )
        # teacher_model_path is set: missing sqlite files can be generated here; existing ones are reused
        # unless overwrite=true.
        for key, sqlite_path in sqlite_paths.items():
            source = distill_sources[key]
            sqlite_path.parent.mkdir(parents=True, exist_ok=True)
            if sqlite_path.exists():
                if not overwrite:
                    if resume:
                        from curator.data.sql_database import Sqlite3Dataset

                        completed = len(
                            Sqlite3Dataset(
                                str(sqlite_path),
                                compute_neighbor_list=False,
                                return_atoms_data=False,
                            )
                        )
                        if isinstance(source, (str, Path)):
                            from ase.io import iread

                            total = sum(1 for _ in iread(str(source), index=":"))
                        elif isinstance(source, list) and all(
                            isinstance(item, (str, Path)) for item in source
                        ):
                            from ase.io import iread

                            total = sum(
                                sum(1 for _ in iread(str(item), index=":"))
                                for item in source
                            )
                        elif hasattr(source, "__len__"):
                            total = len(source)
                        else:
                            raise TypeError(
                                "Cannot resume offline distillation from a source without a known length."
                            )
                        if completed > total:
                            raise ValueError(
                                f"Offline distillation sqlite has {completed} rows but source has only {total}."
                            )
                        if completed < total:
                            logger.info(
                                "Resuming offline distillation sqlite at %s (%d/%d rows).",
                                sqlite_path,
                                completed,
                                total,
                            )
                            evaluator.evaluate(
                                source,
                                sqlite_output=sqlite_path,
                                output_columns=output_columns,
                                sqlite_append=True,
                                start_index=completed,
                            )
                            validate_distillation_sqlite(sqlite_path, output_columns, logger)
                            continue
                    logger.info("Reusing offline distillation sqlite at %s", sqlite_path)
                    validate_distillation_sqlite(sqlite_path, output_columns, logger)
                    continue
                sqlite_path.unlink()
            logger.info("Generating offline distillation sqlite at %s", sqlite_path)
            evaluator.evaluate(
                source,
                sqlite_output=sqlite_path,
                output_columns=output_columns,
            )
            validate_distillation_sqlite(sqlite_path, output_columns, logger)
    else:
        # teacher_model_path is not set: do not run teacher inference, only reuse existing sqlite labels.
        missing = [str(path) for path in sqlite_paths.values() if not path.exists()]
        if missing:
            raise FileNotFoundError(
                "Offline distillation sqlite does not exist. "
                "Set `task.distill.teacher_model_path` to generate it or provide an existing file: "
                + ", ".join(missing)
            )
        for sqlite_path in sqlite_paths.values():
            validate_distillation_sqlite(sqlite_path, output_columns, logger)

    with open_dict(config):
        config.data.data_type = "Sqlite3"
        if "datapath" in sqlite_paths:
            config.data.datapath = str(sqlite_paths["datapath"])
            config.data.train_path = None
            config.data.val_path = None
            config.data.test_path = None
        else:
            config.data.datapath = None
            for key in ("train_path", "val_path", "test_path"):
                if key in sqlite_paths:
                    setattr(config.data, key, str(sqlite_paths[key]))
                else:
                    setattr(config.data, key, None)
        for output_cfg in iter_distill_outputs(config.task.outputs):
            if is_offline_distill_output(output_cfg):
                output_cfg.teacher_model_path = None
                output_cfg.teacher_cfg = None
