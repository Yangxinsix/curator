import logging
import os
import socket
from pathlib import Path

from omegaconf import DictConfig, OmegaConf

from .hydra_entrypoints import select
from .common import configure_cli_logger, ensure_resolvers, log, log_logo, prepare_cli_environment, prepare_run_path


def _legacy_variance_normalization(config: DictConfig) -> bool:
    """Resolve the explicit legacy option and the old, misleading config alias."""
    old_export_flag = bool(OmegaConf.select(config, "export_normalized_features", default=False))
    if old_export_flag:
        log.warning(
            "export_normalized_features=true is a legacy alias affecting SELECTION, "
            "not just export: it applies (Z - mean) / variance. Use "
            "legacy_variance_normalization=true only to reproduce old geometry; "
            "otherwise leave both options false."
        )
    return old_export_flag or bool(
        OmegaConf.select(config, "legacy_variance_normalization", default=False)
    )


def selection_outputs(config: DictConfig) -> dict:
    """Resolve the command's optional output flags before opening any files."""
    root = Path(config.run_path)
    paths = {"config": root / "config.yaml", "log": root / "selection.log", "selection": root / "selected.json"}
    if config.save_features:
        value = config.save_features
        paths["features"] = Path(value) if isinstance(value, str) else root / "features.h5"
        if config.train_set is not None:
            path = paths["features"]
            paths["train_features"] = path.with_name(f"{path.stem}_train{path.suffix}")
    if not config.get("compute_features_only"):
        for key, name in (("images", "selected.traj"), ("selected_features", "selected_features.h5")):
            value = config.get("save_" + key)
            if value:
                paths[key] = Path(value) if isinstance(value, str) else root / name
    return paths


def run_select_config(config: DictConfig, *, model=None):
    prepare_cli_environment()
    ensure_resolvers()
    from hydra.utils import instantiate
    from pytorch_lightning import seed_everything

    from ..config_utils import command_config
    from ..select import GeneralActiveLearning
    from ..select.q5_pool import uses_q5
    from ..utils import load_models

    config = command_config(config, "select")
    # Keep in-memory modules out of the YAML snapshot.
    source = config.model_path if model is None else model
    if source is None:
        raise ValueError("model_path is required for selection.")
    pool_source = None
    if config.data_url is not None:
        if isinstance(config.data_url, str):
            pool_source = config.data_url
        else:
            data_url = dict(config.data_url)
            if "url" not in data_url:
                raise RuntimeError("data_url must include a 'url' field.")
            pool_source = data_url["url"]
            if len(data_url) > 1:
                log.warning("data_url options are ignored; use pool_set with a URL string instead.")
    elif config.pool_set:
        pool_source = config.pool_set
    if pool_source is None:
        raise RuntimeError("pool_set or data_url is required for selection.")

    feature_specs = OmegaConf.to_container(
        OmegaConf.select(config, "feature_specs", default=[]),
        resolve=True,
    )
    if not feature_specs:
        kernel = OmegaConf.select(config, "kernel", default="full-g")
        n_random_features = OmegaConf.select(config, "n_random_features", default=None)
        legacy_presets = {
            "full-g": "fg-sketch",
            "full-gradient": "fg-sketch",
            "ll-g": "llg-sketch",
            "ll-gradient": "llg-sketch",
            "gnn": "gnn-sketch",
            "local-full-g": "local_fg-sketch",
            "local_full-g": "local_fg-sketch",
            "local-full-gradient": "local_fg-sketch",
            "local_full-gradient": "local_fg-sketch",
        }
        spec = {"preset": legacy_presets.get(str(kernel), str(kernel))}
        if n_random_features:
            spec["num_features"] = int(n_random_features)
        feature_specs = [spec]

    q5 = uses_q5(feature_specs)
    select_batch_size = config.get("select_batch_size")
    if select_batch_size is None:
        select_batch_size = config.get("batch_size") or 100
    if type(select_batch_size) is not int or select_batch_size < (0 if q5 else 1):
        constraint = "a non-negative" if q5 else "a positive"
        raise ValueError(f"select_batch_size must be {constraint} integer")
    data_batch_size = OmegaConf.select(config, "data_batch_size") or max(1, select_batch_size)

    artifacts = selection_outputs(config)
    prepare_run_path(config.run_path)

    configure_cli_logger(
        log,
        artifacts["log"],
        logging.Formatter("%(asctime)s - %(levelname)7s - %(message)s"),
        stream=True,
    )
    log_logo(log)
    OmegaConf.save(config, artifacts["config"], resolve=False)
    log.debug("Running on host: " + str(socket.gethostname()))
    if "seed" in config:
        log.debug(f"Seed with <{config.seed}>")
        seed_everything(config.seed, workers=True)
    else:
        log.debug("Seed randomly...")

    log.debug("Using model from <%s>", config.model_path if model is None else "memory")
    if q5 and model is not None:
        # Device, precision and evaluation mode must stay local to this call.
        from copy import deepcopy

        source = deepcopy(source)
    models = load_models(source, config.device, load_compiled=False)
    if not models:
        raise ValueError("model_path must contain at least one model.")

    transforms = instantiate(config.transforms) if config.transforms else []

    selection_kwargs = OmegaConf.to_container(
        OmegaConf.select(config, "selection_kwargs", default={}), resolve=True,
    ) or {}
    if q5:
        if len(models) != 1:
            raise ValueError("fg-q5-nystrom requires exactly one model.")
        models[0].double().eval()
        selection_kwargs.setdefault("seed", config.get("seed", 3407))

    al = GeneralActiveLearning(
        models=models,
        selection=config.method,
        feature_specs=feature_specs,
        selection_feature=OmegaConf.select(config, "selection_feature"),
        target_layer=OmegaConf.select(config, "target_layer", default="readout"),
        num_layers=OmegaConf.select(config, "num_layers"),
        invariants_only=OmegaConf.select(config, "invariants_only", default=True),
        batch_size=data_batch_size,
        device=config.device,
        transforms=transforms,
        save_features=artifacts.get("features"),
        target_domain=OmegaConf.select(config, "target_domain"),
        selection_kwargs=selection_kwargs,
    )
    save_json = artifacts["selection"]
    features_only = bool(config.get("compute_features_only", False))
    try:
        indices = al.select(
            pool_set=pool_source,
            train_set=config.train_set,
            select_batch_size=select_batch_size,
            save_json=save_json,
            save_images=artifacts.get("images"),
            save_selected_features=artifacts.get("selected_features"),
            normalize_features=_legacy_variance_normalization(config),
            compute_features_only=features_only,
        )
    finally:
        # A caller may keep using the loaded modules after this operation.
        for calculator in al._calculators:
            calculator.extractor.detach()

    log.debug(
        "Active learning selection completed! Check %s for %d selected structures!",
        os.path.abspath(save_json),
        len(indices),
    )
    return {
        "selected": [int(index) for index in indices],
        "count": len(indices),
        "compute_features_only": features_only,
        "artifacts": artifacts,
    }
