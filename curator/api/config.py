"""Compose Curator configurations without importing or instantiating targets."""

from omegaconf import DictConfig, OmegaConf

from ..config_utils import read_user_config


_INPUTS = {
    "train": (("data.datapath", "data.train_path"),),
    "evaluate": (("model_path",), ("datapath",)),
    "select": (("model_path",), ("pool_set", "data_url")),
    "simulate": (),
    "label": (("pool_set",),),
}
COMMANDS = (*_INPUTS, "tmptrain")


def prepare_config(command, cfg=None, overrides=None) -> DictConfig:
    """Merge packaged defaults, a YAML path or mapping, then Hydra overrides.

    A mapping can include a `cfg` path and explicit values to overlay on it.
    The result is ready for the corresponding `run_*_config` function, which
    handles target-specific processing only when executing the command.
    """
    if command not in COMMANDS:
        raise ValueError(f"Unsupported command {command!r}. Choose one of {', '.join(COMMANDS)}")
    name = "train" if command == "tmptrain" else command
    config = read_user_config(cfg, config_name=name, overrides=overrides, prune_targets=False)
    if name not in ("train", "evaluate") and "training_backend" in config:
        raise ValueError(f"{command} does not support training_backend")
    return config


def _missing_inputs(command: str, config: DictConfig) -> list[str]:
    """Report empty inputs of built-in commands, allowing alternative sources."""
    missing = OmegaConf.missing_keys(config)
    for alternatives in _INPUTS["train" if command == "tmptrain" else command]:
        if not any(OmegaConf.select(config, key) for key in alternatives):
            missing.add(alternatives[0])
    if command == "simulate":
        simulator = config.simulator
        inputs = ("initial_image", "final_image") if "initial_image" in simulator else ("init_traj",)
        missing.update(f"simulator.{key}" for key in inputs if not simulator.get(key))
        callbacks = simulator.get("callbacks") or []
        if not config.get("model_path") and not any(
            isinstance(callback, DictConfig) and callback.get("calculator") for callback in callbacks
        ):
            missing.add("model_path")
    if command == "label" and config.get("job_order") is None:
        if config.get("split_jobs") is not None or config.get("imgs_per_job") is not None:
            missing.add("job_order")
    return sorted(missing)


def resolve_config(command="train", cfg=None, overrides=None) -> dict:
    """Preview resolved values and missing inputs without starting a job.

    Success means composition succeeded. This does not validate paths, target
    signatures, model compatibility, or the execution environment.
    """
    config = prepare_config(command, cfg, overrides)
    return {
        "ok": True,
        "status": "preview",
        "command": command,
        "config": OmegaConf.to_container(config, resolve=True, enum_to_str=True),
        "missing": _missing_inputs(command, config),
    }
