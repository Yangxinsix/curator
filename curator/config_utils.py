"""Lightweight config helpers that must not pull in torch at import time."""

import inspect
import json
import logging
from collections import abc
from pathlib import Path
from threading import RLock
from typing import Any, List, Optional, Union

from ase import units
from hydra import compose, initialize, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra
from hydra.core.hydra_config import HydraConfig
from hydra.utils import get_object
from omegaconf import DictConfig, ListConfig, OmegaConf, open_dict

_HYDRA_LOCK = RLock()


def register_resolvers() -> None:
    OmegaConf.register_new_resolver("multiply", lambda x, y: x * y, replace=True)
    OmegaConf.register_new_resolver("divide", lambda x, y: x / y, replace=True)
    OmegaConf.register_new_resolver("multiply_fs", lambda x: x * units.fs, replace=True)
    OmegaConf.register_new_resolver("divide_by_fs", lambda x: x / units.fs, replace=True)


def _listify_config_field(config: Optional[DictConfig], field: str) -> None:
    if config is None or field not in config:
        return
    value = config[field]
    if isinstance(value, DictConfig):
        config[field] = [value[k] for k in value.keys()]
    elif isinstance(value, dict):
        config[field] = list(value.values())
    elif isinstance(value, ListConfig):
        config[field] = list(value)


def ensure_dict(value: Any, prefix: str = "item"):
    """Convert legacy list-style Hydra nodes to dictionaries."""

    if isinstance(value, DictConfig):
        return value
    if isinstance(value, (ListConfig, list)):
        items = {}
        for idx, entry in enumerate(value):
            key = _infer_sequence_key(entry, idx, prefix)
            if key in items:
                key = f"{key}_{idx}"
            items[key] = entry
        return OmegaConf.create(items)
    return value


def _camel_to_snake(name: str) -> str:
    import re

    return re.sub(r"(?<!^)(?=[A-Z])", "_", name).lower()


def _infer_sequence_key(entry: Any, idx: int, prefix: str) -> str:
    if isinstance(entry, (DictConfig, dict)):
        name = entry.get("name")
        if isinstance(name, str) and name:
            return name
        target = entry.get("_target_")
        if isinstance(target, str) and target:
            return _camel_to_snake(target.split(".")[-1])
    return f"{prefix}_{idx}"


def get_all_pairs(d, keys=()):
    if isinstance(d, abc.Mapping):
        for k in d:
            for rv in get_all_pairs(d[k], keys + (k,)):
                yield rv
    else:
        yield (keys, d)


def _dictify_field(
    container: Optional[DictConfig],
    key: str,
    prefix: str,
    path: str,
    converted: set,
) -> None:
    if container is None or key not in container or container[key] is None:
        return

    new_value = ensure_dict(container[key], prefix)
    if new_value is container[key]:
        return

    if isinstance(container, DictConfig):
        with open_dict(container):
            container[key] = new_value
    else:
        container[key] = new_value

    converted.add(path)


def _dictify_sequence_nodes(config: Optional[DictConfig]) -> set:
    converted = set()
    if config is None:
        return converted

    if "trainer" in config:
        _dictify_field(config.trainer, "callbacks", "callback", "trainer.callbacks", converted)

    if "model" in config:
        _dictify_field(config.model, "input_modules", "input_module", "model.input_modules", converted)
        _dictify_field(config.model, "output_modules", "output_module", "model.output_modules", converted)
        outputs = config.model.get("output_modules") if config.model is not None else None
        if (
            "model.output_modules" not in converted
            and isinstance(outputs, DictConfig)
            and "gradient_output" in outputs
        ):
            if "force_output" in outputs:
                raise ValueError(
                    "model.output_modules cannot define both legacy 'gradient_output' "
                    "and the new stable 'force_output' slot."
                )
            with open_dict(outputs):
                outputs["force_output"] = outputs.pop("gradient_output")

    if "task" in config:
        _dictify_field(config.task, "outputs", "output", "task.outputs", converted)

    if "simulator" in config:
        _dictify_field(config.simulator, "callbacks", "callback", "simulator.callbacks", converted)

    return converted


def _resolve_force_output(model: DictConfig) -> None:
    """Keep the chosen force head while composing optional derivative tasks."""
    if model is None:
        return
    outputs = model.get("output_modules")
    if not isinstance(outputs, DictConfig) or "force_output" not in outputs:
        return
    force = outputs.force_output
    if not isinstance(force, DictConfig):
        return
    # A ++model.output_modules.gradient_output.* CLI patch may arrive
    # precomposed by Hydra before read_user_config can migrate the old name.
    if "gradient_output" in outputs and force.get("_target_") == "curator.layer.GradientOutput":
        outputs.force_output = OmegaConf.merge(force, outputs.pop("gradient_output"))
        force = outputs.force_output
    target = force.get("_target_")
    if target == "curator.layer.GradientOutput":
        # The conservative Hessian presets historically differentiated
        # positions. Leave an explicit custom gradient convention untouched.
        if "energy_hessian_output" in outputs and not {"grad_on_positions", "grad_on_edge_diff"}.intersection(force):
            force.grad_on_positions = True
            force.grad_on_edge_diff = False
    elif target == "curator.layer.DirectForceOutput":
        # Virial and stress still come from energy. A second GradientOutput
        # can write strain derivatives, but must never overwrite direct forces.
        derivatives = [k for k in force.pop("model_outputs", []) if k not in ("energy", "forces")]
        for key in ("grad_on_edge_diff", "grad_on_positions"):
            force.pop(key, None)
        if derivatives:
            if "strain_output" in outputs or set(derivatives) - {"virial", "stress", "edge_forces"}:
                raise ValueError("Configure strain and edge derivatives in one separate GradientOutput.")
            outputs.strain_output = {
                "_target_": "curator.layer.GradientOutput",
                "model_outputs": derivatives,
            }


def normalize_config_sequences(config: Optional[DictConfig]) -> None:
    """Convert configurable sequence fields to list form for easier consumption."""
    if config is None:
        return

    if "trainer" in config:
        _listify_config_field(config.trainer, "callbacks")

    if "model" in config:
        _resolve_force_output(config.model)
        _listify_config_field(config.model, "input_modules")
        _listify_config_field(config.model, "output_modules")

    if "task" in config:
        _listify_config_field(config.task, "outputs")

    if "simulator" in config:
        _listify_config_field(config.simulator, "callbacks")


def prune_config_targets(config: Optional[DictConfig], logger: Optional[logging.Logger] = None) -> None:
    """
    Remove keys from config nodes that specify a _target_ but include arguments
    not accepted by the target's signature (unless it has **kwargs).
    Helps prevent stale parameters from other defaults (e.g., switching models/engines).
    """
    if config is None:
        return

    log = logger or logging.getLogger("curator")
    special_keys = {"_target_", "_partial_", "_recursive_", "_convert_"}

    def _prune(node: DictConfig, path: str = ""):
        if not isinstance(node, DictConfig):
            return

        target = node.get("_target_")
        if target:
            try:
                obj = get_object(str(target))
            except Exception:
                obj = None

            if obj is not None:
                sig = inspect.signature(obj.__init__ if inspect.isclass(obj) else obj)
                params = sig.parameters
                if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
                    allowed = None
                else:
                    allowed = {name for name in params if name != "self"}

                if allowed is not None:
                    allowed.update(special_keys)
                    unknown = [k for k in node.keys() if k not in allowed]
                    if unknown:
                        with open_dict(node):
                            for k in unknown:
                                del node[k]
                        log.debug(
                            "Pruned keys %s from config node '%s' for target %s",
                            unknown,
                            path or "<root>",
                            target,
                        )

        for k, v in node.items():
            if isinstance(v, DictConfig):
                _prune(v, f"{path}.{k}" if path else k)

    _prune(config)


def _user_config(cfg) -> DictConfig:
    """Consume a file reference once, below any explicitly supplied Python values."""
    if cfg is None:
        return OmegaConf.create({})
    if isinstance(cfg, (Path, str)):
        config = OmegaConf.load(Path(cfg).expanduser())
        if not isinstance(config, DictConfig):
            raise ValueError("Configuration must be a YAML mapping")
        # Older run snapshots keep their original filename as metadata.
        config.pop("cfg", None)
        return config
    if not isinstance(cfg, (dict, DictConfig)):
        raise TypeError("cfg must be a YAML path or a mapping")
    config = OmegaConf.create(cfg)
    OmegaConf.set_struct(config, False)
    source = config.pop("cfg", None)
    if source is None:
        return config
    if not isinstance(source, (Path, str)):
        raise TypeError("cfg must point to a YAML file")
    return OmegaConf.merge(_user_config(source), config)


def read_user_config(
    cfg: Union[dict, DictConfig, Path, str, None] = None,
    config_path: str = "configs",
    config_name: str = "train.yaml",
    overrides: Optional[Union[str, List[str]]] = None,
    *,
    prune_targets: bool = True,
):
    register_resolvers()
    user_cfg = _user_config(cfg)
    converted_fields = _dictify_sequence_nodes(user_cfg)

    config_path_obj = Path(config_path)
    use_config_dir = config_path_obj.is_absolute()
    if not use_config_dir:
        pkg_base = Path(__file__).resolve().parent
        candidate = (pkg_base / config_path_obj).resolve()
        if candidate.exists():
            config_path_obj = candidate
            use_config_dir = True
        else:
            candidate = (Path.cwd() / config_path_obj).resolve()
            if candidate.exists():
                config_path_obj = candidate
                use_config_dir = True
    config_path = str(config_path_obj)

    override_list = []
    if "defaults" in user_cfg:
        default_list = user_cfg.pop("defaults")
        for d in default_list:
            if isinstance(d, (dict, DictConfig)):
                for k, v in d.items():
                    override_list.append(f"{k}={v}")

    # Scalar policy names select a Hydra group, including its optimizer defaults.
    if config_name in ("train", "train.yaml") and isinstance(user_cfg.get("finetune"), str):
        override_list.append("finetune=" + user_cfg.pop("finetune"))

    for path in sorted(converted_fields):
        override_list.append(f"~{path}")
        if not OmegaConf.select(user_cfg, path):
            # An empty list has no leaf values to re-add below.
            override_list.append(f"++{path}=[]")

    # Serialize lists in place so later CLI overrides always win, including
    # values containing colons, embedded quotes or OmegaConf references.
    for k, v in get_all_pairs(OmegaConf.to_container(user_cfg, resolve=False)):
        key = ".".join(k)
        override_list.append(f"++{key}={_hydra_literal(v)}")

    if overrides is not None:
        if isinstance(overrides, str):
            overrides = [overrides]
        if not isinstance(overrides, (list, tuple, ListConfig)) or not all(
            isinstance(value, str) for value in overrides
        ):
            raise TypeError("overrides must be a Hydra override string or a list of strings")
        if any(value.partition("=")[0].lstrip("+") == "cfg" for value in overrides):
            raise ValueError("Pass the configuration file as cfg, not as a Hydra override")
        override_list.extend(overrides)

    # Legacy dotted overrides passed through the Python API use the old slot.
    if config_name in ("train", "train.yaml"):
        override_list = [
            item.replace("model.output_modules.gradient_output.", "model.output_modules.force_output.", 1)
            if item.lstrip("+~").startswith("model.output_modules.gradient_output.")
            and "model.output_modules" not in converted_fields else item
            for item in override_list
        ]

    # Hydra's Compose API uses process-global state. Concurrent previews must
    # not clear a sibling call's context, even if an override fails.
    with _HYDRA_LOCK:
        global_hydra = GlobalHydra.instance()
        outer_hydra = global_hydra.hydra
        global_hydra.clear()
        try:
            if use_config_dir:
                context = initialize_config_dir(version_base=None, config_dir=config_path)
            else:
                context = initialize(version_base=None, config_path=config_path)
            with context:
                composed_cfg = compose(config_name=config_name, overrides=override_list)
        finally:
            # Exiting initialize_config_dir replaces the singleton itself.
            global_hydra.hydra = outer_hydra
            GlobalHydra.set_instance(global_hydra)
    return finalize_config(composed_cfg, prune_targets=prune_targets)


def _hydra_literal(value: Any) -> str:
    if isinstance(value, Path):
        value = str(value)
    if isinstance(value, list):
        return "[" + ",".join(_hydra_literal(item) for item in value) + "]"
    if isinstance(value, dict):
        return "{" + ",".join(f"{k}:{_hydra_literal(v)}" for k, v in value.items()) + "}"
    return json.dumps(value, ensure_ascii=False)


def finalize_config(config: DictConfig, *, prune_targets: bool = True) -> DictConfig:
    """Resolve backend defaults after all overrides, before importing model targets."""
    OmegaConf.set_struct(config, False)
    backend = config.get("training_backend", "torch")
    if backend not in ("torch", "jax"):
        raise ValueError(f"training_backend must be torch or jax, got {backend!r}")
    if "trainer" in config and "training" in config:
        raise ValueError(
            "Unknown training section. Set trainer.max_steps, trainer.max_epochs, "
            "task.optimizer.lr or data.batch_size directly."
        )
    if "training_backend" in config:
        if config.get("device") is None:
            config.device = "cpu" if backend == "jax" else "cuda"
        if "deploy_model" in config and config.deploy_model is None:
            config.deploy_model = backend == "torch"
    normalize_config_sequences(config)
    if prune_targets and backend == "torch":
        prune_config_targets(config)
    return config


def command_config(config: DictConfig, name: str) -> DictConfig:
    if config.get("cfg") is not None:
        # Hydra already filled in defaults. Replay only the explicit task
        # arguments so defaults cannot overwrite values from the file.
        if HydraConfig.initialized():
            args = HydraConfig.get().overrides.task
            explicit = [arg for arg in args if arg.partition("=")[0].lstrip("+") != "cfg"]
            if len(explicit) != len(args):
                return read_user_config(config.cfg, config_name=name, overrides=explicit)
        return read_user_config(config, config_name=name)
    return finalize_config(config)


def escape_special_characters(value: str) -> str:
    special_characters = r"\()[]{}:=,&"
    for char in special_characters:
        if char in value:
            value = f'"{value}"'
            break
    return value


def escape_all(data):
    if isinstance(data, str):
        return escape_special_characters(data)
    if isinstance(data, (dict, DictConfig)):
        return {k: escape_all(v) for k, v in data.items()}
    if isinstance(data, (list, ListConfig)):
        return [escape_all(item) for item in data]
    return data
