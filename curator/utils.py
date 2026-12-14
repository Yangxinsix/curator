import torch
from ._torch_compat import ensure_torch_safe_globals

ensure_torch_safe_globals()

from e3nn.util.jit import script
from omegaconf import open_dict, OmegaConf, DictConfig, ListConfig
from hydra.utils import instantiate
from collections import ChainMap, abc
import logging
import re
from pathlib import Path
from typing import Any, List, Optional, Tuple, Union, Dict, Literal
import numpy as np

from curator.data import NeighborListTransform, properties
from .commands.common import log_logo
from .config_utils import (
    _camel_to_snake, _dictify_field, _dictify_sequence_nodes, _infer_sequence_key,
    _listify_config_field, ensure_dict, escape_all, escape_special_characters,
    get_all_pairs, normalize_config_sequences, prune_config_targets, read_user_config,
    register_resolvers,
)
from .core.artifacts import (
    as_dict, as_list, ensure_dir, error_result, module_available, normalize_model_paths,
    normalize_string_list, path_status, read_json, safe_label, single_or_list, to_jsonable,
    training_section, utc_now, write_json, write_text,
)
from .core.splits import split_list


def save_npz(path: Union[str, Path], **payload: Any) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **payload)
    return path


def model_state_dict(state_dict):
    """Remove the Lightning prefix while preserving nested layers named model."""
    model = {name[6:]: value for name, value in state_dict.items() if name.startswith("model.")}
    return model or state_dict


def _copy_config(config_like: Optional[Union[DictConfig, dict]]) -> Optional[DictConfig]:
    """Return a mutable DictConfig copy for easier manipulation."""

    if config_like is None:
        return None
    if isinstance(config_like, DictConfig):
        return OmegaConf.create(OmegaConf.to_container(config_like, resolve=False))
    if isinstance(config_like, dict):
        return OmegaConf.create(config_like)
    return None


def require_full_neighbor_list(model, *, data_config=None) -> None:
    """Reject known training-time caps before replacing graphs with LAMMPS pairs.

    Inspect the checkpoint's original data settings as well as the live model.
    A graph probe after disabling internal neighbor lists cannot find a lost cap.
    """
    from omegaconf.errors import InterpolationResolutionError

    def check(limit, location):
        if limit is not None:
            raise ValueError(
                f"Cannot deploy {location}.max_neighbors={limit} with a full LAMMPS neighbor list. "
                "The extra neighbors would change the trained model's graph."
            )

    def check_transform(transform, location):
        if isinstance(transform, abc.Mapping):
            check(transform.get("max_neighbors"), location)
            neighbor = transform.get("neighbor_list")
        else:
            check(getattr(transform, "max_neighbors", None), location)
            neighbor = getattr(transform, "neighbor_list", None)
        if neighbor is not None and not isinstance(neighbor, str):
            check_transform(neighbor, location + ".neighbor_list")

    def data_path(mapping, key):
        try:
            return mapping.get(key)
        except InterpolationResolutionError:
            # A training data path may reference an environment variable that
            # is absent at deployment. Don't resolve it to inspect shared caps.
            return None

    if isinstance(data_config, abc.Mapping):
        # Mirror build_datamodule's shallow domain overrides. An explicit null
        # can remove a shared limit, and string paths inherit shared defaults.
        paths = data_path(data_config, "datapath")
        domains = paths if isinstance(paths, abc.Mapping) and paths else (None,)
        for name in domains:
            entry = data_path(paths, name) if name is not None else None
            data = ChainMap(entry, data_config) if isinstance(entry, abc.Mapping) else data_config
            location = f"data.datapath.{name}" if name is not None else "data"
            if data.get("data_type") == "Bamboo":
                continue
            if data.get("compute_neighbor_list", True):
                check(data.get("max_neighbors"), location)
            for i, transform in enumerate(data.get("transforms") or ()):
                check_transform(transform, f"{location}.transforms[{i}]")

    if isinstance(model, abc.Mapping):
        # A new user config can replace the original input modules when
        # reconstructing a state-dict checkpoint. Inspect the saved graph first.
        inputs = model.get("input_modules") or ()
        if isinstance(inputs, abc.Mapping):
            inputs = inputs.values()
        for i, layer in enumerate(inputs):
            if isinstance(layer, abc.Mapping) and layer.get("compute_neighbor_list"):
                check_transform(layer.get("batch_neighbor_list"), f"model.input_modules[{i}].batch_neighbor_list")
    elif isinstance(model, torch.nn.Module):
        for name, module in model.named_modules():
            if isinstance(module, NeighborListTransform):
                check(module.max_neighbors, name or "model")
            batch_nl = getattr(module, "batch_nl", None)
            if batch_nl is not None:
                check_transform(batch_nl, f"{name or 'model'}.batch_nl")


def load_trained_model(
    model_file: Union[str, Path],
    device = None,
    load_compiled: bool = True,
    load_weights_only: bool = False,
    cfg: Optional[DictConfig] = None,
    *,
    require_full_neighbors: bool = False,
) -> torch.nn.Module:
    """Load a trained model or checkpoint and return a torch.nn.Module."""
    from curator.layer.wrappers import get_config_wrapper_config, get_model_wrapper_config
    from curator.layer.wrappers.utils import temporary_default_dtype
    from curator.model.checkpoint_upgrade import _register_legacy_outputspec, _upgrade_legacy_checkpoint_model
    from curator.model.conversion import convert_model_wrapper, restore_checkpoint_force_output
    from curator.model.external import is_external_model_spec, load_external_model

    model_file = Path(model_file)
    if require_full_neighbors and cfg is not None:
        require_full_neighbor_list(cfg.get("model"), data_config=cfg.get("data"))

    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def _to_container(config_like):
        if isinstance(config_like, DictConfig):
            return OmegaConf.to_container(config_like, resolve=False)
        return config_like

    def _compose_model_config(model_config, *, data_config=None, task_config=None):
        bundle = OmegaConf.create({"model": _to_container(model_config)})
        if data_config is not None:
            bundle.data = _to_container(data_config)
        if task_config is not None:
            bundle.task = _to_container(task_config)
        return bundle.model

    def _torch_load(model_file: Path, device, load_weights_only: bool):
        try:
            return torch.load(model_file, map_location=torch.device(device), weights_only=load_weights_only)
        except TypeError:
            return torch.load(model_file, map_location=torch.device(device))

    # TorchScript
    if model_file.suffix == '.pt' and load_compiled:
        try:
            model = torch.jit.load(model_file, map_location=torch.device(device))
        except RuntimeError as exc:
            if "cuda" in str(exc).lower() and str(device).startswith("cuda"):
                device = torch.device("cpu")
                model = torch.jit.load(model_file, map_location=device)
            else:
                raise
        try:
            model.to(device)
        except Exception:
            pass
        if require_full_neighbors:
            require_full_neighbor_list(model)
        return model

    _register_legacy_outputspec()
    try:
        obj = _torch_load(model_file, device, load_weights_only)
    except RuntimeError as exc:
        if "cuda" in str(exc).lower() and str(device).startswith("cuda"):
            device = torch.device("cpu")
            obj = _torch_load(model_file, device, load_weights_only)
        else:
            raise

    cfg_copy = _copy_config(cfg)
    if cfg_copy is not None:
        normalize_config_sequences(cfg_copy)

    if isinstance(obj, torch.nn.Module):
        obj = _upgrade_legacy_checkpoint_model(obj)
        if require_full_neighbors:
            require_full_neighbor_list(obj)
        obj.to(device)
        return obj

    if not isinstance(obj, dict):
        raise TypeError(f"Unsupported checkpoint format at {model_file}.")

    stored_model = obj.get("model")
    if require_full_neighbors:
        original = stored_model if isinstance(stored_model, torch.nn.Module) else (
            obj.get("model_params") or obj.get("model_cfg")
        )
        require_full_neighbor_list(original, data_config=obj.get("data_params"))
    if isinstance(stored_model, torch.nn.Module):
        stored_model = _upgrade_legacy_checkpoint_model(stored_model)
        obj["model"] = stored_model
        stored_wrapper = get_model_wrapper_config(stored_model)
    else:
        stored_wrapper = get_config_wrapper_config(obj.get("wrapper_config"))

    if not load_weights_only and isinstance(stored_model, torch.nn.Module):
        stored_model.to(device)
        return stored_model

    external_spec = obj.get("external_model_spec")
    is_external = isinstance(external_spec, str) and is_external_model_spec(external_spec)
    saved_dtype = None
    if is_external:
        state_dict = obj.get("state_dict")
        if state_dict is None:
            raise ValueError("Checkpoint is missing a state_dict.")
        model_state = model_state_dict(state_dict)
        saved_dtype = next((value.dtype for value in model_state.values()
                            if torch.is_tensor(value) and value.is_floating_point()), None)
        with temporary_default_dtype(saved_dtype):
            model = load_external_model(external_spec, device=torch.device("cpu"))
        if saved_dtype is not None:
            model = model.to(dtype=saved_dtype)
    else:
        model_cfg = cfg_copy.model if cfg_copy is not None else obj.get("model_params") or obj.get("model_cfg")
        model_cfg = _copy_config(model_cfg)
        if model_cfg is None:
            raise ValueError("Checkpoint does not contain model parameters to instantiate.")
        model_cfg = _compose_model_config(
            model_cfg,
            data_config=(cfg_copy.data if cfg_copy is not None else obj.get("data_params")),
            task_config=(cfg_copy.task if cfg_copy is not None and "task" in cfg_copy else None),
        )
        _listify_config_field(model_cfg, "input_modules")
        _listify_config_field(model_cfg, "output_modules")
        model = instantiate(model_cfg, _convert_="all")

    if stored_wrapper is not None:
        model = convert_model_wrapper(model, stored_wrapper, target_dtype=saved_dtype)
    model = restore_checkpoint_force_output(model, obj)
    if is_external:
        model._curator_external_model_spec = external_spec
        model._curator_checkpoint_save_mode = "state_dict"

    data_cfg = cfg_copy.data if cfg_copy is not None else obj.get('data_params') if isinstance(obj, dict) else None
    data_cfg = _copy_config(data_cfg)
    if data_cfg is not None and not is_external:
        datamodule = instantiate(data_cfg, _convert_="all")
        if hasattr(datamodule, 'setup'):
            datamodule.setup()
        if hasattr(model, 'initialize_modules'):
            model.initialize_modules(datamodule)

    state_dict = obj.get("state_dict")
    if state_dict is None and isinstance(stored_model, torch.nn.Module):
        state_dict = stored_model.state_dict()
    if state_dict is None:
        raise ValueError("Checkpoint is missing a state_dict.")
    if is_external:
        # Buffers can deliberately have different dtypes from the parameters.
        # Preserve them when the installed Torch supports assignment.
        from inspect import signature
        options = {"assign": True} if "assign" in signature(model.load_state_dict).parameters else {}
        model.load_state_dict(model_state, strict=True, **options)
    else:
        model.load_state_dict(
            {name.removeprefix("model."): value for name, value in state_dict.items()},
            strict=False,
        )
    if "energy_derivative_scaling_version" in obj and hasattr(model, "set_energy_derivative_scaling"):
        model.set_energy_derivative_scaling(obj["energy_derivative_scaling_version"])
    if require_full_neighbors:
        require_full_neighbor_list(model)
    model.to(device)
    return model


def load_model(
    model_file: Union[str, Path],
    device = None,
    load_compiled: bool = True,
    load_weights_only: bool = False,
    cfg: Optional[DictConfig] = None,
    *,
    require_full_neighbors: bool = False,
) -> torch.nn.Module:
    if isinstance(model_file, str):
        from curator.model.adapter import is_external_model_spec, load_external_model

        if is_external_model_spec(model_file):
            model = load_external_model(model_file, device=device)
            if require_full_neighbors:
                require_full_neighbor_list(model, data_config=cfg.get("data") if cfg is not None else None)
            return model
    return load_trained_model(
        model_file,
        device=device,
        load_compiled=load_compiled,
        load_weights_only=load_weights_only,
        cfg=cfg,
        require_full_neighbors=require_full_neighbors,
    )


def load_models(
    model_like: Union[str, Path, torch.nn.Module, List[Union[str, Path, torch.nn.Module]]],
    device = None,
    load_compiled: bool = True,
    load_weights_only: bool = False,
    cfg: Optional[DictConfig] = None,
    *,
    require_full_neighbors: bool = False,
) -> List[torch.nn.Module]:
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Normalize OmegaConf list/tuple containers into plain Python lists for type checks.
    if isinstance(model_like, ListConfig):
        model_like = list(model_like)

    # for single model passed with str
    if not isinstance(model_like, (list, tuple)):
        model_like = [model_like]
    
    # for list of models passed with nn.Module
    if all(isinstance(m, torch.nn.Module) for m in model_like):
        models = list(model_like)
        for m in models:
            if require_full_neighbors:
                require_full_neighbor_list(m, data_config=cfg.get("data") if cfg is not None else None)
            try:
                m.to(device)
            except Exception:
                pass
        return models
    
    # Resolve run directories once. load_model also handles external model specs.
    from curator.model.adapter import is_external_model_spec

    models: List[torch.nn.Module] = []
    for source in model_like:
        if not isinstance(source, (str, Path)):
            raise TypeError("List elements must be all nn.Module or all str/Path.")
        if not (isinstance(source, str) and is_external_model_spec(source)):
            selected = find_best_model(source)
            if selected is None:
                raise FileNotFoundError(
                    f"Could not find a model file in '{source}'. Expected a file path or a run directory."
                )
            source, _ = selected
        models.append(load_model(
            source, device, load_compiled, load_weights_only=load_weights_only, cfg=cfg,
            require_full_neighbors=require_full_neighbors,
        ))
    return models


def find_best_model(run_path: Union[str, Path], *, resume=False) -> Optional[Tuple[Path, Optional[float]]]:
    """Prefer an explicit file, otherwise select ranked weights or the recorded restart point."""
    run_path = Path(run_path)
    if run_path.is_file():
        return run_path, None

    directory = run_path.absolute()
    run = directory.parent if directory.name == "model_path" else directory
    root = directory.resolve()

    def is_checkpoint(path):
        # A copied run may still name an existing checkpoint in its old location.
        try:
            return path.suffix == ".ckpt" and path.resolve().is_relative_to(root) and path.is_file()
        except (OSError, RuntimeError, ValueError):
            return False

    try:
        training = training_section(read_json(run / "manifest.json"), backend="torch")
        artifacts = as_dict(training.get("artifacts"))
    except (OSError, ValueError, TypeError, RecursionError):
        training, artifacts = {}, {}
    if resume and "last_checkpoint" in artifacts:
        last = artifacts["last_checkpoint"]
        if not last or not training.get("resumable", True):
            raise ValueError("This training manifest has no resumable last checkpoint.")
        if not is_checkpoint(run / last):
            raise FileNotFoundError(f"Recorded last checkpoint unavailable in {directory}: {last}")
        return run / last, None
    try:
        source = artifacts.get("best_checkpoint")
        if "best_checkpoint" in artifacts and source is None:
            # A new run can reach a step limit before the first validation.
            last = artifacts.get("last_checkpoint")
            if training.get("status") == "completed" and last and is_checkpoint(run / last):
                return run / last, None
            return None
        if isinstance(source, str) and is_checkpoint(run / source):
            monitor = training.get("monitor")
            best = monitor.get("best") if isinstance(monitor, dict) else None
            score = float(best) if type(best) in (float, int) else None
            return run / source, score if score is not None and np.isfinite(score) else None
    except (OSError, ValueError, TypeError, OverflowError, RecursionError):
        # Older runs may have no manifest or an incomplete training record.
        pass

    # A stopped Lightning process may have written checkpoints but no
    # completed manifest. An explicit resume still wants the latest state.
    folders = [run_path] if directory != run else [run_path, run_path / "model_path"]
    if resume:
        for folder in folders:
            candidates = [p for p in folder.glob("last*.ckpt")
                          if re.fullmatch(r"last(?:-v\d+)?", p.stem) and is_checkpoint(p)]
            if candidates:
                return max(candidates, key=lambda p: p.stat().st_mtime_ns), None

    # Keep the legacy preference for files directly in the supplied directory.
    for folder in folders:
        checkpoints = [p for p in folder.glob("*.ckpt") if is_checkpoint(p)]
        best_path, best_score = None, float("inf")
        for path in checkpoints:
            if not path.name.startswith("best_model_"):
                continue
            try:
                score = float(path.stem.rsplit("=", 1)[-1])
            except ValueError:
                continue
            if score < best_score:
                best_path, best_score = path, score
        if best_path is not None:
            return best_path, best_score
        if checkpoints:
            return max(checkpoints, key=lambda p: p.stat().st_mtime), None
    return None


class CustomFormatter(logging.Formatter):
    format = "%(asctime)s: %(message)s"
    time_format = "%Y-%m-%d %H:%M:%S"
     
    FORMATS = {
        logging.DEBUG: format,
        logging.INFO: "%(message)s",
        logging.WARNING: format,
        logging.ERROR: format,
        logging.CRITICAL: format
    }

    def format(self, record):
        log_fmt = self.FORMATS.get(record.levelno)
        formatter = logging.Formatter(log_fmt, self.time_format)
        return formatter.format(record)

_LOGO_LOGGED = False


def update_config_from_datamodule(
    config: DictConfig,
    datamodule: Any,
    logger: Optional[logging.Logger] = None,
) -> None:
    """
    Update config based on datamodule contents.

    This function intentionally stays on the generic config-update path:
    infer species and default heads, but do not mutate the model structure here.
    Domain-aware model preparation happens later in the training flow.
    """
    def _is_auto(value) -> bool:
        return value is None or (isinstance(value, str) and value.lower() == "auto")

    def _ensure_list(value, default=None) -> List:
        if value is None:
            return list(default or [])
        if isinstance(value, str):
            return [value]
        return list(value)

    def _unique_preserve_order(values: List) -> List:
        unique: List = []
        for value in values:
            if value not in unique:
                unique.append(value)
        return unique

    def _update_heads_cfg(cfg: DictConfig, keypath: str, heads: List) -> None:
        heads_cfg = OmegaConf.select(cfg, keypath)
        if isinstance(heads_cfg, DictConfig) and "_target_" in heads_cfg:
            OmegaConf.update(cfg, f"{keypath}.heads", heads, force_add=True)
        else:
            OmegaConf.update(cfg, keypath, heads, force_add=True)

    def _has_configured_representation_readout(cfg: DictConfig) -> bool:
        readout_cfg = OmegaConf.select(cfg, "model.representation.readout")
        return isinstance(readout_cfg, DictConfig) and "_target_" in readout_cfg

    def _readout_has_explicit_outputs(cfg: DictConfig) -> bool:
        if not _has_configured_representation_readout(cfg):
            return False

        readout_heads = OmegaConf.select(cfg, "model.representation.readout.heads")
        if isinstance(readout_heads, (ListConfig, list)) and len(readout_heads) > 0:
            return True
        if isinstance(readout_heads, str) and readout_heads.lower() != "auto":
            return True

        readout_heads_by_domain = OmegaConf.select(cfg, "model.representation.readout.heads_by_domain")
        if isinstance(readout_heads_by_domain, (DictConfig, dict)) and len(readout_heads_by_domain) > 0:
            return True

        return False

    def _update_representation_heads(cfg: DictConfig, heads: List) -> None:
        if _has_configured_representation_readout(cfg):
            OmegaConf.update(cfg, "model.representation.readout.heads", heads, force_add=True)
        else:
            OmegaConf.update(cfg, "model.representation.heads", heads, force_add=True)

    def _update_representation_heads_by_domain(
        cfg: DictConfig,
        heads_by_domain: Dict[str, List],
    ) -> None:
        if _has_configured_representation_readout(cfg):
            OmegaConf.update(cfg, "model.representation.readout.heads_by_domain", heads_by_domain, force_add=True)
            OmegaConf.update(cfg, "model.representation.readout.domains", list(heads_by_domain.keys()), force_add=True)
            return

        merged_heads: List = []
        for domain_heads in heads_by_domain.values():
            for head in domain_heads:
                if head not in merged_heads:
                    merged_heads.append(head)
        OmegaConf.update(cfg, "model.representation.heads", merged_heads or ["energy"], force_add=True)
        if logger is not None and len(heads_by_domain) > 1:
            logger.warning(
                "Per-domain heads requested but model.representation.readout is not configurable in the "
                "config snapshot; storing merged representation heads %s in config while domain-specific "
                "readout heads will be applied when the model is promoted to multi-domain.",
                merged_heads or ["energy"],
            )

    def _update_rescale_heads(cfg: DictConfig, heads: List) -> None:
        output_modules = OmegaConf.select(cfg, "model.output_modules")
        if isinstance(output_modules, (DictConfig, dict)) and "global_rescale_shift" in output_modules:
            _update_heads_cfg(cfg, "model.output_modules.global_rescale_shift.heads", heads)
            return
        if isinstance(output_modules, (ListConfig, list)):
            for idx, item in enumerate(output_modules):
                if not isinstance(item, (DictConfig, dict)):
                    continue
                target = item.get("_target_")
                if target and "RescaleShift" in str(target):
                    _update_heads_cfg(cfg, f"model.output_modules.{idx}.heads", heads)
                    return

    # Update config.data.species from datamodule or contexts.
    if hasattr(datamodule, "species") and _is_auto(getattr(datamodule, "species", None)):
        inferred = datamodule._get_species()
        config.data.species = inferred
    elif not hasattr(datamodule, "species") and hasattr(datamodule, "build_contexts"):
        try:
            ctxs = datamodule.build_contexts([])
            if "global" in ctxs and ctxs["global"].species:
                inferred = ctxs["global"].species
                config.data.species = inferred
        except Exception:
            pass

    # Update heads for the generic model path.
    data_heads = OmegaConf.select(config, "data.heads")
    if _is_auto(data_heads) or data_heads is None:
        data_heads = ["energy"]
    data_heads = _ensure_list(data_heads, default=["energy"])
    shared_rescale_shift_heads = OmegaConf.select(config, "data.rescale_shift_heads")
    shared_rescale_shift_heads = _ensure_list(shared_rescale_shift_heads, default=[])

    readout_heads = OmegaConf.select(config, "model.representation.readout.heads")
    should_update_heads = not _readout_has_explicit_outputs(config) and (
        _is_auto(readout_heads)
        or (
            isinstance(readout_heads, (ListConfig, list))
            and list(readout_heads) == ["energy"]
        )
    )
    domain_modules = getattr(datamodule, "domain_modules", None)
    if domain_modules:
        heads_by_domain: Dict[str, List] = {}
        rescale_heads = []
        domain_to_id = getattr(datamodule, "domain_to_id", {}) or {}
        for domain_name, domain_dm in domain_modules.items():
            domain_key = str(domain_to_id.get(domain_name, domain_name))
            domain_heads = _ensure_list(getattr(domain_dm, "heads", None), default=data_heads)
            heads_by_domain[domain_key] = _unique_preserve_order(domain_heads)

            domain_rescale = [properties.energy]
            for key in _ensure_list(
                getattr(domain_dm, "rescale_shift_heads", None),
                default=shared_rescale_shift_heads,
            ):
                if key not in domain_rescale:
                    domain_rescale.append(key)

            for key in domain_rescale:
                rescale_heads.append({"key": key, "domains": [domain_key]})

        if should_update_heads:
            merged_heads: List = []
            for domain_heads in heads_by_domain.values():
                for head in domain_heads:
                    if head not in merged_heads:
                        merged_heads.append(head)
            _update_heads_cfg(config, "model.heads", merged_heads or ["energy"])
            _update_representation_heads_by_domain(config, heads_by_domain)

        _update_rescale_heads(
            config,
            rescale_heads or [{"key": "energy", "domains": list(heads_by_domain.keys())}],
        )
    else:
        rescale_heads = [properties.energy]
        for key in shared_rescale_shift_heads:
            if key not in rescale_heads:
                rescale_heads.append(key)

        if should_update_heads:
            _update_heads_cfg(config, "model.heads", data_heads)
            _update_representation_heads(config, data_heads)

        _update_rescale_heads(config, rescale_heads or [properties.energy])

    # If we are not using multi-domain loaders, strip dataloader_idx suffixes.
    if not hasattr(datamodule, "domain_modules"):
        def _strip_idx(value: Optional[str]) -> Optional[str]:
            if isinstance(value, str) and value.endswith("/dataloader_idx_0"):
                return value.replace("/dataloader_idx_0", "")
            return value

        sched_monitor = OmegaConf.select(config, "task.scheduler_monitor")
        sched_monitor = _strip_idx(sched_monitor)
        if sched_monitor is not None:
            OmegaConf.update(config, "task.scheduler_monitor", sched_monitor, force_add=True)

        callbacks = OmegaConf.select(config, "trainer.callbacks")
        if isinstance(callbacks, (ListConfig, list)):
            for idx, cb in enumerate(callbacks):
                if not isinstance(cb, (DictConfig, dict)):
                    continue
                monitor = cb.get("monitor", None)
                monitor = _strip_idx(monitor)
                if monitor is not None:
                    OmegaConf.update(config, f"trainer.callbacks.{idx}.monitor", monitor, force_add=True)

    if hasattr(datamodule, "log_summary"):
        summary = datamodule.log_summary()
        if summary:
            (logger or logging.getLogger(__name__)).info("%s", summary)

# Ugly workaround for specifying config files outside of the package
def _broadcast(src: torch.Tensor, other: torch.Tensor, dim: int) -> torch.Tensor:
    if dim < 0:
        dim = other.dim() + dim
    if src.dim() == 1:
        for _ in range(0, dim):
            src = src.unsqueeze(0)
    for _ in range(src.dim(), other.dim()):
        src = src.unsqueeze(-1)
    src = src.expand_as(other)
    return src

def scatter_add(
    src: torch.Tensor,
    index: torch.Tensor,
    dim: int = -1,
    out: Optional[torch.Tensor] = None,
    dim_size: Optional[int] = None,
) -> torch.Tensor:
    """
    Sums all values from the `src` tensor into `out` at the indices specified in the `index` tensor
    along the dimension `dim`. If `out` is not provided, it will be automatically created with the correct size.

    Args:
        src (torch.Tensor): The source tensor.
        index (torch.Tensor): The indices of elements to scatter.
            Must have the same size as `src` at dimension `dim` or be broadcastable to that size.
        dim (int): The axis along which to index. Negative values wrap around.
        out (torch.Tensor, optional): The destination tensor.
        dim_size (int, optional): Output length along dim when out is absent.
            This preserves isolated nodes even for a graph with no edges.

    Returns:
        torch.Tensor: The resulting tensor with the summed values scattered at the specified indices.
    """
    index = _broadcast(index, src, dim)
    if out is None:
        output_size = list(src.size())
        if dim_size is None:
            dim_size = int(index.max()) + 1 if index.numel() else 0
        output_size[dim] = dim_size
        out = src.new_zeros(output_size)

    # Perform scatter add
    out.scatter_add_(dim, index, src)

    return out

def scatter_mean(src: torch.Tensor, index: torch.Tensor, dim: int = -1, out: Optional[torch.Tensor] = None) -> torch.Tensor:
    """
    Computes the mean of all values from the `src` tensor into `out` at the indices specified in the `index` tensor
    along the dimension `dim`. If `out` is not provided, it will be automatically created to have the correct size.

    Args:
        src (torch.Tensor): The source tensor.
        index (torch.Tensor): The indices of elements to scatter. Must have the same size as `src` at dimension `dim`.
        dim (int): The axis along which to index. Negative values wrap around.
        out (torch.Tensor, optional): The destination tensor.

    Returns:
        torch.Tensor: The resulting tensor with the mean values scattered at the specified indices.
    """
    index = _broadcast(index, src, dim)

    if out is None:
        # Determine size of output tensor along dimension `dim`
        output_size = list(src.size())
        output_size[dim] = int(index.max()) + 1  # Size along dim is max index + 1
        out = torch.zeros(output_size, dtype=src.dtype, device=src.device)
        out_count = torch.zeros_like(out)
    else:
        out_count = torch.zeros_like(out)

    # Compute sum of values
    out.scatter_add_(dim, index, src)

    # Count number of occurrences at each index
    ones = torch.ones_like(src, dtype=src.dtype)
    out_count.scatter_add_(dim, index, ones)

    # Avoid division by zero
    zero_mask = out_count == 0
    out_count[zero_mask] = 1

    # Compute mean
    out = out / out_count

    return out

def scatter_max(src: torch.Tensor, index: torch.Tensor, dim: int = -1, out: torch.Tensor = None) -> torch.Tensor:
    """
    Computes the maximum of all values from the `src` tensor into `out` at the indices specified in the `index` tensor
    along the dimension `dim`.

    Args:
        src (torch.Tensor): The source tensor.
        index (torch.Tensor): The indices of elements to scatter.
            Must have the same size as `src` at dimension `dim` or be broadcastable to that size.
        dim (int): The axis along which to index. Negative values wrap around.
        out (torch.Tensor, optional): The destination tensor. If None, a new tensor is created.

    Returns:
        torch.Tensor: The resulting tensor with the maximum values scattered at the specified indices.
    """
    index = _broadcast(index, src, dim)

    # Determine size of output tensor along dimension `dim`
    output_size = list(src.size())
    output_size[dim] = int(index.max()) + 1  # Size along dim is max index + 1

    # Initialize out tensor with minimum possible values
    if out is None:
        out = torch.full(output_size, torch.finfo(src.dtype).min, dtype=src.dtype, device=src.device)
    else:
        out.fill_(torch.finfo(src.dtype).min)

    # Compute maximum values
    out.scatter_(dim, index, torch.max(out.gather(dim, index), src))

    return out

def scatter_min(src: torch.Tensor, index: torch.Tensor, dim: int = -1, out: torch.Tensor = None) -> torch.Tensor:
    """
    Computes the minimum of all values from the `src` tensor into `out` at the indices specified in the `index` tensor
    along the dimension `dim`.

    Args:
        src (torch.Tensor): The source tensor.
        index (torch.Tensor): The indices of elements to scatter.
            Must have the same size as `src` at dimension `dim` or be broadcastable to that size.
        dim (int): The axis along which to index. Negative values wrap around.
        out (torch.Tensor, optional): The destination tensor. If None, a new tensor is created.

    Returns:
        torch.Tensor: The resulting tensor with the minimum values scattered at the specified indices.
    """
    index = _broadcast(index, src, dim)

    # Determine size of output tensor along dimension `dim`
    output_size = list(src.size())
    output_size[dim] = int(index.max()) + 1

    # Initialize out tensor with maximum possible values
    if out is None:
        out = torch.full(output_size, torch.finfo(src.dtype).max, dtype=src.dtype, device=src.device)
    else:
        out.fill_(torch.finfo(src.dtype).max)

    # Compute minimum values
    out.scatter_(dim, index, torch.min(out.gather(dim, index), src))

    return out


def camel_to_snake(name: str) -> str:
    s1 = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", name)
    return s1.lower()


def ensure_list(value: Any):
    if isinstance(value, DictConfig):
        return [value[k] for k in value.keys()]
    if isinstance(value, dict):
        return list(value.values())
    if isinstance(value, ListConfig):
        return list(value)
    return value


class EarlyStopping:
    def __init__(self, patience=5, min_delta=0):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.early_stop = False

    def __call__(self, val_loss, best_loss):
        if val_loss - best_loss > self.min_delta:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
        return self.early_stop


def deploy_model(model, file_path: str):
    compiled_model = script(model)
    compiled_model.save(file_path)


def scatter_reduce(
    src: torch.Tensor,
    index: torch.Tensor,
    dim: int = -1,
    out: torch.Tensor = None,
    reduce: Literal["sum", "mean", "max", "min"] = "sum",
    include_self: bool = False,
) -> torch.Tensor:
    if reduce not in ["sum", "mean", "max", "min"]:
        raise ValueError(
            f"Invalid reduce operation '{reduce}'. Supported operations: 'sum', 'mean', 'max', 'min'."
        )

    index = _broadcast(index, src, dim)
    output_size = list(src.size())
    output_size[dim] = int(index.max()) + 1

    if out is None:
        if reduce in ["sum", "mean"]:
            out = torch.zeros(output_size, dtype=src.dtype, device=src.device)
        elif reduce == "max":
            out = torch.full(
                output_size, torch.finfo(src.dtype).min, dtype=src.dtype, device=src.device
            )
        else:
            out = torch.full(
                output_size, torch.finfo(src.dtype).max, dtype=src.dtype, device=src.device
            )
    elif not include_self:
        if reduce in ["sum", "mean"]:
            out.zero_()
        elif reduce == "max":
            out.fill_(torch.finfo(src.dtype).min)
        else:
            out.fill_(torch.finfo(src.dtype).max)

    if reduce == "sum":
        out.scatter_add_(dim, index, src)
    elif reduce == "mean":
        out.scatter_add_(dim, index, src)
        count = torch.zeros_like(out)
        ones = torch.ones_like(src, dtype=src.dtype)
        count.scatter_add_(dim, index, ones)
        zero_mask = count == 0
        count[zero_mask] = 1
        out = out / count
    elif reduce == "max":
        out.scatter_(dim, index, torch.max(out.gather(dim, index), src))
    else:
        out.scatter_(dim, index, torch.min(out.gather(dim, index), src))

    return out


def is_upper_triangular(cell):
    return np.allclose(np.tril(cell, -1), 0)


def upper_triangular_cell(atoms, verbose=False):
    if not is_upper_triangular(atoms.get_cell()):
        a, b, c, alpha, beta, gamma = atoms.cell.cellpar()
        angles = np.radians((alpha, beta, gamma))
        sin_a, sin_b, sin_g = np.sin(angles)
        cos_a, cos_b, cos_g = np.cos(angles)
        cos_p = (cos_g - cos_a * cos_b) / (sin_a * sin_b)
        cos_p = np.clip(cos_p, -1, 1)
        sin_p = np.sqrt(1 - cos_p**2)
        new_basis = [
            (a * sin_b * sin_p, a * sin_b * cos_p, a * cos_b),
            (0, b * sin_a, b * cos_a),
            (0, 0, c),
        ]
        atoms.set_cell(new_basis, scale_atoms=True)
        if verbose:
            print("Transformed to upper triangular unit cell.", flush=True)
    return atoms


def get_representation_config(model):
    rep = model.representation
    export_fn = getattr(rep, "export_init_kwargs", None)
    if callable(export_fn):
        try:
            exported = export_fn()
        except NotImplementedError:
            exported = None
        if isinstance(exported, abc.Mapping):
            return dict(exported)
    raise TypeError(
        f"{rep.__class__.__name__} does not expose export_init_kwargs() for wrapper rebuilds."
    )


def get_kmax_pairs(
    max_L: int, correlation: int, num_layers: int
) -> List[Tuple[int, int]]:
    if correlation == 2:
        raise NotImplementedError("Correlation 2 not supported yet")
    if correlation == 3:
        kmax_pairs = [[i, max_L] for i in range(num_layers - 1)]
        kmax_pairs = kmax_pairs + [[num_layers - 1, 0]]
        return kmax_pairs
    raise NotImplementedError(f"Correlation {correlation} not supported")


def transfer_symmetric_contractions(
    source_dict: Dict[str, torch.Tensor],
    target_dict: Dict[str, torch.Tensor],
    max_L: int,
    correlation: int,
    num_layers: int,
):
    kmax_pairs = get_kmax_pairs(max_L, correlation, num_layers)

    for i, kmax in kmax_pairs:
        wm = torch.concatenate(
            [
                source_dict[
                    f"products.{i}.symmetric_contractions.contractions.{k}.weights{j}"
                ]
                for k in range(kmax + 1)
                for j in ["_max", ".0", ".1"]
            ],
            dim=1,
        )
        target_dict[f"products.{i}.symmetric_contractions.sc.weight"] = wm


def _squeeze_if_compatible(src: torch.Tensor, target_shape: torch.Size) -> torch.Tensor:
    if src.shape != target_shape and src.dim() == len(target_shape) + 1 and src.shape[0] == 1:
        return src.squeeze(0)
    return src


def _expand_if_compatible(src: torch.Tensor, target_shape: torch.Size) -> torch.Tensor:
    if src.shape != target_shape and src.dim() + 1 == len(target_shape) and target_shape[0] == 1:
        return src.unsqueeze(0)
    return src


def transfer_symmetric_contractions_back(
    source_dict: Dict[str, torch.Tensor],
    target_dict: Dict[str, torch.Tensor],
    max_L: int,
    correlation: int,
    num_layers: int,
):
    kmax_pairs = get_kmax_pairs(max_L, correlation, num_layers)

    for i, kmax in kmax_pairs:
        key = f"products.{i}.symmetric_contractions.sc.weight"
        if key not in source_dict:
            continue
        weight = source_dict[key]
        offset = 0
        for k in range(kmax + 1):
            for suffix in ["_max", ".0", ".1"]:
                tgt_key = f"products.{i}.symmetric_contractions.contractions.{k}.weights{suffix}"
                if tgt_key not in target_dict:
                    continue
                width = target_dict[tgt_key].shape[1]
                target_dict[tgt_key] = weight[:, offset : offset + width]
                offset += width


def load_e3nn_weights(source_model, target_model):
    source_dict = source_model.representation.state_dict()
    target_dict = target_model.representation.state_dict()
    target_shapes = {k: v.shape for k, v in target_dict.items()}

    num_layers = len(source_model.representation.interactions)
    transfer_keys = sorted(
        key
        for key in set(source_dict.keys()) & set(target_dict.keys())
        if key.startswith(("embeddings.", "interactions.", "products.", "readout."))
        and "symmetric_contraction" not in key
    )
    for key in transfer_keys:
        target_shape = target_shapes.get(key)
        if target_shape is None:
            continue
        if key in source_dict:
            target_dict[key] = _expand_if_compatible(source_dict[key], target_shape)
        else:
            logging.warning("Key %s not found in source model", key)

    use_cueq = any(k.endswith("symmetric_contractions.sc.weight") for k in target_shapes)
    if use_cueq:
        lmax = source_model.representation.lmax
        try:
            correlation = (
                len(source_model.representation.products[0].symmetric_contractions.contractions[0].weights) + 1
            )
        except AttributeError:
            correlation = source_model.representation.products[0].symmetric_contractions.sc.contraction_degree
        transfer_symmetric_contractions(source_dict, target_dict, lmax, correlation, num_layers)

    transferred_keys = set(transfer_keys)
    remaining_keys = set(source_dict.keys()) & set(target_dict.keys()) - transferred_keys
    if use_cueq:
        remaining_keys = {k for k in remaining_keys if "symmetric_contraction" not in k}
    for key in remaining_keys:
        src_val = _expand_if_compatible(source_dict[key], target_shapes[key])
        if src_val.shape == target_shapes[key]:
            target_dict[key] = src_val
        else:
            logging.warning(
                "Shape mismatch for key %s: source %s vs target %s",
                key,
                source_dict[key].shape,
                target_shapes[key],
            )

    target_model.representation.load_state_dict(target_dict)


def load_cueq_weights(source_model, target_model):
    source_dict = source_model.representation.state_dict()
    target_dict = target_model.representation.state_dict()
    target_shapes = {k: v.shape for k, v in target_dict.items()}

    num_layers = len(target_model.representation.interactions)
    transfer_keys = sorted(
        key
        for key in set(source_dict.keys()) & set(target_dict.keys())
        if key.startswith(("embeddings.", "interactions.", "products.", "readout."))
        and "symmetric_contraction" not in key
    )
    for key in transfer_keys:
        target_shape = target_shapes.get(key)
        if target_shape is None:
            continue
        if key in source_dict:
            target_dict[key] = _squeeze_if_compatible(source_dict[key], target_shape)
        else:
            logging.warning("Key %s not found in source cueq model", key)

    lmax = getattr(source_model.representation, "lmax", None)
    try:
        correlation = (
            len(source_model.representation.products[0].symmetric_contractions.contractions[0].weights) + 1
        )
    except Exception:
        correlation = source_model.representation.products[0].symmetric_contractions.sc.contraction_degree
    if lmax is not None:
        transfer_symmetric_contractions_back(source_dict, target_dict, lmax, correlation, num_layers)

    transferred_keys = set(transfer_keys)
    remaining_keys = set(source_dict.keys()) & set(target_dict.keys()) - transferred_keys
    remaining_keys = {k for k in remaining_keys if "symmetric_contraction" not in k}
    for key in remaining_keys:
        src_val = _squeeze_if_compatible(source_dict[key], target_shapes[key])
        if src_val.shape == target_shapes[key]:
            target_dict[key] = src_val
    target_model.representation.load_state_dict(target_dict)
