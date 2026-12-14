"""Transfer shape-compatible tensors and validate required external weights."""

from __future__ import annotations

import logging
from typing import Dict, List, Optional

import torch

from curator.data import properties
from curator.layer import AtomwiseNN, MACEAtomwiseNN

logger = logging.getLogger(__package__)


def _load_state_dict_by_shape(
    module: torch.nn.Module,
    state_dict: Dict[str, torch.Tensor],
    *,
    strict_shapes: bool = False,
    label: Optional[str] = None,
) -> Dict[str, List[str]]:
    current = module.state_dict()
    filtered = {}
    skipped = []
    for name, param in state_dict.items():
        if name in current and current[name].shape == param.shape:
            filtered[name] = param
        else:
            skipped.append(name)
    module.load_state_dict(filtered, strict=False)
    if strict_shapes and skipped:
        context = f" for {label}" if label else ""
        raise ValueError(
            f"Failed to load{context}: {len(skipped)} tensor(s) had missing or mismatched shapes: "
            + ", ".join(skipped[:8])
            + ("..." if len(skipped) > 8 else "")
        )
    return {"loaded": list(filtered.keys()), "skipped": skipped}


def _coerce_state_tensor_shape(
    source_tensor: torch.Tensor,
    target_shape: torch.Size,
) -> Optional[torch.Tensor]:
    if source_tensor.shape == target_shape:
        return source_tensor
    if (
        source_tensor.dim() + 1 == len(target_shape)
        and target_shape[0] == 1
        and source_tensor.shape == target_shape[1:]
    ):
        return source_tensor.unsqueeze(0)
    if (
        source_tensor.dim() == len(target_shape) + 1
        and source_tensor.shape[0] == 1
        and source_tensor.shape[1:] == target_shape
    ):
        return source_tensor.squeeze(0)
    return None


def _load_energy_readout_from_source(
    target_model: torch.nn.Module,
    source_model: torch.nn.Module,
) -> int:
    def unwrap_single_domain_module(module):
        domain_modules = getattr(module, "domain_modules", None)
        if not isinstance(domain_modules, torch.nn.ModuleDict) or len(domain_modules) == 0:
            return module
        if len(domain_modules) != 1:
            return None
        return next(iter(domain_modules.values()))

    target_readout = unwrap_single_domain_module(getattr(getattr(target_model, "representation", None), "readout", None))
    source_readout = unwrap_single_domain_module(getattr(getattr(source_model, "representation", None), "readout", None))
    if target_readout is None or source_readout is None:
        return 0
    if not isinstance(target_readout, AtomwiseNN) or not isinstance(source_readout, AtomwiseNN):
        return 0
    if getattr(source_readout, "separate_heads", False) or not getattr(target_readout, "separate_heads", False):
        return 0

    target_modules: List[torch.nn.Module]
    source_modules: List[torch.nn.Module]
    if isinstance(target_readout, MACEAtomwiseNN) or isinstance(source_readout, MACEAtomwiseNN):
        if not isinstance(target_readout, MACEAtomwiseNN) or not isinstance(source_readout, MACEAtomwiseNN):
            return 0
        if properties.energy not in getattr(target_readout, "readouts_by_head", {}):
            return 0
        if properties.energy not in getattr(target_readout, "final_readouts", {}):
            return 0
        target_modules = list(target_readout.readouts_by_head[properties.energy]) + [
            target_readout.final_readouts[properties.energy]
        ]
        source_modules = list(source_readout.readouts)
    else:
        head_modules = getattr(target_readout, "head_modules", None)
        if not isinstance(head_modules, torch.nn.ModuleDict) or properties.energy not in head_modules:
            return 0
        shared_mlp = getattr(target_readout, "shared_mlp", None)
        shared_layers = list(shared_mlp) if isinstance(shared_mlp, torch.nn.Sequential) else []
        source_layers = list(getattr(source_readout, "readout_mlp", []))
        if not source_layers:
            return 0
        target_modules = shared_layers + [head_modules[properties.energy]]
        source_modules = source_layers

    if len(target_modules) != len(source_modules):
        return 0

    loaded = 0
    for target_module, source_module in zip(target_modules, source_modules):
        loaded += len(_load_state_dict_by_shape(target_module, source_module.state_dict())["loaded"])
    return loaded


def _load_pretrained_weights_from_model_impl(
    target_model: torch.nn.Module,
    source_model: torch.nn.Module,
) -> int:
    loaded = len(_load_state_dict_by_shape(target_model, source_model.state_dict())["loaded"])
    loaded += _load_energy_readout_from_source(target_model, source_model)
    return loaded


def _load_external_mapping(
    module: torch.nn.Module,
    state_dict: Dict[str, torch.Tensor],
    *,
    label: str,
    required_prefixes: Optional[List[str]] = None,
) -> Dict[str, List[str]]:
    result = _load_state_dict_by_shape(module, state_dict)
    loaded = result["loaded"]
    if required_prefixes:
        missing = [
            prefix
            for prefix in required_prefixes
            if not any(key == prefix or key.startswith(prefix) for key in loaded)
        ]
        if missing:
            raise ValueError(
                f"Incomplete {label} mapping; missing required tensors for: {', '.join(missing)}."
            )
    elif not loaded:
        raise ValueError(f"Failed to map {label}; no compatible tensors were loaded.")

    skipped = result["skipped"]
    if skipped:
        logger.warning(
            "Partial external conversion load for %s: loaded=%d skipped=%d first_skipped=%s",
            label,
            len(loaded),
            len(skipped),
            ", ".join(skipped[:5]),
        )
    return result
