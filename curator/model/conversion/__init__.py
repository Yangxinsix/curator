"""Model conversion entry points and the transform registry.

The package keeps the original class and helper names for checkpoint and
script compatibility. Loaders and constructors remain independently
replaceable at this path. Third-party runtimes load on demand.
"""

from __future__ import annotations

import copy
import importlib
import io
import logging
import re
import sys
from functools import partial
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Tuple, Union

import torch
import torch.serialization as torch_serialization
from ase.data import chemical_symbols

from curator.data import properties
from curator.data.properties import HeadConfig
from curator.layer import (
    AgnesiTransform,
    AtomwiseNN,
    AtomwiseReduce,
    DirectForceOutput,
    EnergyHessianOutput,
    ForceOutput,
    GlobalRescaleShift,
    GradientOutput,
    MACEAtomwiseNN,
    MultiDomainAtomwiseNN as MultiDomainAtomwiseNN,
    MultiDomainMACEAtomwiseNN as MultiDomainMACEAtomwiseNN,
    PairRepulsionEnergy,
    PairwiseDistance,
    RealAgnosticDensityInteractionBlock,
    RealAgnosticDensityResidualInteractionBlock,
    RealAgnosticInteractionBlock,
    RealAgnosticResidualInteractionBlock,
    SoftTransform,
    ZBLBasis,
)
from curator.layer._rescale import MultiDomainRescaleShift

from ..base import NeuralNetworkPotential
from ..mace import MACE
from ..multi_domain import (
    MultiDomainPotential,
    apply_domain_set,
    convert_multi_to_selected_domains,
    convert_multi_to_single_domain,
    convert_single_to_multi_domain,
    _available_model_domains as _available_model_domains,
    _resolve_domain_selector as _resolve_domain_selector,
    _resolve_model_domains as _resolve_model_domains,
)
from ..nequip import Nequip
from .mace import (
    _build_curator_mace_model,
    _build_mace_from_curator_impl,
    _create_curator_mace_representation,
    _load_official_mace_energy_head,
    _load_official_mace_model,
    transform_mace_to_qeq,
)
from .nequip import (
    _create_model_from_nequip_impl,
    _load_official_nequip_saved_model,
    _unwrap_official_nequip_model,
)
from .weights import (
    _coerce_state_tensor_shape,
    _load_energy_readout_from_source,
    _load_external_mapping,
    _load_pretrained_weights_from_model_impl,
    _load_state_dict_by_shape,
)

logger = logging.getLogger(__name__)

_convert_single_to_multi_domain_impl = convert_single_to_multi_domain
_convert_multi_to_single_domain_impl = convert_multi_to_single_domain
_convert_multi_to_selected_domains_impl = convert_multi_to_selected_domains


def _create_model_from_mace_impl(
    mace_model,
    head: Optional[Union[str, int]] = None,
    *,
    mode: Literal["auto", "single", "multi"] = "auto",
):
    heads = list(getattr(mace_model, "heads", []) or [])
    if mode not in {"auto", "single", "multi"}:
        raise ValueError(f"Unsupported MACE conversion mode {mode!r}.")
    if mode == "auto":
        mode = "multi" if head is None and len(heads) > 1 else "single"

    if head is None:
        if len(heads) <= 1:
            domain_to_head_idx = {"0": 0}
        else:
            domain_to_head_idx: Dict[str, int] = {}
            for idx, official_head in enumerate(heads):
                domain = str(official_head).strip()
                if not domain or domain in domain_to_head_idx:
                    domain = str(idx)
                domain_to_head_idx[domain] = idx
    elif len(heads) <= 1:
        domain_to_head_idx = {"0": 0}
    elif isinstance(head, int):
        if head < 0 or head >= len(heads):
            raise ValueError(f"Head index {head} out of range for heads={heads}")
        domain_to_head_idx = {"0": int(head)}
    else:
        head_name = str(head)
        if head_name not in heads:
            raise ValueError(f"Head {head_name} not found in heads={heads}")
        domain_to_head_idx = {"0": heads.index(head_name)}

    return _build_curator_mace_model(
        mace_model,
        domain_to_head_idx,
        mode=mode,
    )


def _load_official_mace_as_curator_impl(
    model_ref: Union[str, Path],
    *,
    head: Optional[Union[str, int]] = None,
    device: Optional[torch.device] = None,
) -> torch.nn.Module:
    mace_model = _load_official_mace_model(model_ref, device=device)
    curator_model = create_model_from_mace(mace_model, head=head)
    if device is not None:
        curator_model.to(torch.device(device))
    return curator_model


def _load_official_nequip_as_curator_impl(
    model_ref: Union[str, Path],
    *,
    device: Optional[torch.device] = None,
    compile_mode: str = "eager",
) -> torch.nn.Module:
    if device is None:
        device = torch.device("cpu")
    official_model = _load_official_nequip_saved_model(model_ref, compile_mode=compile_mode)
    curator_model = create_model_from_nequip(official_model)
    curator_model.to(torch.device(device))
    return curator_model


def _convert_model_wrapper_impl(
    model: torch.nn.Module,
    wrapper_config,
    *,
    target_dtype: torch.dtype | None = None,
) -> torch.nn.Module:
    from curator.layer.wrappers import WrapperConfig, apply_wrappers, get_model_wrapper_config, resolve_wrapper_config
    from curator.utils import load_cueq_weights, load_e3nn_weights

    if not isinstance(wrapper_config, WrapperConfig):
        raise TypeError(
            f"convert_model_wrapper expects WrapperConfig, got {type(wrapper_config)!r}."
        )

    source_cfg = get_model_wrapper_config(model)
    source_model = model
    if source_cfg.adapter == "lora" and source_cfg.backend != wrapper_config.backend:
        from curator.layer.wrappers import merge_model_wrappers

        source_model = copy.deepcopy(model)
        merge_model_wrappers(source_model)
        source_model.train(model.training)
        source_model._initialized = getattr(model, "_initialized", False)
        source_model._wrapper_config = resolve_wrapper_config(backend=source_cfg.backend, adapter="none")
        wrapper_config = resolve_wrapper_config(backend=wrapper_config.backend, adapter="none")
        source_cfg = get_model_wrapper_config(source_model)
    if source_cfg.adapter == "lora" and wrapper_config.adapter != "lora":
        from curator.layer.wrappers import merge_model_wrappers

        source_model = copy.deepcopy(model)
        merge_model_wrappers(source_model)
        source_model.train(model.training)
        source_model._initialized = getattr(model, "_initialized", False)
    patched_model = apply_wrappers(source_model, wrapper_config, target_dtype=target_dtype)
    if patched_model is source_model:
        return model if source_model is not model else source_model

    if source_cfg.backend != wrapper_config.backend:
        if wrapper_config.backend == "cueq":
            load_e3nn_weights(source_model, patched_model)
        elif source_cfg.backend == "cueq":
            load_cueq_weights(source_model, patched_model)

    target_state = patched_model.state_dict()
    source_state = source_model.state_dict()
    source_aliases: Dict[str, torch.Tensor] = {}
    for source_key, source_tensor in source_state.items():
        source_aliases.setdefault(source_key, source_tensor)
        source_aliases.setdefault(source_key.replace(".base.", "."), source_tensor)
    matched: Dict[str, torch.Tensor] = {}
    for key, target_tensor in target_state.items():
        canonical_key = key.replace(".base.", ".")
        for source_tensor in (
            source_state.get(key),
            source_state.get(canonical_key),
            source_aliases.get(canonical_key),
        ):
            if source_tensor is None:
                continue
            compatible = _coerce_state_tensor_shape(source_tensor, target_tensor.shape)
            if compatible is None:
                continue
            matched[key] = compatible
            break
    if matched:
        patched_model.load_state_dict(matched, strict=False)
    return patched_model


def _convert_e3nn_to_cueq_impl(model):
    from curator.layer.wrappers import get_model_wrapper_config, resolve_wrapper_config

    wrapper_cfg = get_model_wrapper_config(model).to_dict()
    wrapper_cfg["backend"] = "cueq"
    return convert_model_wrapper(model, resolve_wrapper_config(**wrapper_cfg))


def _convert_cueq_to_e3nn_impl(model):
    from curator.layer.wrappers import get_model_wrapper_config, resolve_wrapper_config

    wrapper_cfg = get_model_wrapper_config(model).to_dict()
    wrapper_cfg["backend"] = "e3nn"
    return convert_model_wrapper(model, resolve_wrapper_config(**wrapper_cfg))


def _transform_model_to_direct_force_impl(
    model: torch.nn.Module,
    *,
    heads: Optional[List[Union[str, HeadConfig, Dict[str, Any]]]] = None,
) -> NeuralNetworkPotential:
    if not isinstance(model, NeuralNetworkPotential):
        raise TypeError(f"Expected NeuralNetworkPotential, got {type(model)}")

    # Clone the whole model once. Deep-copying outputs individually also
    # copies the parent once per bound callback and can duplicate large models.
    direct_model = copy.deepcopy(model)
    direct_model.heads = heads or [properties.energy, properties.forces]
    outputs = direct_model.output_modules
    if not any(isinstance(m, ForceOutput) and not isinstance(m, GradientOutput)
               and m.produces_forces for m in outputs):
        replacement = DirectForceOutput()
        for index, module in enumerate(outputs):
            if not isinstance(module, GradientOutput) or not module.produces_forces:
                continue
            unsupported = set(module.model_outputs) & {
                properties.stress, properties.virial, properties.edge_forces,
            }
            if unsupported:
                raise ValueError(
                    "The direct_force transform cannot preserve GradientOutput "
                    f"derivatives {sorted(unsupported)}. Configure a separate derivative output."
                )
            outputs[index] = replacement
            break
        else:
            # An energy-only model may already carry a Hessian output.
            position = next(
                (i for i, m in enumerate(outputs) if isinstance(m, EnergyHessianOutput)),
                len(outputs),
            )
            outputs.insert(position, replacement)

    needs_positions = any(
        isinstance(m, EnergyHessianOutput) or getattr(m, "is_energy_gradient_auxiliary", False)
        for m in outputs
    )
    needs_gradient = any(isinstance(m, GradientOutput) for m in outputs)
    for module in direct_model.input_modules:
        if isinstance(module, PairwiseDistance):
            module.compute_forces = needs_positions or needs_gradient
            if needs_positions:
                module.compute_distance_from_R = True
    direct_model.collect_outputs()
    direct_model.train(model.training)
    return direct_model


# Public transform and conversion entry points

# Generic weight transplant
def load_pretrained_weights_from_model(
    target_model: torch.nn.Module,
    source_model: torch.nn.Module,
) -> int:
    return _load_pretrained_weights_from_model_impl(target_model, source_model)


# MACE import/export transforms
def create_model_from_mace(
    mace_model,
    head: Optional[Union[str, int]] = None,
    *,
    mode: Literal["auto", "single", "multi"] = "auto",
):
    return _create_model_from_mace_impl(mace_model, head=head, mode=mode)


def build_mace_from_curator(curator_model):
    return _build_mace_from_curator_impl(curator_model)


def load_official_mace_as_curator(
    model_ref: Union[str, Path],
    *,
    head: Optional[Union[str, int]] = None,
    device: Optional[torch.device] = None,
) -> torch.nn.Module:
    return _load_official_mace_as_curator_impl(model_ref, head=head, device=device)


def convert_mace_to_curator(
    mace_path: Union[str, Path],
    output_path: Union[str, Path],
    *,
    device: Optional[torch.device] = None,
    head: Optional[Union[str, int]] = None,
) -> Union[str, Path]:
    model = load_official_mace_as_curator(mace_path, head=head, device=device)
    torch.save(model, output_path)
    return output_path


def load_official_nequip_as_curator(
    model_ref: Union[str, Path],
    *,
    device: Optional[torch.device] = None,
    compile_mode: str = "eager",
) -> torch.nn.Module:
    return _load_official_nequip_as_curator_impl(
        model_ref,
        device=device,
        compile_mode=compile_mode,
    )


# NequIP import transform
def create_model_from_nequip(nequip_model) -> torch.nn.Module:
    return _create_model_from_nequip_impl(nequip_model)


# Direct-force transform
def transform_model_to_direct_force(
    model: torch.nn.Module,
    *,
    heads: Optional[List[Union[str, HeadConfig, Dict[str, Any]]]] = None,
) -> NeuralNetworkPotential:
    return _transform_model_to_direct_force_impl(model, heads=heads)


def restore_checkpoint_force_output(model: torch.nn.Module, checkpoint: Any) -> torch.nn.Module:
    """Restore a transformed direct head when rebuilding from configuration."""
    if not isinstance(checkpoint, dict) or checkpoint.get("force_output_strategy") != "direct":
        return model
    if not any(isinstance(m, DirectForceOutput) for m in model.output_modules):
        model = transform_model_to_direct_force(model)

    # Native reconstruction intentionally allows some missing state. Never
    # deploy a freshly initialized head if the configured output order changed.
    state = checkpoint.get("state_dict")
    if state is not None:
        for i, module in enumerate(model.output_modules):
            if isinstance(module, DirectForceOutput):
                for name, _ in module.named_parameters():
                    key = f"output_modules.{i}.{name}"
                    if key not in state and "model." + key not in state:
                        raise ValueError(f"Cannot restore direct force head. Missing parameter {key}.")
    return model


# Wrapper/backend transforms
def convert_model_wrapper(
    model: torch.nn.Module,
    wrapper_config,
    *,
    target_dtype: torch.dtype | None = None,
) -> torch.nn.Module:
    return _convert_model_wrapper_impl(
        model,
        wrapper_config,
        target_dtype=target_dtype,
    )


def convert_e3nn_to_cueq(model):
    return _convert_e3nn_to_cueq_impl(model)


def convert_cueq_to_e3nn(model):
    return _convert_cueq_to_e3nn_impl(model)


MODEL_TRANSFORM_REGISTRY = {
    "single_to_multi_domain": convert_single_to_multi_domain,
    "multi_to_single_domain": convert_multi_to_single_domain,
    "multi_to_selected_domains": convert_multi_to_selected_domains,
    "direct_force": transform_model_to_direct_force,
    "qeq_task_growth": transform_mace_to_qeq,
    "model_wrapper": convert_model_wrapper,
    "wrapper": convert_model_wrapper,
    "e3nn_to_cueq": convert_e3nn_to_cueq,
    "cueq_to_e3nn": convert_cueq_to_e3nn,
}


def get_model_transform_registry():
    return dict(MODEL_TRANSFORM_REGISTRY)


def apply_model_transform(
    model: torch.nn.Module,
    transform: Union[str, Dict[str, Any]],
    *,
    target_dtype: torch.dtype | None = None,
) -> torch.nn.Module:
    if isinstance(transform, str):
        transform_type = transform
        transform_kwargs: Dict[str, Any] = {}
    elif isinstance(transform, dict):
        transform_type = str(transform.get("type", "")).strip()
        if not transform_type:
            raise ValueError("Transform dict must contain a non-empty 'type' field.")
        transform_kwargs = {k: v for k, v in transform.items() if k != "type"}
    else:
        raise TypeError(f"Unsupported transform spec type: {type(transform)!r}")

    if transform_type not in MODEL_TRANSFORM_REGISTRY:
        raise ValueError(
            f"Unknown model transform {transform_type!r}. "
            f"Available transforms: {sorted(MODEL_TRANSFORM_REGISTRY.keys())}."
        )

    transform_fn = MODEL_TRANSFORM_REGISTRY[transform_type]
    logger.debug(
        "Applying model transform %r with kwargs=%s",
        transform_type,
        transform_kwargs,
    )
    if transform_fn is convert_model_wrapper:
        from curator.layer.wrappers import WrapperConfig, resolve_wrapper_config

        wrapper_config = transform_kwargs.pop("wrapper_config", None)
        if isinstance(wrapper_config, WrapperConfig):
            resolved_wrapper = wrapper_config
        elif isinstance(wrapper_config, dict):
            resolved_wrapper = resolve_wrapper_config(**wrapper_config)
        else:
            resolved_wrapper = resolve_wrapper_config(**transform_kwargs)
            transform_kwargs = {}
        logger.info(
            "Applying model transform 'wrapper': backend=%s adapter=%s lora_target_groups=%s",
            resolved_wrapper.backend,
            resolved_wrapper.adapter,
            resolved_wrapper.lora_target_groups,
        )
        return transform_fn(model, resolved_wrapper, target_dtype=target_dtype, **transform_kwargs)

    if target_dtype is not None and "target_dtype" in transform_fn.__code__.co_varnames:
        transform_kwargs.setdefault("target_dtype", target_dtype)
    return transform_fn(model, **transform_kwargs)


def apply_model_transforms(
    model: torch.nn.Module,
    transforms: Optional[List[Union[str, Dict[str, Any]]]],
    *,
    target_dtype: torch.dtype | None = None,
) -> torch.nn.Module:
    if transforms:
        transform_names = [
            transform
            if isinstance(transform, str)
            else str(transform.get("type", "")).strip()
            for transform in transforms
        ]
        logger.info("Applying model transforms in order: %s", " -> ".join(transform_names))
    transformed = model
    for transform in transforms or []:
        transformed = apply_model_transform(
            transformed,
            transform,
            target_dtype=target_dtype,
        )
    return transformed


__all__ = [
    'MODEL_TRANSFORM_REGISTRY',
    'apply_model_transform',
    'apply_model_transforms',
    'build_mace_from_curator',
    'convert_cueq_to_e3nn',
    'convert_e3nn_to_cueq',
    'convert_mace_to_curator',
    'convert_model_wrapper',
    'convert_multi_to_selected_domains',
    'convert_multi_to_single_domain',
    'convert_single_to_multi_domain',
    'create_model_from_mace',
    'create_model_from_nequip',
    'get_model_transform_registry',
    '_load_official_mace_model',
    '_load_official_nequip_saved_model',
    '_unwrap_official_nequip_model',
    'load_official_mace_as_curator',
    'load_official_nequip_as_curator',
    'load_pretrained_weights_from_model',
    'transform_model_to_direct_force',
    'transform_mace_to_qeq',
]
