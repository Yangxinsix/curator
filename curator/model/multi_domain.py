"""Domain-aware potentials, readout selection, conversion, and data alignment."""

from __future__ import annotations

from collections import OrderedDict
import copy
from functools import partial
from typing import Any, Dict, Iterable, List, Literal, Optional, Union

import torch
from torch import nn

from curator.data import properties
from curator.layer import GlobalRescaleShift, MultiDomainAtomwiseNN, MultiDomainMACEAtomwiseNN
from curator.layer._rescale import MultiDomainRescaleShift

from .base import NeuralNetworkPotential, ParameterGroup, collect_unique_parameters


class MultiDomainPotential(NeuralNetworkPotential):
    """Domain-aware wrapper around a base neural network potential."""

    @staticmethod
    def _domain_readout_modules(representation: nn.Module) -> Optional[nn.ModuleDict]:
        domain_modules = getattr(getattr(representation, "readout", None), "domain_modules", None)
        if isinstance(domain_modules, nn.ModuleDict) and len(domain_modules) > 0:
            return domain_modules
        return None

    def _split_output_modules(self) -> tuple[List[nn.Module], List[nn.ModuleDict]]:
        output_shared: List[nn.Module] = []
        output_domains: List[nn.ModuleDict] = []
        for module in self.output_modules:
            domain_modules = getattr(module, "domain_modules", None)
            if isinstance(domain_modules, nn.ModuleDict) and len(domain_modules) > 0:
                output_shared.extend(
                    child for name, child in module.named_children() if name != "domain_modules"
                )
                output_domains.append(domain_modules)
            else:
                output_shared.append(module)
        return output_shared, output_domains

    def module_groups(self) -> "OrderedDict[str, List[nn.Module]]":
        groups: "OrderedDict[str, List[nn.Module]]" = OrderedDict()

        if len(self.input_modules) > 0:
            groups["input_modules"] = [self.input_modules]

        rep_groups_fn = getattr(self.representation, "module_groups", None)
        rep_groups = rep_groups_fn() if callable(rep_groups_fn) else None
        readout_domains = self._domain_readout_modules(self.representation)
        if rep_groups:
            for name, modules in rep_groups.items():
                if str(name) == "readout" and readout_domains is not None:
                    groups["readout_domains"] = [readout_domains]
                    continue
                groups[str(name)] = list(modules)
        else:
            groups["representation"] = [self.representation]

        output_shared, output_domains = self._split_output_modules()
        if output_domains:
            if output_shared:
                groups["output_shared"] = output_shared
            groups["output_domains"] = output_domains
        elif len(self.output_modules) > 0:
            groups["output_modules"] = [self.output_modules]
        return groups

    def parameter_groups(self) -> List[ParameterGroup]:
        groups: List[ParameterGroup] = []
        seen: set[int] = set()

        def append_group(name: str, items: Iterable[object], defaults: Optional[Dict[str, object]] = None) -> None:
            params = collect_unique_parameters(items, seen=seen)
            if params:
                group_defaults = dict(defaults) if defaults is not None else None
                groups.append(ParameterGroup(name=str(name), params=params, defaults=group_defaults))

        if len(self.input_modules) > 0:
            append_group("input_modules", [self.input_modules])

        rep_groups_fn = getattr(self.representation, "parameter_groups", None)
        rep_groups = rep_groups_fn() if callable(rep_groups_fn) else None
        readout_domains = self._domain_readout_modules(self.representation)
        if rep_groups:
            for group in rep_groups:
                if str(group.name) == "readout" and readout_domains is not None:
                    append_group("readout_domains", [readout_domains], group.defaults)
                    continue
                append_group(group.name, group.params, group.defaults)
        else:
            rep_module_groups_fn = getattr(self.representation, "module_groups", None)
            rep_module_groups = rep_module_groups_fn() if callable(rep_module_groups_fn) else None
            if rep_module_groups:
                for name, modules in rep_module_groups.items():
                    if str(name) == "readout" and readout_domains is not None:
                        append_group("readout_domains", [readout_domains])
                        continue
                    append_group(name, modules)
            else:
                append_group("representation", [self.representation])

        output_shared, output_domains = self._split_output_modules()
        if output_domains:
            if output_shared:
                append_group("output_shared", output_shared)
            append_group("output_domains", output_domains)
        elif len(self.output_modules) > 0:
            append_group("output_modules", [self.output_modules])

        append_group("misc", [self])
        return groups

    def forward(
        self,
        data: properties.Type,
        force_domain: Optional[Union[str, int]] = None,
    ) -> properties.Type:
        if force_domain is None:
            return super().forward(data)
        data = data.copy()
        data[properties.domain] = torch.tensor(
            [int(force_domain)],
            dtype=torch.long,
            device=data[properties.n_atoms].device,
        )
        return super().forward(data)


def apply_domain_set(
    model: torch.nn.Module,
    domains,
    mode: Literal["extend", "replace"] = "extend",
    template_domain: str = "0",
    init_strategy: Literal["random", "copy"] = "random",
    logger=None,
) -> int:
    domains = [str(domain) for domain in list(domains or [])]
    if not domains:
        return 0
    if mode not in ("extend", "replace"):
        if logger:
            logger.warning("Unknown mode=%s; expected 'extend' or 'replace'.", mode)
        return 0
    if init_strategy not in ("random", "copy"):
        if logger:
            logger.warning("Unknown init_strategy=%s; expected 'random' or 'copy'.", init_strategy)
        init_strategy = "random"

    def reset_params(module: torch.nn.Module) -> None:
        for submodule in module.modules():
            reset = getattr(submodule, "reset_parameters", None)
            if callable(reset):
                reset()

    updated = 0
    for module in model.modules():
        domain_modules = getattr(module, "domain_modules", None)
        if domain_modules is None or not hasattr(domain_modules, "items"):
            continue

        template_key = str(template_domain)
        template_module = None
        if template_key in domain_modules:
            template_module = domain_modules[template_key]
        elif len(domain_modules) > 0:
            template_key, template_module = next(iter(domain_modules.items()))

        if mode == "replace":
            for key in list(domain_modules.keys()):
                if key not in domains:
                    del domain_modules[key]

        for domain in domains:
            if domain in domain_modules:
                continue
            if template_module is None:
                if logger:
                    logger.warning(
                        "No template domain found for module %s; skipping %s.",
                        module.__class__.__name__,
                        domain,
                    )
                continue
            new_module = copy.deepcopy(template_module)
            if init_strategy == "random":
                reset_params(new_module)
            domain_modules[domain] = new_module
            updated += 1

        if hasattr(module, "domains"):
            if mode == "replace":
                module.domains = domains[:]
            else:
                existing = [str(domain) for domain in (getattr(module, "domains") or [])]
                for domain in domains:
                    if domain not in existing:
                        existing.append(domain)
                module.domains = existing
    return updated


def _available_model_domains(model: torch.nn.Module) -> List[str]:
    readout = getattr(getattr(model, "representation", None), "readout", None)
    domain_modules = getattr(readout, "domain_modules", None)
    if isinstance(domain_modules, torch.nn.ModuleDict) and len(domain_modules) > 0:
        return [str(domain) for domain in domain_modules.keys()]

    for module in getattr(model, "output_modules", []):
        domain_modules = getattr(module, "domain_modules", None)
        if isinstance(domain_modules, torch.nn.ModuleDict) and len(domain_modules) > 0:
            return [str(domain) for domain in domain_modules.keys()]
    return []


def _resolve_domain_selector(
    available: List[str],
    selector: Optional[Union[str, int]],
) -> str:
    if not available:
        raise ValueError("At least one domain must be available.")

    if selector is None:
        return available[-1]
    if isinstance(selector, int):
        if selector < 0 or selector >= len(available):
            raise ValueError(
                f"Domain index {selector} out of range for available domains {available}."
            )
        return available[selector]

    token = str(selector).strip()
    if token == "" or token == "last":
        return available[-1]
    if token in available:
        return token

    try:
        index = int(token)
    except ValueError as exc:
        raise ValueError(
            f"Domain selector {token!r} not found in available domains {available}."
        ) from exc

    if 0 <= index < len(available):
        return available[index]
    raise ValueError(
        f"Domain selector {token!r} not found in available domains {available}."
    )


def _resolve_model_domains(
    model: torch.nn.Module,
    domains: Optional[Union[str, int, List[Union[str, int]]]] = None,
) -> List[str]:
    available = _available_model_domains(model)
    if not available:
        raise TypeError(f"Expected a multi-domain model, got {type(model)}.")
    if domains is None:
        return [available[-1]]

    raw_domains: List[Union[str, int]]
    if isinstance(domains, (str, int)):
        raw_domains = [domains]
    else:
        raw_domains = list(domains)

    selected: List[str] = []
    for raw in raw_domains:
        if isinstance(raw, str) and raw.strip() == "":
            continue
        resolved = _resolve_domain_selector(available, raw)
        if resolved not in selected:
            selected.append(resolved)

    if not selected:
        raise ValueError("At least one domain must be selected.")
    return selected


def convert_single_to_multi_domain(
    model: torch.nn.Module,
    *,
    template_domain: str = "0",
    domains: Optional[List[Union[str, int]]] = None,
    heads_by_domain: Optional[Dict[str, List[Any]]] = None,
) -> MultiDomainPotential:
    """Populate domain readouts and calibration from a single model or template domain."""
    raw_domains = domains if domains is not None else [template_domain]
    target_domains = [str(domain).strip() for domain in raw_domains]
    target_domains = [domain for idx, domain in enumerate(target_domains) if domain and domain not in target_domains[:idx]]
    if not target_domains:
        raise ValueError("At least one target domain must be provided.")

    if isinstance(model, MultiDomainPotential):
        if target_domains == _available_model_domains(model):
            return model
        converted = copy.deepcopy(model)
        template = _resolve_domain_selector(_available_model_domains(model), template_domain)
        apply_domain_set(
            converted,
            target_domains,
            mode="replace",
            template_domain=template,
            init_strategy="copy",
        )
        converted._initialized = getattr(model, "_initialized", False)
        converted.train(model.training)
        return converted

    normalized_heads_by_domain = (
        {str(domain): list(heads) for domain, heads in heads_by_domain.items()}
        if heads_by_domain
        else None
    )
    representation = getattr(model, "representation", None)
    if representation is None:
        raise TypeError("Expected a model with a `representation` attribute.")

    readout = getattr(representation, "readout", None)
    domain_modules = getattr(readout, "domain_modules", None)
    if not isinstance(domain_modules, torch.nn.ModuleDict) or len(domain_modules) == 0:
        export_fn = getattr(representation, "export_init_kwargs", None)
        if not callable(export_fn):
            raise TypeError(
                f"{representation.__class__.__name__} does not implement export_init_kwargs()."
            )

        readout_cls = (
            MultiDomainMACEAtomwiseNN
            if representation.__class__.__name__ == "MACE"
            else MultiDomainAtomwiseNN
        )
        rep_kwargs = dict(export_fn())
        rep_kwargs.setdefault("heads", list(getattr(representation, "heads", None) or []))
        template_heads = list(getattr(readout, "heads", None) or [])
        domain_heads = {
            domain: list((normalized_heads_by_domain or {}).get(domain, template_heads))
            for domain in target_domains
        }
        readout_kwargs: Dict[str, Any] = {"domains": target_domains}
        if any(domain_heads.values()):
            readout_kwargs["heads_by_domain"] = domain_heads
        rep_kwargs["readout"] = partial(readout_cls, **readout_kwargs)

        new_representation = representation.__class__(**rep_kwargs)
        rep_state_dict = {}
        for key, value in representation.state_dict().items():
            if key.startswith("readout.domain_modules."):
                rep_state_dict[key] = value
            elif key.startswith("readout."):
                suffix = key[len("readout.") :]
                for domain in target_domains:
                    rep_state_dict[f"readout.domain_modules.{domain}.{suffix}"] = value
        for name, child in representation.named_children():
            if not name.startswith("readout"):
                setattr(new_representation, name, child)
        new_representation.train(representation.training)
        new_representation.load_state_dict(rep_state_dict, strict=False)
        base_model = model.clone_with_representation(new_representation)
        base_model._initialized = getattr(model, "_initialized", False)
        base_model.train(model.training)
    else:
        base_model = model

    output_modules = []
    for module in getattr(base_model, "output_modules", []):
        if isinstance(module, GlobalRescaleShift):
            multi_domain_module = MultiDomainRescaleShift(heads=list(module.heads))
            for domain in target_domains:
                multi_domain_module.domain_modules[domain] = copy.deepcopy(module)
            multi_domain_module.train(module.training)
            output_modules.append(multi_domain_module)
        else:
            output_modules.append(module)

    converted = MultiDomainPotential(
        representation=base_model.representation,
        input_modules=list(base_model.input_modules),
        output_modules=output_modules,
        model_outputs=list(base_model.model_outputs),
        heads=getattr(base_model, "heads", None),
    )
    current_domains = _available_model_domains(converted)
    if current_domains != target_domains:
        apply_domain_set(
            converted,
            target_domains,
            mode="replace",
            template_domain=current_domains[0] if current_domains else target_domains[0],
            init_strategy="copy",
        )
    converted._initialized = getattr(model, "_initialized", False)
    converted.train(model.training)
    if not isinstance(converted, MultiDomainPotential):
        raise TypeError(f"Expected MultiDomainPotential after promotion, got {type(converted)}")
    return converted


def convert_multi_to_single_domain(
    model: torch.nn.Module,
    *,
    domain: Optional[Union[str, int]] = "last",
) -> NeuralNetworkPotential:
    """Copy one domain into an independent single-domain potential."""
    selected_domain = _resolve_model_domains(model, domains=domain)[0]

    representation = copy.deepcopy(model.representation)
    readout_domains = getattr(getattr(representation, "readout", None), "domain_modules", None)
    if not isinstance(readout_domains, torch.nn.ModuleDict) or len(readout_domains) == 0 or selected_domain not in readout_domains:
        raise TypeError("Expected multi-domain representation readout for single-domain conversion.")
    representation.readout = copy.deepcopy(readout_domains[selected_domain])

    output_modules: List[torch.nn.Module] = []
    for module in getattr(model, "output_modules", []):
        domain_modules = getattr(module, "domain_modules", None)
        if not isinstance(domain_modules, torch.nn.ModuleDict) or len(domain_modules) == 0:
            output_modules.append(copy.deepcopy(module))
            continue
        if selected_domain not in domain_modules:
            raise ValueError(
                f"Domain {selected_domain!r} not found in output module {module.__class__.__name__}."
            )
        output_modules.append(copy.deepcopy(domain_modules[selected_domain]))

    single_model = NeuralNetworkPotential(
        representation=representation,
        input_modules=[copy.deepcopy(module) for module in getattr(model, "input_modules", [])],
        output_modules=output_modules,
        model_outputs=list(getattr(model, "model_outputs", [])),
        heads=getattr(model, "heads", None),
    )
    single_model._initialized = getattr(model, "_initialized", False)
    single_model.train(model.training)
    return single_model


def convert_multi_to_selected_domains(
    model: torch.nn.Module,
    *,
    domains: Optional[Union[str, int, List[Union[str, int]]]] = None,
) -> Union[NeuralNetworkPotential, MultiDomainPotential]:
    """Keep the selected domains, collapsing a single selection to a regular potential."""
    selected_domains = _resolve_model_domains(model, domains=domains)
    if len(selected_domains) == 1:
        return convert_multi_to_single_domain(model, domain=selected_domains[0])

    if not isinstance(model, MultiDomainPotential):
        raise TypeError(f"Expected MultiDomainPotential, got {type(model)}")

    converted = copy.deepcopy(model)

    apply_domain_set(
        converted,
        selected_domains,
        mode="replace",
        template_domain=selected_domains[0],
        init_strategy="copy",
    )
    converted._initialized = getattr(model, "_initialized", False)
    converted.train(model.training)
    return converted


def align_model_domains(
    model: torch.nn.Module,
    domains,
    heads_by_domain: Optional[Dict[str, List[object]]] = None,
    logger=None,
):
    target_domains = [str(domain) for domain in list(domains or [])]
    if not target_domains:
        return model

    if not isinstance(model, MultiDomainPotential):
        template_domain = "0" if "0" in target_domains else target_domains[0]
        model = convert_single_to_multi_domain(
            model,
            template_domain=template_domain,
            domains=target_domains,
            heads_by_domain=heads_by_domain,
        )
        if logger:
            logger.debug("Converted single-domain model to MultiDomainPotential for domain-aware training.")
        return model

    readout = getattr(getattr(model, "representation", None), "readout", None)
    current_domain_modules = getattr(readout, "domain_modules", None)
    current_domains = [str(domain) for domain in current_domain_modules.keys()] if current_domain_modules else []
    if not current_domains:
        raise TypeError("Expected MultiDomainPotential to expose readout.domain_modules.")

    if len(current_domains) > len(target_domains):
        raise ValueError(
            f"Loaded model domains {current_domains} exceed data domains {target_domains}. "
            "Reduce model domains before training."
        )

    if len(current_domains) == len(target_domains):
        if current_domains != target_domains:
            raise ValueError(
                f"Loaded model domains {current_domains} do not match data domains {target_domains}."
            )
        if logger:
            logger.debug("Model domains already match data domains=%s.", target_domains)
        return model

    if not set(current_domains).issubset(set(target_domains)):
        raise ValueError(
            f"Loaded model domains {current_domains} are not a subset of data domains {target_domains}."
        )

    template_domain = "0" if "0" in current_domains else current_domains[-1]
    updated = apply_domain_set(
        model,
        target_domains,
        mode="extend",
        template_domain=template_domain,
        init_strategy="copy",
        logger=logger,
    )
    if logger:
        logger.debug(
            "Extended model domains from %s to %s (updated_modules=%s).",
            current_domains,
            target_domains,
            updated,
        )
    return model


def align_model_domains_from_datamodule(
    model: torch.nn.Module,
    datamodule: Any,
    logger=None,
):
    domain_modules = getattr(datamodule, "domain_modules", None)
    if not domain_modules:
        return model

    domain_to_id = getattr(datamodule, "domain_to_id", {}) or {}
    target_domains = list(
        dict.fromkeys(str(domain_to_id.get(name, name)) for name in domain_modules.keys())
    )
    heads_by_domain = {
        str(domain_to_id.get(name, name)): list(getattr(domain_dm, "heads", None) or [])
        for name, domain_dm in domain_modules.items()
    }
    if not target_domains:
        raise ValueError("Multi-domain datamodule must expose at least one target domain.")
    return align_model_domains(model, target_domains, heads_by_domain=heads_by_domain, logger=logger)


__all__ = [
    "MultiDomainPotential",
    "align_model_domains",
    "align_model_domains_from_datamodule",
    "apply_domain_set",
    "convert_multi_to_selected_domains",
    "convert_multi_to_single_domain",
    "convert_single_to_multi_domain",
]
