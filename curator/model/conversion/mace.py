"""Translate MACE interactions, energy heads, and calibration in both directions."""

from __future__ import annotations

import copy
import io
from functools import partial
from pathlib import Path
from typing import Dict, List, Literal, Optional, Union

import torch
import torch.serialization as torch_serialization
from ase.data import chemical_symbols

from curator.data import properties
from curator.data.properties import HeadConfig
from curator.layer import (
    AgnesiTransform,
    GlobalRescaleShift,
    GradientOutput,
    MACEAtomwiseNN,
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
from ..multi_domain import MultiDomainPotential, apply_domain_set, convert_single_to_multi_domain
from .weights import _coerce_state_tensor_shape, _load_external_mapping, _load_state_dict_by_shape


def _load_official_mace_model(
    model_ref: Union[str, Path],
    *,
    device: Optional[torch.device] = None,
):
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch_serialization.add_safe_globals([slice])
    try:
        from mace.modules.models import ScaleShiftMACE

        torch_serialization.add_safe_globals([ScaleShiftMACE])
    except Exception:
        pass

    obj = torch.load(Path(model_ref), map_location=device, weights_only=False)
    if isinstance(obj, torch.nn.Module):
        mace_model = obj
    elif isinstance(obj, dict) and obj.get("model") is not None:
        mace_model = obj["model"]
    elif isinstance(obj, dict) and "state_dict" in obj:
        raise TypeError(
            "MACE checkpoint does not include an instantiated model; please provide a TorchScript or full model checkpoint."
        )
    else:
        raise TypeError(f"Unsupported MACE checkpoint format at {model_ref}")
    return mace_model


def _load_official_mace_energy_head(
    target_readout,
    mace_model,
    *,
    head_idx: int,
    num_mace_heads: int,
    mlp_count_irreps: int,
) -> None:
    if getattr(target_readout, "separate_heads", False):
        target_hidden_readouts = list(target_readout.readouts_by_head[properties.energy])
        target_final_readout = target_readout.final_readouts.get(properties.energy)
    else:
        target_hidden_readouts = list(target_readout.readouts[:-1])
        target_final_readout = target_readout.readouts[-1]
    if len(target_hidden_readouts) != len(mace_model.readouts) - 1:
        raise ValueError(
            "Curator MACE readout depth does not match official MACE readout depth."
        )
    for idx, src_readout in enumerate(mace_model.readouts):
        state_dict = {key: value.detach().cpu() for key, value in src_readout.state_dict().items()}
        if num_mace_heads > 1:
            sliced: Dict[str, torch.Tensor] = {}
            for name, param in state_dict.items():
                if "linear_1.weight" in name and mlp_count_irreps:
                    sliced[name] = param.reshape(-1, num_mace_heads, mlp_count_irreps)[:, head_idx, :].flatten()
                elif "linear_2.weight" in name:
                    sliced[name] = (
                        param.reshape(num_mace_heads, -1, num_mace_heads)[head_idx, :, head_idx].flatten()
                        / (num_mace_heads**0.5)
                    )
                elif "linear.weight" in name:
                    sliced[name] = param.reshape(-1, num_mace_heads)[:, head_idx].flatten()
                elif "output_mask" in name and param.numel() == num_mace_heads:
                    sliced[name] = param[head_idx : head_idx + 1]
                elif "bias" in name and param.numel() > 0 and param.numel() % num_mace_heads == 0:
                    sliced[name] = param.reshape(-1, num_mace_heads)[:, head_idx].flatten()
                else:
                    sliced[name] = param
            state_dict = sliced
        if idx == len(mace_model.readouts) - 1:
            if target_final_readout is None:
                raise ValueError("Target Curator MACE readout does not expose an energy final branch.")
            dst_readout = target_final_readout
            state_dict = {
                key.replace("linear_1.", "0.linear.").replace("linear_2.", "1.linear."): value
                for key, value in state_dict.items()
            }
        else:
            dst_readout = target_hidden_readouts[idx]
        module_state = dst_readout.state_dict()
        adapted_state: Dict[str, torch.Tensor] = {}
        for key, value in state_dict.items():
            if key not in module_state:
                adapted_state[key] = value
                continue
            coerced = _coerce_state_tensor_shape(value, module_state[key].shape)
            adapted_state[key] = value if coerced is None else coerced
        _load_external_mapping(
            dst_readout,
            adapted_state,
            label=f"official MACE readout {idx}",
        )


def _create_curator_mace_representation(
    mace_model,
) -> MACE:
    interaction_map = {
        "RealAgnosticDensityInteractionBlock": RealAgnosticDensityInteractionBlock,
        "RealAgnosticDensityResidualInteractionBlock": RealAgnosticDensityResidualInteractionBlock,
        "RealAgnosticInteractionBlock": RealAgnosticInteractionBlock,
        "RealAgnosticResidualInteractionBlock": RealAgnosticResidualInteractionBlock,
    }
    num_mace_heads = max(len(list(getattr(mace_model, "heads", []) or [])), 1)
    first_interaction_name = mace_model.interactions[0].__class__.__name__
    if first_interaction_name not in interaction_map:
        raise NotImplementedError(
            f"Unsupported MACE interaction block '{first_interaction_name}' in first interaction."
        )
    interaction_cls_first = interaction_map[first_interaction_name]
    if len(mace_model.interactions) > 1:
        interaction_name = mace_model.interactions[1].__class__.__name__
        if interaction_name not in interaction_map:
            raise NotImplementedError(
                f"Unsupported MACE interaction block '{interaction_name}' in interaction 1."
            )
        interaction_cls = interaction_map[interaction_name]
    else:
        interaction_cls = interaction_cls_first
    for idx, interaction in enumerate(mace_model.interactions[2:], start=2):
        interaction_name = interaction.__class__.__name__
        if interaction_name not in interaction_map:
            raise NotImplementedError(
                f"Unsupported MACE interaction block '{interaction_name}' in interaction {idx}."
            )
        if interaction_map[interaction_name] is not interaction_cls:
            raise NotImplementedError(
                "Curator MACE conversion expects all non-first interaction blocks to share "
                f"one class, but interaction 1 is '{mace_model.interactions[1].__class__.__name__}' "
                f"and interaction {idx} is '{interaction_name}'."
            )

    distance_transform = None
    transform = getattr(getattr(mace_model, "radial_embedding", None), "distance_transform", None)
    if transform is not None:
        transform_cls = {
            "AgnesiTransform": AgnesiTransform,
            "SoftTransform": SoftTransform,
        }.get(transform.__class__.__name__)
        if transform_cls is None:
            raise ValueError(
                f"Unsupported distance_transform '{transform.__class__.__name__}' in MACE model"
            )
        distance_transform = transform_cls()
        distance_transform.load_state_dict(
            {key: value.detach().cpu() for key, value in transform.state_dict().items()},
            strict=False,
        )

    readout_head = HeadConfig(
        key=properties.energy,
        is_atomwise=True,
        reduction="sum",
        atomwise_key=properties.atomic_energy,
        write_atomwise=False,
        dim=1,
    )
    correlation_list = [
        product.symmetric_contractions.contractions[0].correlation
        for product in mace_model.products
    ]
    try:
        from e3nn import o3

        total_mlp_irreps = o3.Irreps(getattr(mace_model.readouts[-1], "hidden_irreps", "16x0e"))
        total_mul = int(total_mlp_irreps.count(o3.Irrep(0, 1)))
        mlp_irreps = o3.Irreps(
            f"{total_mul // num_mace_heads if num_mace_heads > 0 and total_mul % num_mace_heads == 0 else total_mul}x0e"
        )
    except Exception:
        mlp_irreps = getattr(mace_model.readouts[-1], "hidden_irreps", None)

    curator_mace = MACE(
        cutoff=float(mace_model.r_max),
        num_interactions=len(mace_model.interactions),
        correlation=correlation_list,
        species=[chemical_symbols[i] for i in mace_model.atomic_numbers],
        hidden_irreps=mace_model.interactions[0].hidden_irreps,
        edge_sh_irreps=mace_model.spherical_harmonics.irreps_out,
        avg_num_neighbors=mace_model.interactions[0].avg_num_neighbors,
        MLP_irreps=mlp_irreps,
        num_basis=len(mace_model.radial_embedding.bessel_fn.bessel_weights),
        power=float(mace_model.radial_embedding.cutoff_fn.p),
        interaction_cls=interaction_cls,
        interaction_cls_first=interaction_cls_first,
        distance_transform=distance_transform,
        filter_forbidden_irreps=False,
        readout=partial(
            MACEAtomwiseNN,
            heads=[readout_head],
            activation=torch.nn.functional.silu,
        ),
        heads=[readout_head],
    )
    curator_mace.embeddings.radial_basis.basis.load_state_dict(
        {
            key: value.detach().cpu()
            for key, value in mace_model.radial_embedding.bessel_fn.state_dict().items()
        },
        strict=False,
    )
    curator_mace.embeddings.chemical_embedding.linear.load_state_dict(
        {
            key: value.detach().cpu()
            for key, value in mace_model.node_embedding.linear.state_dict().items()
        },
        strict=False,
    )
    for idx in range(len(mace_model.interactions)):
        curator_mace.interactions[idx].avg_num_neighbors = torch.tensor(
            mace_model.interactions[idx].avg_num_neighbors
        )
        _load_state_dict_by_shape(
            curator_mace.interactions[idx],
            {
                key: value.detach().cpu()
                for key, value in mace_model.interactions[idx].state_dict().items()
            },
            strict_shapes=True,
            label=f"official MACE interaction {idx}",
        )
        _load_state_dict_by_shape(
            curator_mace.products[idx],
            {key: value.detach().cpu() for key, value in mace_model.products[idx].state_dict().items()},
        )
    return curator_mace


def _build_curator_mace_model(
    mace_model,
    domain_to_head_idx: Dict[str, int],
    *,
    mode: Literal["single", "multi"],
) -> torch.nn.Module:
    heads = list(getattr(mace_model, "heads", []) or [])
    num_mace_heads = len(heads) if heads else 1
    curator_mace = _create_curator_mace_representation(mace_model)
    try:
        from e3nn import o3

        mlp_count_irreps = int(o3.Irreps(curator_mace.MLP_irreps).count(o3.Irrep(0, 1)))
    except Exception:
        mlp_count_irreps = 0

    def build_energy_head(head_idx: int) -> HeadConfig:
        scale_all = torch.atleast_1d(
            getattr(mace_model.scale_shift, "scale", torch.tensor([1.0]))
        ).detach().cpu()
        shift_all = torch.atleast_1d(
            getattr(mace_model.scale_shift, "shift", torch.tensor([0.0]))
        ).detach().cpu()
        atomic_energies = getattr(mace_model.atomic_energies_fn, "atomic_energies", None)
        if atomic_energies is None:
            atomic_energies = torch.zeros((len(mace_model.atomic_numbers),), dtype=torch.get_default_dtype())
        elif torch.is_tensor(atomic_energies) and atomic_energies.ndim > 1 and heads:
            if atomic_energies.shape[0] == len(heads):
                atomic_energies = atomic_energies[head_idx]
            elif atomic_energies.shape[1] == len(heads):
                atomic_energies = atomic_energies[:, head_idx]
            else:
                atomic_energies = atomic_energies[0]
        atomic_energies = (
            atomic_energies if torch.is_tensor(atomic_energies) else torch.as_tensor(atomic_energies)
        ).detach().cpu().squeeze()

        def pick(values: torch.Tensor) -> float:
            flat = values.reshape(-1)
            if heads and flat.numel() == len(heads):
                return float(flat[head_idx].item())
            return float(flat[0].item())

        return HeadConfig(
            key=properties.energy,
            is_atomwise=True,
            reduction="sum",
            atomwise_key=properties.atomic_energy,
            write_atomwise=False,
            dim=1,
            scale_by=pick(scale_all),
            shift_by=pick(shift_all),
            atomwise_shift=False,
            atomwise_normalization=True,
            per_species_shift={
                int(z): float(e)
                for z, e in zip(mace_model.atomic_numbers, atomic_energies.reshape(-1).tolist())
            },
        )

    template_head_idx = next(iter(domain_to_head_idx.values()))
    _load_official_mace_energy_head(
        curator_mace.readout,
        mace_model,
        head_idx=template_head_idx,
        num_mace_heads=num_mace_heads,
        mlp_count_irreps=mlp_count_irreps,
    )

    output_modules: List[torch.nn.Module] = []
    pair_fn = getattr(mace_model, "pair_repulsion_fn", None)
    if pair_fn is not None:
        basis = ZBLBasis()
        basis.load_state_dict(
            {key: value.detach().cpu() for key, value in pair_fn.state_dict().items()},
            strict=False,
        )
        output_modules.append(PairRepulsionEnergy(basis, atomic_numbers=curator_mace.atomic_numbers))
    output_modules.append(GlobalRescaleShift(heads=[build_energy_head(template_head_idx)]))
    output_modules.append(
        GradientOutput(
            model_outputs=[properties.energy, properties.forces],
            grad_on_edge_diff=True,
            grad_on_positions=False,
        )
    )

    model = NeuralNetworkPotential(
        input_modules=[PairwiseDistance()],
        representation=curator_mace,
        output_modules=output_modules,
    )
    try:
        model = model.to(dtype=next(mace_model.parameters()).dtype)
    except StopIteration:
        pass
    template_buffer = io.BytesIO()
    torch.save(copy.deepcopy(mace_model).cpu(), template_buffer)
    model.representation._official_mace_template_bytes = template_buffer.getvalue()

    if mode == "single":
        return model

    model = convert_single_to_multi_domain(model)
    apply_domain_set(
        model,
        domain_to_head_idx.keys(),
        mode="replace",
        template_domain="0",
        init_strategy="copy",
    )
    if not isinstance(model, MultiDomainPotential):
        raise TypeError(f"Expected MultiDomainPotential after promotion, got {type(model)}")
    readout_domains = getattr(getattr(model.representation, "readout", None), "domain_modules", None)
    if not isinstance(readout_domains, torch.nn.ModuleDict) or len(readout_domains) == 0:
        raise TypeError("Expected promoted MACE readout to expose domain_modules.")

    for domain, head_idx in domain_to_head_idx.items():
        if str(domain) not in readout_domains:
            raise ValueError(
                f"Converted MACE model is missing promoted domain {domain!r}; available={list(readout_domains.keys())}"
            )
        _load_official_mace_energy_head(
            readout_domains[str(domain)],
            mace_model,
            head_idx=head_idx,
            num_mace_heads=num_mace_heads,
            mlp_count_irreps=mlp_count_irreps,
        )

    for module in model.output_modules:
        if isinstance(module, MultiDomainRescaleShift):
            for domain, head_idx in domain_to_head_idx.items():
                module.domain_modules[str(domain)] = GlobalRescaleShift(
                    heads=[build_energy_head(head_idx)]
                )
    model.bind_energy_derivatives()
    model.representation._official_mace_template_bytes = template_buffer.getvalue()
    return model


def _build_mace_from_curator_impl(curator_model):
    try:
        from mace.modules import blocks as mace_blocks
        from mace.modules import models as mace_models
    except Exception as exc:
        raise RuntimeError(
            "Failed to import mace modules; converting to original MACE requires mace "
            "and its cuequivariance dependencies."
        ) from exc

    if isinstance(curator_model, NeuralNetworkPotential):
        repr_model = curator_model.representation
        output_modules = list(curator_model.output_modules)
    else:
        repr_model = curator_model
        output_modules = []

    if not isinstance(repr_model, MACE):
        raise TypeError("Provided model is not a Curator MACE representation.")

    multi_domain_error = "curator_to_mace only supports single-domain Curator MACE models. Multi-domain export is not supported."

    def unwrap_single_domain(module, *, label: str):
        domain_modules = getattr(module, "domain_modules", None)
        if not isinstance(domain_modules, torch.nn.ModuleDict):
            return module
        if len(domain_modules) == 1:
            return next(iter(domain_modules.values()))
        raise NotImplementedError(f"{multi_domain_error} Offending {label}: {type(module).__name__}.")

    def pick_scalar(value):
        if isinstance(value, list):
            return value[0] if value else 0.0
        if torch.is_tensor(value):
            flat = value.detach().cpu().reshape(-1)
            return flat[0].item() if flat.numel() > 0 else 0.0
        return value

    def resolve_atomic_numbers() -> List[int]:
        atomic_numbers = list(range(repr_model.embeddings.onehot_embedding.num_elements))
        mapper = getattr(repr_model.embeddings.onehot_embedding, "type_mapper", None)
        if mapper is not None:
            atomic_numbers = [int(z) for z in mapper.index_to_Z.cpu().tolist()]
        return atomic_numbers

    def resolve_rescale_context(atomic_numbers: List[int]) -> tuple[float, float, torch.Tensor]:
        scale, shift = 1.0, 0.0
        atomic_energies = torch.zeros(len(atomic_numbers))
        for module in output_modules:
            if not isinstance(module, GlobalRescaleShift):
                continue
            scale = pick_scalar(module.scale_by)
            shift = pick_scalar(module.shift_by)
            atomic_energies = module.atomic_energies
            if atomic_energies is None:
                break
            if not torch.is_tensor(atomic_energies):
                atomic_energies = torch.as_tensor(atomic_energies)
            z_idx = torch.as_tensor(atomic_numbers, dtype=torch.long)
            atomic_energies = torch.index_select(atomic_energies, -1, z_idx)
            break
        return scale, shift, atomic_energies

    def resolve_source_energy_readout(readout_model):
        if readout_model is None or not hasattr(readout_model, "readouts"):
            raise TypeError("Curator MACE readout is not exportable to official MACE.")
        if getattr(readout_model, "separate_heads", False):
            hidden_readouts = list(readout_model.readouts_by_head[properties.energy])
            final_readout = readout_model.final_readouts.get(properties.energy)
            head_key = properties.energy
        else:
            hidden_readouts = list(readout_model.readouts[:-1])
            final_readout = readout_model.readouts[-1]
            head_key = properties.energy
        if len(hidden_readouts) != len(repr_model.interactions) - 1:
            raise ValueError("Curator MACE energy readout depth does not match the interaction stack.")
        if final_readout is None:
            raise ValueError(
                f"Curator MACE readout head '{head_key}' does not expose a final scalar branch for export."
            )
        return hidden_readouts, final_readout

    def build_fresh_official_model():
        atomic_numbers = resolve_atomic_numbers()
        rep_kwargs = {
            "r_max": float(rep_config["cutoff"]),
            "num_bessel": int(rep_config["num_basis"]),
            "num_polynomial_cutoff": int(rep_config["power"]),
            "max_ell": repr_model.lmax,
            "num_interactions": len(repr_model.interactions),
            "num_elements": repr_model.embeddings.onehot_embedding.num_elements,
            "hidden_irreps": rep_config["hidden_irreps"],
            "MLP_irreps": rep_config["MLP_irreps"],
            "avg_num_neighbors": float(rep_config["avg_num_neighbors"]),
            "atomic_numbers": atomic_numbers,
            "correlation": rep_config["correlation"],
            "gate": torch.nn.functional.silu,
            "heads": ["head_0"],
            "radial_MLP": rep_config.get("radial_MLP"),
        }
        rep_kwargs["distance_transform"] = {
            "none": "None",
            "agnesi": "Agnesi",
            "soft": "Soft",
        }.get(str(rep_config.get("distance_transform", "none")).lower(), "None")
        rep_kwargs["atomic_inter_scale"], rep_kwargs["atomic_inter_shift"], rep_kwargs["atomic_energies"] = (
            resolve_rescale_context(atomic_numbers)
        )
        rep_kwargs["interaction_cls_first"] = getattr(
            mace_blocks,
            rep_config["interaction_cls_first"].__name__,
            mace_blocks.RealAgnosticInteractionBlock,
        )
        rep_kwargs["interaction_cls"] = getattr(
            mace_blocks,
            rep_config["interaction_cls"].__name__,
            rep_kwargs["interaction_cls_first"],
        )
        return mace_models.ScaleShiftMACE(**rep_kwargs)

    def load_core_embeddings(mace_model):
        for target_module, source_state in (
            (mace_model.radial_embedding.bessel_fn, repr_model.embeddings.radial_basis.basis.state_dict()),
            (mace_model.radial_embedding.cutoff_fn, repr_model.embeddings.radial_basis.cutoff_fn.state_dict()),
            (mace_model.node_embedding.linear, repr_model.embeddings.chemical_embedding.linear.state_dict()),
        ):
            target_module.load_state_dict(source_state, strict=False)

    def load_readout(idx: int, mace_model, hidden_readouts, final_readout):
        if idx < len(mace_model.readouts) - 1:
            src_readout = hidden_readouts[idx]
            if hasattr(mace_model.readouts[idx], "linear") and hasattr(src_readout, "linear"):
                target = mace_model.readouts[idx].linear
                state_dict = src_readout.linear.state_dict()
                label = f"official readout {idx}.linear"
            else:
                target = mace_model.readouts[idx]
                state_dict = src_readout.state_dict()
                label = f"official readout {idx}"
        elif idx < len(mace_model.readouts):
            target = mace_model.readouts[idx]
            state_dict = {
                key.replace("0.linear.", "linear_1.").replace("1.linear.", "linear_2."): value
                for key, value in final_readout.state_dict().items()
            }
            label = "official final readout"
        else:
            return
        _load_external_mapping(target, state_dict, label=label)

    readout_model = unwrap_single_domain(getattr(repr_model, "readout", None), label="readout")
    output_modules = [unwrap_single_domain(module, label="output module") for module in output_modules]
    rep_config = repr_model.export_init_kwargs()
    source_hidden_readouts, source_final_readout = resolve_source_energy_readout(readout_model)

    template_bytes = getattr(repr_model, "_official_mace_template_bytes", None)
    if template_bytes is not None:
        mace_model = torch.load(io.BytesIO(template_bytes), map_location="cpu", weights_only=False)
    else:
        mace_model = build_fresh_official_model()

    load_core_embeddings(mace_model)
    for idx in range(len(repr_model.interactions)):
        interaction_state = dict(repr_model.interactions[idx].state_dict())
        interaction_avg_num_neighbors = interaction_state.pop("avg_num_neighbors", None)
        _load_external_mapping(
            mace_model.interactions[idx],
            interaction_state,
            label=f"official interaction {idx}",
        )
        if interaction_avg_num_neighbors is not None and hasattr(mace_model.interactions[idx], "avg_num_neighbors"):
            avg_value = interaction_avg_num_neighbors
            if torch.is_tensor(avg_value):
                avg_value = float(avg_value.detach().cpu().reshape(-1)[0].item())
            mace_model.interactions[idx].avg_num_neighbors = avg_value
        _load_external_mapping(
            mace_model.products[idx],
            repr_model.products[idx].state_dict(),
            label=f"official product {idx}",
        )
        load_readout(idx, mace_model, source_hidden_readouts, source_final_readout)
    return mace_model


def transform_mace_to_qeq(
    model: torch.nn.Module,
    *,
    cutoff: float = 13.2,
    target_dtype: torch.dtype | None = None,
) -> NeuralNetworkPotential:
    """Add a zero-initialized charge head to a single-domain local MACE.

    Keep the fitted trunk, energy readout and actual calibration buffers.
    Supply periodic graphs covering the Ewald cutoff when using this model.
    """
    from curator.data.properties import resolve_heads
    from curator.layer import ChargeEquilibration, Dense
    from curator.layer.wrappers.utils import temporary_default_dtype

    if not isinstance(model, NeuralNetworkPotential) or not isinstance(model.representation, MACE):
        raise TypeError("qeq_task_growth requires a Curator MACE potential")
    source = model.representation.readout
    if not isinstance(source, MACEAtomwiseNN) or [h.key for h in source.heads] != [properties.energy]:
        raise ValueError("qeq_task_growth requires a single energy readout")
    scales = [m for m in model.output_modules if isinstance(m, GlobalRescaleShift)]
    if len(scales) != 1 or not any(h.key == properties.energy for h in scales[0].heads):
        raise ValueError("qeq_task_growth requires one calibrated energy head")
    if (any(not isinstance(m, PairwiseDistance) for m in model.input_modules)
            or any(not isinstance(m, (GradientOutput, GlobalRescaleShift, PairRepulsionEnergy))
                   for m in model.output_modules)
            or set(model.model_outputs) - {properties.energy, properties.atomic_energy, properties.forces}):
        raise ValueError("qeq_task_growth supports local energy and force predictions only")
    if not (float(model.representation.cutoff) <= cutoff < float("inf")):
        raise ValueError("The QEq cutoff must be finite and cover the MACE cutoff")

    parameter = next(model.parameters())
    dtype = target_dtype or parameter.dtype
    representation = copy.deepcopy(model.representation)
    heads = [copy.deepcopy(source.heads[0]), resolve_heads([properties.atomic_charge])[0]]
    representation.heads = heads
    with temporary_default_dtype(dtype):
        readout = MACEAtomwiseNN(
            num_interactions=source.num_interactions, hidden_irreps=source.hidden_irreps,
            MLP_irreps=source.MLP_irreps, heads=heads, separate_heads=True,
        )
        charge = ChargeEquilibration(
            num_features=representation.node_irreps.dim, cutoff=cutoff, stationarity=True,
        )
    # Reuse the copied readout modules, including any fitted activations.
    # MACE's public readouts aliases the primary head's layerwise modules.
    readout.readouts = representation.readout.readouts
    readout.readouts_by_head[properties.energy] = readout.readouts[:-1]
    readout.final_readouts[properties.energy] = readout.readouts[-1]
    with torch.no_grad():
        for tensor in readout.readouts_by_head[properties.atomic_charge].parameters():
            tensor.zero_()
        final = readout.final_readouts[properties.atomic_charge]
        last = [m for m in final.modules() if isinstance(m, Dense)][-1]
        for tensor in last.parameters():
            tensor.zero_()
    representation.readout = readout
    fitted = scales[0]
    calibration = GlobalRescaleShift(
        heads=copy.deepcopy(fitted.heads),
        scale_trainable=any(isinstance(m.scale, torch.nn.Parameter) for m in fitted.scales),
        shift_trainable=any(isinstance(m.shift, torch.nn.Parameter) for m in fitted.shifts),
        physical_contributions=[
            dict(source=properties.qeq_energy, destination=properties.energy, scale_like=properties.energy),
            dict(source=properties.ewald_forces, destination=properties.forces, scale_like=properties.forces),
        ],
        normalized_copies=[dict(source=properties.chemical_potential_residual,
                                destination=properties.chemical_potential_residual_normalized,
                                scale_like=properties.energy)],
    ).to(dtype=dtype)
    calibration.load_state_dict(fitted.state_dict())
    calibration._initialized = fitted._initialized
    repulsion = [copy.deepcopy(m) for m in model.output_modules if isinstance(m, PairRepulsionEnergy)]
    grown = NeuralNetworkPotential(
        representation=representation,
        input_modules=[PairwiseDistance(compute_distance_from_R=True, cutoff=cutoff)],
        output_modules=[
            *repulsion, GradientOutput(grad_on_positions=True, grad_on_edge_diff=False),
            charge, calibration,
        ],
        model_outputs=list(model.model_outputs),
        heads=heads,
    ).to(device=parameter.device, dtype=dtype)
    grown._initialized = model._initialized
    return grown.train(model.training)
