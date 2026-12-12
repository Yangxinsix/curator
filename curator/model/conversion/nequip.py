"""Load an official NequIP graph model and map its layers to Curator."""

from __future__ import annotations

import importlib
import re
import sys
from functools import partial
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import torch
import torch.serialization as torch_serialization

from curator.data import properties
from curator.data.properties import HeadConfig
from curator.layer import (
    AtomwiseNN,
    AtomwiseReduce,
    GlobalRescaleShift,
    GradientOutput,
    PairRepulsionEnergy,
    PairwiseDistance,
    ZBLBasis,
)

from ..base import NeuralNetworkPotential
from ..nequip import Nequip
from .weights import _load_external_mapping


def _load_official_nequip_saved_model(
    model_ref: Union[str, Path],
    *,
    compile_mode: str = "eager",
):
    torch_serialization.add_safe_globals([slice])
    try:
        load_utils = importlib.import_module("nequip.model.saved_models.load_utils")
    except ModuleNotFoundError:
        local_src = Path.home() / "local" / "src" / "nequip"
        if not local_src.exists():
            raise
        sys.path.insert(0, str(local_src))
        load_utils = importlib.import_module("nequip.model.saved_models.load_utils")
    return load_utils.load_saved_model(str(model_ref), compile_mode=compile_mode)


def _unwrap_official_nequip_model(nequip_model):
    graph_model = nequip_model
    func = getattr(getattr(graph_model, "model", None), "func", None) or getattr(graph_model, "func", None)
    if func is None:
        raise TypeError(
            "Unsupported NequIP model object. Expected a GraphModel loaded from a saved model/package."
        )
    return graph_model, func


def _create_model_from_nequip_impl(nequip_model) -> torch.nn.Module:
    from e3nn import o3

    def collect_conv_layers(func) -> List[Any]:
        layers: List[Any] = []
        for name, module in func._modules.items():
            match = re.fullmatch(r"layer(\d+)_convnet", name)
            if match is not None:
                layers.append((int(match.group(1)), module))
        ordered = [module for _, module in sorted(layers, key=lambda item: item[0])]
        if not ordered:
            raise ValueError("Could not find NequIP convnet layers in the official model.")
        return ordered

    def infer_conv_spec(conv_layers):
        lmax = max(conv_layers[0].feature_irreps_hidden.ls)
        hidden_irreps = o3.Irreps(conv_layers[0].feature_irreps_hidden)
        parity = any(
            len({ir.p for _, ir in hidden_irreps if ir.l == l}) > 1
            for l in sorted(set(hidden_irreps.ls))
        )
        num_features = [max(int(mul) for mul, ir in hidden_irreps if ir.l == l) for l in range(lmax + 1)]
        radial_depths = []
        radial_widths = []
        avg_num_neighbors = None
        for layer in conv_layers:
            dims = list(layer.conv.edge_mlp.dims)
            radial_depths.append(max(0, len(dims) - 2))
            radial_widths.append(int(dims[1]) if len(dims) > 2 else 0)
            if avg_num_neighbors is None:
                norm_const = None
                avg_num_neighbors_norm = getattr(layer.conv, "avg_num_neighbors_norm", None)
                if avg_num_neighbors_norm is not None:
                    norm_const = getattr(avg_num_neighbors_norm, "norm_const", None)
                if norm_const is not None and norm_const.numel() == 1:
                    avg_num_neighbors = float(norm_const.reshape(-1)[0].item() ** -2)
                else:
                    scatter_norm_factor = getattr(layer.conv, "scatter_norm_factor", None)
                    if scatter_norm_factor is not None:
                        avg_num_neighbors = float(float(scatter_norm_factor) ** -2)
        if len(set(radial_depths)) != 1 or len(set(radial_widths)) != 1:
            raise ValueError(
                "Curator NequIP converter currently supports official NequIP packages with uniform "
                "radial MLP depth/width across layers."
            )
        return {
            "lmax": lmax,
            "parity": parity,
            "num_features": num_features,
            "radial_depth": radial_depths[0],
            "radial_width": radial_widths[0],
            "avg_num_neighbors": avg_num_neighbors,
        }

    def infer_readout_spec(readout_module):
        dims = list(readout_module.mlp_module.dims)
        nonlinearity_by_class = {
            "SiLU": "silu",
            "Mish": "mish",
            "GELU": "gelu",
            "Tanh": "tanh",
            "ShiftedSoftplus": "ssp",
        }
        mlp = getattr(getattr(readout_module, "mlp_module", None), "mlp", None)
        nonlinearity = None
        if mlp is not None:
            for module in mlp:
                nonlinearity = nonlinearity_by_class.get(module.__class__.__name__)
                if nonlinearity is not None:
                    break
        return {
            "depth": max(0, len(dims) - 2),
            "width": int(dims[1]) if len(dims) > 2 else None,
            "nonlinearity": nonlinearity,
        }

    graph_model, func = _unwrap_official_nequip_model(nequip_model)
    conv_layers = collect_conv_layers(func)
    conv_spec = infer_conv_spec(conv_layers)
    readout_spec = infer_readout_spec(func.per_atom_energy_readout)
    species = list(func.per_type_energy_scale_shift.type_names)

    def build_species_value_dict(values: Optional[torch.Tensor]) -> Optional[Dict[str, float]]:
        if values is None:
            return None
        flat = values.detach().cpu().reshape(-1)
        if flat.numel() != len(species):
            return None
        return {species[i]: float(flat[i].item()) for i in range(len(species))}

    def scalar_to_int(value: Any, default: int) -> int:
        if value is None:
            return int(default)
        if torch.is_tensor(value):
            return int(value.item())
        return int(value)

    readout_head = HeadConfig(
        key=properties.atomic_energy,
        is_atomwise=True,
        reduction="none",
        dim=1,
        atomwise_shift=True,
        per_species_scale=build_species_value_dict(getattr(func.per_type_energy_scale_shift, "scales", None)),
        per_species_shift=build_species_value_dict(getattr(func.per_type_energy_scale_shift, "shifts", None)),
    )
    power = scalar_to_int(getattr(func.bessel_encode.cutoff, "p", None), 6)
    representation = Nequip(
        cutoff=float(func.edge_norm.r_max),
        num_interactions=len(conv_layers),
        species=species,
        lmax=conv_spec["lmax"],
        parity=conv_spec["parity"],
        num_features=conv_spec["num_features"],
        type_embed_num_features=int(func.type_embed.embed_module.embedding_dim),
        num_basis=int(func.bessel_encode.bessel_weights.shape[-1]),
        power=power,
        radial_mlp_depth=conv_spec["radial_depth"],
        radial_mlp_width=conv_spec["radial_width"],
        readout_mlp_hidden_layers_depth=readout_spec["depth"],
        readout_mlp_hidden_layers_width=readout_spec["width"],
        readout_mlp_nonlinearity=readout_spec["nonlinearity"],
        convolution_kwargs={"avg_num_neighbors": conv_spec["avg_num_neighbors"]} if conv_spec["avg_num_neighbors"] is not None else None,
        readout=partial(AtomwiseNN, heads=[readout_head]),
        heads=[readout_head],
    )

    output_modules: List[torch.nn.Module] = [
        GlobalRescaleShift(heads=[readout_head]),
        AtomwiseReduce(output_key=properties.energy, aggregation_mode="sum"),
    ]

    pair_potential = getattr(func, "pair_potential", None)
    if pair_potential is not None:
        output_modules.append(
            PairRepulsionEnergy(
                pair_fn=ZBLBasis(
                    p=scalar_to_int(getattr(getattr(pair_potential, "cutoff", None), "p", None), power),
                    screening_exponent=0.23,
                    screening_length=0.46850,
                    phi_coefficients=(0.18175, 0.50986, 0.28022, 0.02817),
                    phi_exponents=(3.19980, 0.94229, 0.40290, 0.20162),
                    energy_prefactor=float(pair_potential._qqr2exesquare.item()),
                    cutoff=float(func.edge_norm.r_max),
                    cutoff_by_species=False,
                    scatter_to="center",
                ),
                atomic_numbers=pair_potential.atomic_numbers.detach().cpu(),
            )
        )

    output_modules.append(GradientOutput(model_outputs=[properties.forces]))

    curator_model = NeuralNetworkPotential(
        representation=representation,
        input_modules=[PairwiseDistance()],
        output_modules=output_modules,
        model_outputs=[properties.energy, properties.forces],
    )
    readout_model = getattr(getattr(curator_model, "representation", None), "readout", None)
    official_sd = {
        key.replace("model.func.", "", 1).replace("func.", "", 1): value.detach().cpu()
        for key, value in graph_model.state_dict().items()
    }

    def dense_idx_or_none(mlp_idx: int) -> Optional[int]:
        return None if mlp_idx % 2 == 1 else mlp_idx // 2

    def readout_key_for_dense(dense_idx: int, attr: str) -> str:
        if readout_model is None:
            raise TypeError("Curator NequIP model does not expose a readout module.")
        if getattr(readout_model, "separate_heads", False):
            shared_mlp = getattr(readout_model, "shared_mlp", None)
            shared_depth = len(shared_mlp) if isinstance(shared_mlp, torch.nn.Sequential) else 0
            if dense_idx < shared_depth:
                return f"representation.readout.shared_mlp.{dense_idx}.linear.{attr}"
            return f"representation.readout.head_modules.{properties.energy}.linear.{attr}"
        return f"representation.readout.readout_mlp.{dense_idx}.linear.{attr}"

    pair_module_index = next(
        (
            idx
            for idx, module in enumerate(getattr(curator_model, "output_modules", []))
            if isinstance(module, PairRepulsionEnergy)
            and isinstance(getattr(module, "pair_fn", None), ZBLBasis)
            and not bool(getattr(module.pair_fn, "cutoff_by_species", True))
            and getattr(module.pair_fn, "scatter_to", "receiver") == "center"
        ),
        None,
    )
    mapped_state: Dict[str, torch.Tensor] = {}
    for key, value in official_sd.items():
        if key == "_empty":
            continue
        if key == "bessel_encode.bessel_weights":
            mapped_state["representation.embeddings.radial_basis.basis.bessel_weights"] = (
                value.reshape(-1) * (torch.pi / float(func.edge_norm.r_max))
            )
            continue
        if key == "type_embed.embed_module.weight":
            mapped_state["representation.embeddings.chemical_embedding.linear.weight"] = (
                value.reshape(-1) * (float(value.shape[0]) ** 0.5)
            )
            continue
        if key.startswith("layer") and "_convnet." in key:
            match = re.match(r"layer(\d+)_convnet\.(.+)", key)
            if match is None:
                continue
            layer_idx = int(match.group(1))
            rest = match.group(2)
            if rest.startswith("conv.edge_mlp.mlp."):
                parts = rest.split(".")
                dense_idx = dense_idx_or_none(int(parts[3]))
                if dense_idx is None:
                    continue
                rest = f"conv.fc.layer{dense_idx}.{parts[4]}"
            else:
                rest = rest.replace("conv.tp_scatter.", "conv.")
            mapped_state[f"representation.interactions.{layer_idx}.{rest}"] = value
            continue
        if key.startswith("per_atom_energy_readout.mlp_module.mlp."):
            parts = key.split(".")
            dense_idx = dense_idx_or_none(int(parts[3]))
            if dense_idx is None:
                continue
            attr = parts[4]
            mapped_state[readout_key_for_dense(dense_idx, attr)] = value.reshape(-1) if attr == "weight" else value
            continue
        if pair_module_index is not None and key.startswith("pair_potential."):
            suffix = key.split(".", 1)[1]
            if suffix == "atomic_numbers":
                mapped_state[f"output_modules.{pair_module_index}.atomic_numbers"] = value
            elif suffix == "_qqr2exesquare":
                mapped_state[f"output_modules.{pair_module_index}.pair_fn.energy_prefactor"] = value
    required_prefixes = [
        "representation.embeddings.radial_basis.basis.bessel_weights",
        "representation.embeddings.chemical_embedding.linear.weight",
        "representation.readout.",
    ]
    required_prefixes.extend(
        f"representation.interactions.{idx}."
        for idx in range(len(conv_layers))
    )
    _load_external_mapping(
        curator_model,
        mapped_state,
        label="official NequIP",
        required_prefixes=required_prefixes,
    )
    curator_model.model_outputs = [properties.energy, properties.forces]
    curator_model.eval()
    return curator_model
