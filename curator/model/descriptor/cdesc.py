"""CDESC v1 payloads for local atomic potentials.

The header, species and tensor records are little-endian and aligned to eight
bytes. The native executor hashes the model-specific tensor records in ID
order, including headers and extents but excluding padding and common fields.
The package separately checksums the entire file, including calibration.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
import struct

from ase.data import atomic_numbers
import torch

from curator.data import properties as p
from curator.layer import (
    AtomwiseReduce, BesselBasis, CosineCutoff, GlobalRescaleShift,
    GradientOutput, PairwiseDistance, PolynomialCutoff,
)
from curator.model.ace import ACE
from curator.model.base import NeuralNetworkPotential
from curator.model.cace import CACE
from curator.model.dpa4c import DPA4C
from curator.model.mtp import MTP
from curator.model.nep import NEP


MAGIC = b"CDESC\0\0\0"
VERSION = 1
ENDIAN_MARKER = 0x01020304
MODEL_KINDS = {"nep": 1, "ace": 2, "cace": 3, "mtp": 4, "dpa4c": 5}
_HEADER = struct.Struct("<8sIIIIIIQ")
_SPECIES = struct.Struct("<II")
_FIELD = struct.Struct("<IBBHQQ")
_DTYPES = {torch.float32: 1, torch.int32: 2, torch.uint8: 3}

COMMON_FIELD_IDS = {
    "cutoff": 1, "angular_cutoff": 2, "avg_num_neighbors": 3, "l_max": 4,
    "include_q_222": 5, "include_q_1111": 6, "typewise_network": 7,
    "energy_scale": 8, "species_shift": 9, "parameter_sha256": 10,
}
MODEL_FIELD_IDS = {
    "nep": {
        "radial_coefficients": 100, "angular_coefficients": 101,
        "hidden_weight": 102, "hidden_bias": 103, "type_hidden_bias": 104,
        "output_weight": 105, "atomic_bias": 106, "q_222_coefficients": 107,
    },
    "ace": {
        "radial_weights": 200, "linear_coefficients": 201, "atomic_bias": 202,
        "channel_combinations": 203, "combination_offsets": 204, "coupling_indices": 205,
        "coupling_values": 206, "coupling_offsets": 207, "path_counts": 208,
        "feature_offsets": 209, "n_max": 210, "correlation": 211, "radial_prefactor": 212,
        "cutoff_power": 213, "cosine_cutoff": 214,
    },
    "cace": {
        "radial_weights": 300, "element_embedding": 301, "radial_mixing": 302,
        "cartesian_exponents": 303, "angular_degrees": 304, "term_indices": 305,
        "term_weights": 306, "term_outputs": 307, "term_orders": 308, "atomic_bias": 309,
        "num_raw_radial": 310, "num_radial": 311, "num_angular_features": 312,
        "radial_prefactor": 313, "cutoff_power": 314, "cosine_cutoff": 315,
        "readout_activation": 316, "readout_dims": 317, "readout_weights": 318,
        "readout_biases": 319,
    },
    "mtp": {
        "radial_weights": 400, "linear_coefficients": 401, "atomic_bias": 402,
        "families": 403, "basis_indices": 404, "n_max": 405,
        "radial_prefactor": 406, "cutoff_power": 407, "cosine_cutoff": 408,
    },
    "dpa4c": {
        "profile": 500, "radial_modes": 501, "table_step": 502, "radial_table": 503,
        "pair_scale": 504, "pair_shift": 505, "type_embedding": 506,
        "align1": 507, "align2": 508, "proj1": 509, "proj2": 510,
        "bispectrum_degrees": 511, "bispectrum_indices": 512, "bispectrum_scale": 513,
        "calibration_mean": 514, "calibration_inv_std": 515, "readout_weights": 516,
        "readout_biases": 517, "readout_dims": 518, "atomic_bias": 519,
        "readout_activation": 520,
    },
}


def _field(field_id: int, name: str, value: torch.Tensor) -> bytes:
    if value.dtype not in _DTYPES:
        raise ValueError(f"CDESC {name} has unsupported dtype {value.dtype}")
    value = value.detach().cpu().contiguous()
    if value.is_floating_point() and not torch.isfinite(value).all():
        raise ValueError(f"CDESC {name} contains non-finite values")
    array = value.numpy()
    data = array.astype(array.dtype.newbyteorder("<"), copy=False).tobytes()
    header = _FIELD.pack(field_id, _DTYPES[value.dtype], value.ndim, 0, len(data), 0)
    return header + struct.pack(f"<{value.ndim}Q", *value.shape) + data


def _align(record: bytes) -> bytes:
    return record + bytes(-len(record) % 8)


def _write(path, kind, species, fields) -> str:
    records = []
    for symbol in species:
        raw = symbol.encode("utf-8")
        records.append(_align(_SPECIES.pack(len(raw), 0) + raw))
    ids = {**COMMON_FIELD_IDS, **MODEL_FIELD_IDS[kind]}
    tensors = {ids[name]: _field(ids[name], name, value) for name, value in fields.items()}
    digest = hashlib.sha256()
    for key in sorted(MODEL_FIELD_IDS[kind].values()):
        digest.update(tensors[key])
    checksum = torch.tensor(list(digest.digest()), dtype=torch.uint8)
    key = COMMON_FIELD_IDS["parameter_sha256"]
    tensors[key] = _field(key, "parameter_sha256", checksum)
    records.extend(_align(tensors[key]) for key in sorted(tensors))
    header = _HEADER.pack(
        MAGIC, VERSION, ENDIAN_MARKER, MODEL_KINDS[kind], len(species), len(tensors),
        0, _HEADER.size + sum(map(len, records)),
    )
    Path(path).write_bytes(header + b"".join(records))
    return digest.hexdigest()


def _check_model(model) -> list[int]:
    if type(model) is not NeuralNetworkPotential or type(model.representation) not in _EXPORTERS:
        raise ValueError("CDESC requires a single ACE, CACE, DPA4C, MTP or NEP NeuralNetworkPotential")
    rep = model.representation
    if model.energy_derivative_scaling_version != 1:
        raise ValueError("CDESC requires energy derivative scaling version 1")
    if any(v.is_floating_point() and v.dtype != torch.float32 for v in model.state_dict().values()):
        raise ValueError("CDESC requires float32 parameters and buffers")
    for owner in (model, rep):
        heads = owner.heads or []
        if heads:
            head = heads[0]
            key = head.get("key") if isinstance(head, dict) else getattr(head, "key", head)
            if len(heads) != 1 or key != p.energy:
                raise ValueError("CDESC only supports a single energy head")
    if any(type(m) is not PairwiseDistance for m in model.input_modules):
        raise ValueError("CDESC encountered an unsupported input transform")
    allowed = {p.energy, p.atomic_energy, p.forces, p.stress, p.virial, p.edge_forces}
    if p.energy not in model.model_outputs or set(model.model_outputs) - allowed:
        raise ValueError("CDESC requires energy and supports only its derivatives and atomic energies")
    for module in model.output_modules:
        if type(module) is AtomwiseReduce:
            if module.output_key != p.energy or module.aggregation_mode != "sum":
                raise ValueError("CDESC requires summed atomic energy")
        elif type(module) is GradientOutput:
            if not module.grad_on_edge_diff or module.compute_edge_forces_only:
                raise ValueError("CDESC requires conservative edge gradients")
        elif type(module) is not GlobalRescaleShift:
            raise ValueError(f"Unsupported CDESC output transform {type(module).__name__}")
    for cls in (GradientOutput, GlobalRescaleShift):
        if sum(type(m) is cls for m in model.output_modules) > 1:
            raise ValueError(f"CDESC supports at most one {cls.__name__}")
    if not rep.species or len(rep.species) != rep.num_elements:
        raise ValueError("CDESC requires an explicit species list")
    numbers = [atomic_numbers.get(symbol, 0) for symbol in rep.species]
    mapper = (rep.z_to_type if isinstance(rep, NEP)
              else rep.embeddings["onehot"].type_mapper.Z_to_index)
    if (min(numbers) < 1 or numbers != sorted(set(numbers))
            or mapper[numbers].tolist() != list(range(len(numbers)))):
        raise ValueError("CDESC species order disagrees with the model's atomic type map")
    if rep.cutoff <= 0 or rep.avg_num_neighbors.numel() != 1 or rep.avg_num_neighbors.item() <= 0:
        raise ValueError("CDESC requires positive cutoff and avg_num_neighbors")
    return numbers


@torch.no_grad()
def energy_transform(model) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the scalar scale and combined shifts in CDESC species order."""
    numbers = _check_model(model)
    module = next((m for m in model.output_modules if isinstance(m, GlobalRescaleShift)), None)
    if module is None:
        return torch.tensor(1., dtype=torch.float32), torch.zeros(len(numbers), dtype=torch.float32)
    if not module._initialized:
        raise ValueError("CDESC cannot export an uninitialized GlobalRescaleShift")
    if module._physical_contributions or module._normalized_copies:
        raise ValueError("CDESC cannot encode physical contributions or normalized copies")
    transforms = (module.scales, module.shifts, module.atomic_scales, module.atomic_shifts)
    if (len(module.heads) != 1 or module._reduced_outputs != [(p.energy, p.atomic_energy, "sum")]
            or any(len(group) != 1 or group[0].data_key != p.atomic_energy for group in transforms)):
        raise ValueError("CDESC requires summed atomic-energy rescaling")
    if module.atomic_scales[0].enabled:
        raise ValueError("CDESC does not support per-species energy scaling")
    scale = module.scales[0].scale
    shift = module.shifts[0].shift
    if scale.numel() != 1 or shift.numel() != 1:
        raise ValueError("CDESC energy scale and shift must be scalars")
    offsets = module.atomic_shifts[0]
    species_shift = shift.reshape(()).expand(len(numbers))
    if offsets.enabled:
        species_shift = species_shift + offsets.values[numbers]
    return scale.reshape(()), species_shift


def _check_shapes(fields, shapes):
    for name, expected in shapes.items():
        if fields[name].shape != expected:
            raise ValueError(f"Invalid CDESC {name} shape, expected {expected}")


def _nep_fields(rep: NEP) -> dict:
    if rep.angular_cutoff <= 0 or not 1 <= rep.l_max <= 4 or (rep.include_q_222 and rep.l_max < 2):
        raise ValueError("Unsupported CDESC NEP angular cutoff or l_max")
    nr, na = rep.n_max_radial + 1, rep.n_max_angular + 1
    br, ba = rep.basis_size_radial + 1, rep.basis_size_angular + 1
    n, h = rep.num_elements, rep.num_neurons
    if min(nr, na, br, ba, h) < 1 or max(br, ba) > 16 or h > 128:
        raise ValueError("Unsupported CDESC NEP basis or hidden layer size")
    dim = nr + na * (rep.l_max + rep.include_q_222 + rep.include_q_1111)
    fields = {name: getattr(rep, name) for name in MODEL_FIELD_IDS["nep"]}
    _check_shapes(fields, {
        "radial_coefficients": (n * n, nr, br), "angular_coefficients": (n * n, na, ba),
        "hidden_weight": (n, h, dim) if rep.typewise_network else (h, dim),
        "hidden_bias": (n, h) if rep.typewise_network else (h,),
        "type_hidden_bias": (0,) if rep.typewise_network else (n, h),
        "output_weight": (n, h), "atomic_bias": (),
        "q_222_coefficients": (4,) if rep.include_q_222 else (0,),
    })
    fields["angular_cutoff"] = torch.tensor(rep.angular_cutoff, dtype=torch.float32)
    fields["l_max"] = torch.tensor(rep.l_max, dtype=torch.int32)
    for name in ("include_q_222", "include_q_1111", "typewise_network"):
        fields[name] = torch.tensor(getattr(rep, name), dtype=torch.uint8)
    return fields


def _radial_fields(rep, count: int) -> dict:
    family = type(rep).__name__
    radial = rep.embeddings["radial"]
    if rep.radial_basis_name != "bessel" or not isinstance(radial.basis, BesselBasis):
        raise ValueError(f"CDESC {family} requires the Bessel radial basis")
    if not 1 <= count <= 32 or radial.basis.prefactor <= 0:
        raise ValueError(f"CDESC {family} requires 1 to 32 radial weights and a positive prefactor")
    if radial.basis.bessel_weights.shape != (count,):
        raise ValueError(f"CDESC {family} radial weight count disagrees with the basis")
    cutoff = radial.cutoff_fn
    cosine = rep.cutoff_fn_name == "cosine"
    polynomial = (rep.cutoff_fn_name == "polynomial" and isinstance(cutoff, PolynomialCutoff)
                  and cutoff.p == rep.cutoff_power and cutoff.p >= 2.)
    if not (polynomial or (cosine and isinstance(cutoff, CosineCutoff))) or cutoff.cutoff != rep.cutoff:
        raise ValueError(f"Unsupported or inconsistent CDESC {family} cutoff")
    return {
        "radial_weights": radial.basis.bessel_weights,
        "radial_prefactor": torch.tensor(radial.basis.prefactor, dtype=torch.float32),
        "cutoff_power": torch.tensor(rep.cutoff_power, dtype=torch.float32),
        "cosine_cutoff": torch.tensor(cosine, dtype=torch.uint8),
    }


def _mtp_fields(rep: MTP) -> dict:
    from curator.core.mtp_basis import FAMILIES
    from curator.model.mtp_backend import _NATIVE_BACKEND

    fields = _radial_fields(rep, rep.n_max)
    if rep.num_moment_channels != rep.num_elements * rep.n_max:
        raise ValueError("CDESC MTP moment channel count disagrees with the radial basis")
    # Check family arity before the native packer pads unused indices with -1.
    for index, name in enumerate(FAMILIES):
        source = getattr(rep, f"basis_{name}")
        arity = 1 if index < 2 else 2 if index < 7 else 3
        if source.ndim != 2 or source.shape[1] != arity or source.dtype != torch.long:
            raise ValueError(f"Invalid CDESC MTP basis array for {name}")
    families, indices = _NATIVE_BACKEND._packed(rep)
    fields.update(
        linear_coefficients=rep.linear_coefficients, atomic_bias=rep.atomic_bias,
        families=families.int(), basis_indices=indices.int(),
        n_max=torch.tensor(rep.n_max, dtype=torch.int32),
    )
    _check_shapes(fields, {
        "radial_weights": (rep.n_max,), "atomic_bias": (rep.num_elements,),
        "linear_coefficients": (rep.num_elements, rep.descriptor_dim),
        "families": (rep.descriptor_dim,), "basis_indices": (rep.descriptor_dim, 3),
    })
    return fields


def _ace_fields(rep: ACE) -> dict:
    from curator.model.ace_backend import _NATIVE_BACKEND

    fields = _radial_fields(rep, rep.n_max)
    if not 0 <= rep.l_max <= 4 or not 1 <= rep.correlation <= 4:
        raise ValueError("Unsupported CDESC ACE angular degree or correlation")
    combinations, offsets, indices, values, coupling_offsets, paths, features = _NATIVE_BACKEND._packed(rep)
    fields.update(
        l_max=torch.tensor(rep.l_max, dtype=torch.int32),
        linear_coefficients=rep.linear_coefficients, atomic_bias=rep.atomic_bias,
        channel_combinations=combinations.int(), combination_offsets=offsets.int(),
        coupling_indices=indices.int(), coupling_values=values, coupling_offsets=coupling_offsets.int(),
        path_counts=paths.int(), feature_offsets=features.int(),
        n_max=torch.tensor(rep.n_max, dtype=torch.int32),
        correlation=torch.tensor(rep.correlation, dtype=torch.int32),
    )
    _check_shapes(fields, {
        "linear_coefficients": (rep.num_elements, rep.descriptor_dim),
        "atomic_bias": (rep.num_elements,),
    })
    return fields


def _linear(layer):
    """Return a scalar weight layer and its sole activation without dropping adapters."""
    from curator.layer import Dense
    from curator.layer.wrappers.scalar import ELoRAScalarLinearLayer, ScalarLinearLayer

    if type(layer) is Dense:
        linear = layer.linear
        if getattr(linear, "activation", None) is not None:
            raise ValueError("CDESC Dense cannot contain two activations")
    else:
        linear = layer
    if type(linear) not in (ScalarLinearLayer, ELoRAScalarLinearLayer):
        raise ValueError("CDESC requires standard Dense/ScalarLinear layers")
    if type(linear) is ELoRAScalarLinearLayer and linear._has_unmerged_elora():
        raise ValueError("CDESC readout rejects unmerged LoRA")
    if (linear.weight_multiplier, linear.weight_divisor, linear.output_multiplier) != (1., 1., 1.):
        raise ValueError("CDESC readout rejects custom multipliers")
    if linear.bias is None or tuple(linear.weight.shape) != (linear.in_features, linear.out_features):
        raise ValueError("CDESC readout requires a matrix and a bias in every layer")
    if tuple(linear.bias.shape) != (linear.out_features,):
        raise ValueError("CDESC readout bias shape disagrees with layer width")
    return linear, layer.activation


def _cace_readout(rep: CACE) -> dict:
    from torch import nn

    if type(rep.readout) is not nn.Sequential or not rep.readout:
        raise ValueError("CDESC CACE requires a non-empty standard Sequential readout")
    activations = {"identity": (0, nn.Identity), "silu": (1, nn.SiLU), "tanh": (2, nn.Tanh)}
    if rep.readout_activation not in activations:
        raise ValueError("Unsupported CDESC CACE activation")
    activation_id, hidden = activations[rep.readout_activation]
    dims, weights, biases = [rep.descriptor_dim], [], []
    for index, layer in enumerate(rep.readout):
        linear, activation = _linear(layer)
        expected = nn.Identity if index == len(rep.readout) - 1 else hidden
        if (nn.Identity if activation is None else type(activation)) is not expected:
            raise ValueError("CDESC CACE requires a uniform hidden activation and an identity output")
        if dims[-1] != linear.in_features or linear.out_features < 1:
            raise ValueError("CDESC CACE readout dimensions do not connect")
        dims.append(linear.out_features)
        weights.append(linear.weight.flatten())
        biases.append(linear.bias)
    if dims[-1] != 1:
        raise ValueError("CDESC CACE readout must return one scalar")
    return {
        "readout_activation": torch.tensor(activation_id, dtype=torch.uint8),
        "readout_dims": torch.tensor(dims, dtype=torch.int32),
        "readout_weights": torch.cat(weights),
        "readout_biases": torch.cat(biases),
    }


def _cace_fields(rep: CACE) -> dict:
    from curator.model.cace_backend import _NATIVE_BACKEND

    fields = _radial_fields(rep, rep.num_raw_radial)
    if rep.trainable_radial or rep.embeddings["radial"].basis.trainable:
        raise ValueError("CDESC CACE requires fixed Bessel frequencies")
    if not (0 <= rep.l_max <= 4 and 1 <= rep.embedding_dim <= 4 and 1 <= rep.num_radial <= 32):
        raise ValueError("CDESC CACE model dimensions exceed native limits")
    powers, degrees, indices, weights, outputs, orders = _NATIVE_BACKEND._packed(rep)
    fields.update(
        l_max=torch.tensor(rep.l_max, dtype=torch.int32),
        element_embedding=rep.element_embedding.weight, radial_mixing=rep.radial_mixing,
        cartesian_exponents=powers.int(), angular_degrees=degrees.int(), term_indices=indices.int(),
        term_weights=weights, term_outputs=outputs.int(), term_orders=orders.int(), atomic_bias=rep.atomic_bias,
        num_raw_radial=torch.tensor(rep.num_raw_radial, dtype=torch.int32),
        num_radial=torch.tensor(rep.num_radial, dtype=torch.int32),
        num_angular_features=torch.tensor(rep.num_angular_features, dtype=torch.int32),
        **_cace_readout(rep),
    )
    _check_shapes(fields, {
        "element_embedding": (rep.num_elements, rep.embedding_dim),
        "radial_mixing": (rep.embedding_dim ** 2, rep.l_max + 1, rep.num_raw_radial, rep.num_radial),
        "atomic_bias": (rep.num_elements,),
    })
    return fields


def _dpa4c_fields(rep: DPA4C) -> dict:
    if (rep.channels, rep.l_max, rep.radial_modes) != (8, 2, 0):
        raise ValueError("CDESC DPA4C supports only Nano (C=8, L=2, R=0)")
    if rep.readout_hidden_features != [96, 96, 96] or rep.readout_activation != "silu":
        raise ValueError("CDESC DPA4C Nano requires three 96-wide SiLU hidden layers")
    for layer in (rep.readout_input, *rep.readout_hidden, rep.readout_head):
        _, activation = _linear(layer)
        if activation is not None and type(activation) is not torch.nn.Identity:
            raise ValueError("CDESC DPA4C cannot preserve a custom layer activation")
    payload = rep._materialize_native(step=.002)
    integer = {"profile", "bispectrum_degrees", "bispectrum_indices", "readout_dims", "readout_activation"}
    fields = {
        "l_max": torch.tensor(rep.l_max, dtype=torch.int32),
        "radial_modes": torch.tensor(rep.radial_modes, dtype=torch.int32),
    }
    for key in MODEL_FIELD_IDS["dpa4c"]:
        if key == "radial_modes":
            continue
        if key not in payload:
            raise ValueError(f"Missing CDESC DPA4C field {key}")
        fields[key] = torch.as_tensor(payload[key], dtype=torch.int32 if key in integer else torch.float32)
    if fields["profile"].tolist() != [8, 4, 4, 4, 2] or fields["readout_dims"].tolist() != [70, 96, 96, 96, 1]:
        raise ValueError("Unsupported CDESC DPA4C profile or readout")
    if not (fields["calibration_inv_std"] > 0).all():
        raise ValueError("CDESC DPA4C calibration must have positive inverse standard deviations")
    n = rep.num_elements
    _check_shapes(fields, {
        "radial_table": (round(rep.cutoff / .002) + 1, 8, 3), "pair_scale": (n, n, 8),
        "pair_shift": (n, n, 8), "type_embedding": (n, 8), "align1": (4, 4), "align2": (4, 4),
        "proj1": (4, 4), "proj2": (4, 2), "bispectrum_degrees": (24,),
        "bispectrum_indices": (24, 3), "bispectrum_scale": (24,), "calibration_mean": (70,),
        "calibration_inv_std": (70,), "readout_weights": (70 * 96 + 2 * 96 * 96 + 96,),
        "readout_biases": (3 * 96 + 1,), "atomic_bias": (n,),
    })
    return fields


_EXPORTERS = {
    NEP: ("nep", _nep_fields), ACE: ("ace", _ace_fields), CACE: ("cace", _cace_fields),
    MTP: ("mtp", _mtp_fields), DPA4C: ("dpa4c", _dpa4c_fields),
}


@torch.no_grad()
def export_cdesc(model, path: str | Path) -> str:
    """Write CDESC v1 and return the hexadecimal parameter SHA-256."""
    scale, shifts = energy_transform(model)
    rep = model.representation
    kind, export_fields = _EXPORTERS[type(rep)]
    fields = export_fields(rep)
    fields.update(
        cutoff=torch.tensor(rep.cutoff, dtype=torch.float32),
        avg_num_neighbors=rep.avg_num_neighbors.reshape(()),
        energy_scale=scale,
        species_shift=shifts,
    )
    return _write(path, kind, rep.species, fields)
