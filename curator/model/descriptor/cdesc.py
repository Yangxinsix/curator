"""CDESC v1 payloads for local NEP and MTP potentials.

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
from curator.model.base import NeuralNetworkPotential
from curator.model.mtp import MTP
from curator.model.nep import NEP


MAGIC = b"CDESC\0\0\0"
VERSION = 1
ENDIAN_MARKER = 0x01020304
MODEL_KINDS = {"nep": 1, "mtp": 4}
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
    "mtp": {
        "radial_weights": 400, "linear_coefficients": 401, "atomic_bias": 402,
        "families": 403, "basis_indices": 404, "n_max": 405,
        "radial_prefactor": 406, "cutoff_power": 407, "cosine_cutoff": 408,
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
    if type(model) is not NeuralNetworkPotential or type(model.representation) not in (MTP, NEP):
        raise ValueError("CDESC requires a single MTP or NEP NeuralNetworkPotential")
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


def _mtp_fields(rep: MTP) -> dict:
    from curator.core.mtp_basis import FAMILIES
    from curator.model.mtp_backend import _NATIVE_BACKEND

    radial = rep.embeddings["radial"]
    if rep.radial_basis_name != "bessel" or not isinstance(radial.basis, BesselBasis):
        raise ValueError("CDESC MTP requires the Bessel radial basis")
    if not 1 <= rep.n_max <= 32 or radial.basis.prefactor <= 0:
        raise ValueError("CDESC MTP requires 1 <= n_max <= 32 and a positive radial prefactor")
    cutoff = radial.cutoff_fn
    cosine = rep.cutoff_fn_name == "cosine"
    polynomial = (rep.cutoff_fn_name == "polynomial" and isinstance(cutoff, PolynomialCutoff)
                  and cutoff.p == rep.cutoff_power)
    if not (polynomial or (cosine and isinstance(cutoff, CosineCutoff))) or cutoff.cutoff != rep.cutoff:
        raise ValueError("Unsupported or inconsistent CDESC MTP cutoff")
    if rep.num_moment_channels != rep.num_elements * rep.n_max:
        raise ValueError("CDESC MTP moment channel count disagrees with the radial basis")
    # Check family arity before the native packer pads unused indices with -1.
    for index, name in enumerate(FAMILIES):
        source = getattr(rep, f"basis_{name}")
        arity = 1 if index < 2 else 2 if index < 7 else 3
        if source.ndim != 2 or source.shape[1] != arity or source.dtype != torch.long:
            raise ValueError(f"Invalid CDESC MTP basis array for {name}")
    families, indices = _NATIVE_BACKEND._packed(rep)
    fields = {
        "radial_weights": radial.basis.bessel_weights,
        "linear_coefficients": rep.linear_coefficients,
        "atomic_bias": rep.atomic_bias,
        "families": families.int(), "basis_indices": indices.int(),
        "n_max": torch.tensor(rep.n_max, dtype=torch.int32),
        "radial_prefactor": torch.tensor(radial.basis.prefactor, dtype=torch.float32),
        "cutoff_power": torch.tensor(rep.cutoff_power, dtype=torch.float32),
        "cosine_cutoff": torch.tensor(cosine, dtype=torch.uint8),
    }
    _check_shapes(fields, {
        "radial_weights": (rep.n_max,), "atomic_bias": (rep.num_elements,),
        "linear_coefficients": (rep.num_elements, rep.descriptor_dim),
        "families": (rep.descriptor_dim,), "basis_indices": (rep.descriptor_dim, 3),
    })
    return fields


@torch.no_grad()
def export_cdesc(model, path: str | Path) -> str:
    """Write CDESC v1 and return the hexadecimal parameter SHA-256."""
    scale, shifts = energy_transform(model)
    rep = model.representation
    kind, fields = ("nep", _nep_fields(rep)) if isinstance(rep, NEP) else ("mtp", _mtp_fields(rep))
    fields.update(
        cutoff=torch.tensor(rep.cutoff, dtype=torch.float32),
        avg_num_neighbors=rep.avg_num_neighbors.reshape(()),
        energy_scale=scale,
        species_shift=shifts,
    )
    return _write(path, kind, rep.species, fields)
