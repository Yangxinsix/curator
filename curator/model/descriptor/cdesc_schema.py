"""CDESC v1 tensor contracts shared by the reader, raw writer and model exporter.

Keep the accepted layouts in sync with interface/native/curator_cdesc.cpp.
"""

from ase.data import atomic_numbers
import torch

from curator.core.mtp_basis import FAMILIES

MAX_INDEX = 2**31 - 1
MODEL_KINDS = {"nep": 1, "ace": 2, "cace": 3, "mtp": 4, "dpa4c": 5}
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


def field_ids(kind: str) -> dict[str, int]:
    """Only the common fields applicable to this family may appear in the file."""
    if kind not in MODEL_KINDS:
        raise ValueError(f"Unknown CDESC model kind {kind!r}")
    common = {"cutoff", "avg_num_neighbors", "energy_scale", "species_shift", "parameter_sha256"}
    if kind == "nep":
        common.update(COMMON_FIELD_IDS)
    elif kind != "mtp":
        common.add("l_max")
    return {name: key for name, key in COMMON_FIELD_IDS.items() if name in common} | MODEL_FIELD_IDS[kind]


def species_numbers(species) -> list[int]:
    if not isinstance(species, (list, tuple)) or not 1 <= len(species) <= 118:
        raise ValueError("Invalid CDESC species count")
    numbers = [atomic_numbers.get(s, 0) if isinstance(s, str) else 0 for s in species]
    if min(numbers) < 1 or numbers != sorted(set(numbers)):
        raise ValueError("Invalid CDESC species order or symbol")
    return numbers


def _tensor(fields, name, shape, dtype=torch.float32, *, label=None):
    """A None extent is a variable dimension checked by the caller."""
    value = fields[name]
    if (value.dtype != dtype or value.ndim != len(shape)
            or any(n is not None and n != size for n, size in zip(shape, value.shape))):
        raise ValueError(f"Invalid CDESC {label or name} shape or dtype, expected {dtype} {shape}")
    return value


def _scalar(fields, name, dtype=torch.float32):
    return _tensor(fields, name, (), dtype).item()


def _flag(fields, name):
    value = _scalar(fields, name, torch.uint8)
    if value > 1:
        raise ValueError(f"Invalid CDESC boolean field {name}")
    return value


def _nep(f, n):
    degree = _scalar(f, "l_max", torch.int32)
    q222, q1111 = _flag(f, "include_q_222"), _flag(f, "include_q_1111")
    shared = not _flag(f, "typewise_network")
    if _scalar(f, "angular_cutoff") <= 0 or not 1 <= degree <= 4 or (q222 and degree < 2):
        raise ValueError("Unsupported CDESC NEP angular metadata or l_max")
    radial, angular = [
        _tensor(f, name, (n * n, None, None)).shape[1:]
        for name in ("radial_coefficients", "angular_coefficients")
    ]
    if min(*radial, *angular) < 1 or max(radial[1], angular[1]) > 16:
        raise ValueError("Unsupported CDESC NEP coefficient shape")
    width = radial[0] + angular[0] * (degree + q222 + q1111)
    if width > MAX_INDEX or radial[0] + angular[0] * degree * (degree + 2) > MAX_INDEX // 4:
        raise ValueError("CDESC NEP descriptor exceeds native capacity")
    h = _tensor(f, "output_weight", (n, None)).shape[1]
    if not 1 <= h <= 128:
        raise ValueError("Unsupported CDESC NEP hidden layer size")
    _tensor(f, "hidden_weight", (h, width) if shared else (n, h, width))
    _tensor(f, "hidden_bias", (h,) if shared else (n, h))
    _tensor(f, "type_hidden_bias", (n, h) if shared else (0,))
    _tensor(f, "atomic_bias", ())
    _tensor(f, "q_222_coefficients", (4 if q222 else 0,))


def _radial(f, count_name):
    count = _scalar(f, count_name, torch.int32)
    cosine = _flag(f, "cosine_cutoff")
    power = _scalar(f, "cutoff_power")
    if not 1 <= count <= 32 or _scalar(f, "radial_prefactor") <= 0 or (not cosine and power < 2):
        raise ValueError("Unsupported CDESC radial metadata")
    _tensor(f, "radial_weights", (count,))
    return count


def _linear_basis(f, n):
    channels = n * _radial(f, "n_max")
    width = _tensor(f, "linear_coefficients", (n, None)).shape[1]
    if width < 1:
        raise ValueError("Empty CDESC linear readout")
    return channels, width


def _mtp(f, n):
    channels, width = _linear_basis(f, n)
    families = _tensor(f, "families", (width,), torch.int32)
    indices = _tensor(f, "basis_indices", (width, 3), torch.int32)
    if not ((0 <= families) & (families < len(FAMILIES))).all():
        raise ValueError("Invalid CDESC MTP family")
    # The first two families have one argument and the next five have two.
    active = families[:, None] >= families.new_tensor([0, 2, 7])
    if not torch.where(active, (indices >= 0) & (indices < channels), indices == -1).all():
        raise ValueError("Invalid CDESC MTP basis index")


def _offsets(f, name, end):
    offsets = _tensor(f, name, (5,), torch.int32).tolist()
    if offsets[0] or offsets[-1] != end or offsets != sorted(offsets):
        raise ValueError(f"Invalid CDESC ACE offsets in {name}")
    return offsets


def _ace(f, n):
    channels, width = _linear_basis(f, n)
    degree, correlation = _scalar(f, "l_max", torch.int32), _scalar(f, "correlation", torch.int32)
    if not 0 <= degree <= 4 or not 1 <= correlation <= 4:
        raise ValueError("Invalid CDESC ACE angular metadata")
    combinations = _tensor(f, "channel_combinations", (None, 4), torch.int32)
    indices = _tensor(f, "coupling_indices", (None, 5), torch.int32)
    _tensor(f, "coupling_values", (len(indices),))
    channels_at = _offsets(f, "combination_offsets", len(combinations))
    couplings_at = _offsets(f, "coupling_offsets", len(indices))
    features = _offsets(f, "feature_offsets", width)
    paths = _tensor(f, "path_counts", (4,), torch.int32)
    for order, count in enumerate(paths.tolist(), start=1):
        selected = combinations[channels_at[order - 1]:channels_at[order], :order]
        terms = indices[couplings_at[order - 1]:couplings_at[order]]
        if order > correlation:
            valid = count == len(selected) == len(terms) == 0
        else:
            valid = min(count, len(selected), len(terms)) > 0
        if not valid or features[order] - features[order - 1] != len(selected) * count:
            raise ValueError("Invalid CDESC ACE feature offsets or path counts")
        if not ((0 <= selected) & (selected < channels)).all():
            raise ValueError("Invalid CDESC ACE channel index")
        angular = terms[:, :order]
        if not ((0 <= angular) & (angular < (degree + 1)**2)).all():
            raise ValueError("Invalid CDESC ACE angular index")
        if not ((0 <= terms[:, 4]) & (terms[:, 4] < count)).all():
            raise ValueError("Invalid CDESC ACE path index")


def _readout(f, width):
    dims = _tensor(f, "readout_dims", (None,), torch.int32).tolist()
    if len(dims) < 2 or min(dims) < 1 or dims[0] != width or dims[-1] != 1:
        raise ValueError("Invalid CDESC readout width")
    weights = sum(a * b for a, b in zip(dims, dims[1:]))
    biases = sum(dims[1:])
    if max(weights, biases) > MAX_INDEX:
        raise ValueError("CDESC readout exceeds native index capacity")
    _tensor(f, "readout_weights", (weights,))
    _tensor(f, "readout_biases", (biases,))
    return dims


def _cace(f, n):
    raw = _radial(f, "num_raw_radial")
    degree = _scalar(f, "l_max", torch.int32)
    radial = _scalar(f, "num_radial", torch.int32)
    angular = _scalar(f, "num_angular_features", torch.int32)
    embedding = _tensor(f, "element_embedding", (n, None)).shape[1]
    if (not 0 <= degree <= 4 or not 1 <= radial <= 32 or not 1 <= embedding <= 4
            or angular < 1 or _scalar(f, "readout_activation", torch.uint8) > 2):
        raise ValueError("Unsupported CDESC CACE dimensions or activation")
    _tensor(f, "radial_mixing", (embedding**2, degree + 1, raw, radial))
    powers = _tensor(f, "cartesian_exponents", (None, 3), torch.int32)
    if not 1 <= len(powers) <= 35 or not ((powers >= 0) & (powers <= degree)).all():
        raise ValueError("Invalid CDESC CACE Cartesian exponent")
    degrees = _tensor(f, "angular_degrees", (len(powers),), torch.int32)
    if not ((degrees == powers.sum(1)) & (degrees <= degree)).all():
        raise ValueError("Invalid CDESC CACE angular degree")
    indices = _tensor(f, "term_indices", (None, 4), torch.int32)
    _tensor(f, "term_weights", (len(indices),))
    outputs = _tensor(f, "term_outputs", (len(indices),), torch.int32)
    orders = _tensor(f, "term_orders", (len(indices),), torch.int32)
    if not ((2 <= orders) & (orders <= 4) & (1 <= outputs) & (outputs < angular)).all():
        raise ValueError("Invalid CDESC CACE angular term")
    active = orders[:, None] > orders.new_tensor([0, 1, 2, 3])
    if not (~active | ((0 <= indices) & (indices < len(powers)))).all():
        raise ValueError("Invalid CDESC CACE term index")
    _readout(f, embedding**2 * radial * angular)


def _dpa4c(f, n):
    profile = _tensor(f, "profile", (5,), torch.int32).tolist()
    if (profile != [8, 4, 4, 4, 2] or _scalar(f, "l_max", torch.int32) != 2
            or _scalar(f, "radial_modes", torch.int32) or _scalar(f, "readout_activation", torch.int32)):
        raise ValueError("Unsupported CDESC DPA4C profile or activation")
    table = _tensor(f, "radial_table", (None, 8, 3))
    step, cutoff = _scalar(f, "table_step"), _scalar(f, "cutoff")
    if len(table) < 2 or step <= 0 or abs((len(table) - 1) * step - cutoff) > 1e-5 * max(1., cutoff):
        raise ValueError("Invalid CDESC DPA4C radial table")
    for name in ("pair_scale", "pair_shift"):
        _tensor(f, name, (n, n, 8), label=f"DPA4C pair modulation {name}")
    _tensor(f, "type_embedding", (n, 8))
    for name in ("align1", "align2", "proj1"):
        _tensor(f, name, (4, 4))
    _tensor(f, "proj2", (4, 2))
    degrees = _tensor(f, "bispectrum_degrees", (24,), torch.int32)
    indices = _tensor(f, "bispectrum_indices", (24, 3), torch.int32)
    _tensor(f, "bispectrum_scale", (24,))
    for degree, (a, b, c) in zip(degrees.tolist(), indices.tolist()):
        if not ((degree == 0 and 0 <= a <= c < 4 and 0 <= b < 2)
                or (degree == 1 and 0 <= a <= b <= c < 2)):
            raise ValueError("Invalid CDESC DPA4C bispectrum index")
    _tensor(f, "calibration_mean", (70,))
    if not (_tensor(f, "calibration_inv_std", (70,)) > 0).all():
        raise ValueError("CDESC DPA4C calibration must have positive inverse standard deviations")
    if _readout(f, 70) != [70, 96, 96, 96, 1]:
        raise ValueError("Unsupported CDESC DPA4C Nano readout")


def validate_fields(kind, n, fields):
    """Validate a complete family payload after the codec checks its field IDs."""
    for name, value in fields.items():
        if value.is_floating_point() and not torch.isfinite(value).all():
            raise ValueError(f"CDESC {name} contains non-finite values")
    if _scalar(fields, "cutoff") <= 0 or _scalar(fields, "avg_num_neighbors") <= 0:
        raise ValueError("CDESC cutoff and avg_num_neighbors must be positive")
    _scalar(fields, "energy_scale")
    _tensor(fields, "species_shift", (n,))
    if kind != "nep":
        _tensor(fields, "atomic_bias", (n,))
    validators = {"nep": _nep, "mtp": _mtp, "ace": _ace, "cace": _cace, "dpa4c": _dpa4c}
    validators[kind](fields, n)
