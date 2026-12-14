"""Public raw CDESC v1 contract, independent of model construction."""

import hashlib
import struct

import pytest
import torch

from curator.model.descriptor.cdesc import read_cdesc, write_cdesc


@pytest.fixture
def fields():
    return {
        "cutoff": torch.tensor(3.), "angular_cutoff": torch.tensor(2.5),
        "avg_num_neighbors": torch.tensor(4.), "l_max": torch.tensor(1, dtype=torch.int32),
        "include_q_222": torch.tensor(0, dtype=torch.uint8),
        "include_q_1111": torch.tensor(0, dtype=torch.uint8),
        "typewise_network": torch.tensor(0, dtype=torch.uint8),
        "energy_scale": torch.tensor(2.), "species_shift": torch.tensor([.25]),
        "radial_coefficients": torch.tensor([[[1.]]]),
        "angular_coefficients": torch.tensor([[[2.]]]),
        "hidden_weight": torch.tensor([[3., 4.]]), "hidden_bias": torch.tensor([5.]),
        "type_hidden_bias": torch.tensor([[6.]]), "output_weight": torch.tensor([[7.]]),
        "atomic_bias": torch.tensor(8.), "q_222_coefficients": torch.empty(0),
    }


def test_raw_writer_matches_v1_golden_bytes(tmp_path, fields):
    path = tmp_path / "golden.cdesc"
    digest = write_cdesc(path, "nep", ["H"], fields)
    assert "parameter_sha256" not in fields
    data = path.read_bytes()
    assert len(data) == 776
    assert hashlib.sha256(data).hexdigest() == (
        "f461c9fd3b1abb9d1ded39115c3e8037a94e99b42f69d38c856b1d8dbca0dbb1"
    )
    restored = read_cdesc(str(path))["fields"]
    assert bytes(restored.pop("parameter_sha256").tolist()).hex() == digest
    torch.testing.assert_close(restored, fields)
    # Calibration is intentionally excluded from the parameter digest.
    restored["species_shift"].add_(1.)
    restored[8] = restored.pop("energy_scale").neg()
    assert write_cdesc(str(path), "nep", ["H"], restored) == digest
    assert path.read_bytes() != data
    restored["atomic_bias"].add_(1.)
    assert write_cdesc(path, "nep", ["H"], restored) != digest


@pytest.mark.parametrize("key,value,match", [
    ("parameter_sha256", torch.zeros(32, dtype=torch.uint8), "reserved"),
    (10, torch.zeros(32, dtype=torch.uint8), "reserved"),
    (1, torch.tensor(2.), "Duplicate"),
    (200, torch.tensor(2.), "Unknown"),
    ("radial_weights", torch.ones(3), "Unknown"),
    ("l_max", torch.tensor(1, dtype=torch.long), "dtype"),
    ("energy_scale", torch.tensor([2.]), "shape"),
    ("species_shift", torch.tensor([float("nan")]), "non-finite"),
    ("radial_coefficients", torch.ones(1, 1, 17), "coefficient"),
    ("hidden_weight", torch.ones(2, 1), "hidden_weight"),
    ("include_q_222", torch.tensor(2, dtype=torch.uint8), "boolean"),
    ("angular_cutoff", torch.tensor(-.1), "angular"),
    ("atomic_bias", None, "missing fields"),
])
def test_invalid_raw_fields_preserve_destination(tmp_path, fields, key, value, match):
    path = tmp_path / "existing.cdesc"
    path.write_bytes(b"original")
    if value is None:
        del fields[key]
    else:
        fields[key] = value
    with pytest.raises(ValueError, match=match):
        write_cdesc(path, "nep", ["H"], fields)
    assert path.read_bytes() == b"original"


@pytest.mark.parametrize("species", [[], ["X"], [""], ["H", "H"], ["O", "H"]])
def test_raw_species_match_native_type_order(tmp_path, fields, species):
    with pytest.raises(ValueError, match="species"):
        write_cdesc(tmp_path / "model.cdesc", "nep", species, fields)


def test_reader_checks_checksum_shape_and_accepts_reordered_records(tmp_path, fields):
    path = tmp_path / "model.cdesc"
    digest = write_cdesc(path, "nep", ["He"], fields)
    data = path.read_bytes()
    # Change record order without changing the canonical parameter digest.
    pos = 40 + 16
    records = {}
    while pos < len(data):
        key, _, rank, _, size, _ = struct.unpack_from("<IBBHQQ", data, pos)
        end = pos + 24 + 8 * rank + size
        records[key] = data[pos:end + (-end % 8)]
        pos += len(records[key])
    reordered = data[:56] + b"".join(reversed(records.values()))
    path.write_bytes(reordered)
    assert read_cdesc(path)["parameter_sha256"] == digest
    # Same 32 payload bytes, wrong digest extent and dtype.
    record = bytearray(records[10])
    struct.pack_into("<B", record, 4, 2)
    struct.pack_into("<Q", record, 24, 8)
    path.write_bytes(data.replace(records[10], record))
    with pytest.raises(ValueError, match="parameter_sha256"):
        read_cdesc(path)
