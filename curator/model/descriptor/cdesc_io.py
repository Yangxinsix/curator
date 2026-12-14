"""Binary CDESC v1 records independent of model construction and CUDA."""

from __future__ import annotations

from collections.abc import Mapping
import hashlib
from numbers import Integral
from pathlib import Path
import struct

import numpy as np
import torch

from .cdesc_schema import MAX_INDEX, MODEL_FIELD_IDS, MODEL_KINDS, field_ids, species_numbers, validate_fields


MAGIC = b"CDESC\0\0\0"
VERSION = 1
ENDIAN_MARKER = 0x01020304
_HEADER = struct.Struct("<8sIIIIIIQ")
_SPECIES = struct.Struct("<II")
_FIELD = struct.Struct("<IBBHQQ")
_DTYPES = {1: np.dtype("<f4"), 2: np.dtype("<i4"), 3: np.dtype("u1")}
_CODES = {torch.float32: 1, torch.int32: 2, torch.uint8: 3}
_HASH = "parameter_sha256"


def _elements(shape):
    count = 1
    for extent in shape:
        count *= extent
        if extent > MAX_INDEX or count > MAX_INDEX:
            raise ValueError("CDESC shape exceeds native index capacity")
    return count


def _field(key: int, value: torch.Tensor) -> bytes:
    code = _CODES[value.dtype]
    data = value.numpy().astype(_DTYPES[code], copy=False).tobytes()
    header = _FIELD.pack(key, code, value.ndim, 0, len(data), 0)
    return header + struct.pack(f"<{value.ndim}Q", *value.shape) + data


def _digest(kind, records) -> bytes:
    # Include each tensor header and shape, excluding padding and calibration.
    digest = hashlib.sha256()
    for key in sorted(MODEL_FIELD_IDS[kind].values()):
        digest.update(records[key])
    return digest.digest()


def _align(record: bytes) -> bytes:
    return record + bytes(-len(record) % 8)


def write_cdesc(
    path: str | Path,
    model_kind: str,
    species: list[str],
    fields: Mapping[str | int, torch.Tensor],
) -> str:
    """Write validated named or numbered tensors and return a hexadecimal SHA-256.

    Pass species in increasing atomic-number order. Omit the reserved
    parameter_sha256 field, which is computed from the model parameters.
    """
    species_numbers(species)
    ids = field_ids(model_kind)
    names = {key: name for name, key in ids.items()}
    values = {}
    for key, value in fields.items():
        name = names.get(key) if isinstance(key, Integral) and not isinstance(key, bool) else key
        if name not in ids:
            raise ValueError(f"Unknown CDESC {model_kind} field {key!r}")
        if name == _HASH or name in values:
            raise ValueError(f"Duplicate or reserved CDESC field {name}")
        if (not isinstance(value, torch.Tensor) or value.layout != torch.strided
                or value.dtype not in _CODES or value.ndim > 4):
            raise ValueError(f"Invalid CDESC tensor shape or dtype for {name}")
        _elements(value.shape)
        values[name] = value.detach().cpu().contiguous()
    missing = ids.keys() - values.keys() - {_HASH}
    if missing:
        raise ValueError(f"CDESC {model_kind} model is missing fields {sorted(missing)}")
    validate_fields(model_kind, len(species), values)

    records = {ids[name]: _field(ids[name], value) for name, value in values.items()}
    digest = _digest(model_kind, records)
    records[ids[_HASH]] = _field(ids[_HASH], torch.tensor(list(digest), dtype=torch.uint8, device="cpu"))
    symbols = [_align(_SPECIES.pack(len(s), 0) + s.encode("ascii")) for s in species]
    body = b"".join(symbols + [_align(records[key]) for key in sorted(records)])
    header = _HEADER.pack(MAGIC, VERSION, ENDIAN_MARKER, MODEL_KINDS[model_kind],
                          len(species), len(records), 0, _HEADER.size + len(body))
    Path(path).write_bytes(header + body)
    return digest.hex()


class _Reader:
    """Bound all slices by the physical file before converting any tensors."""

    def __init__(self, path):
        self.data = memoryview(Path(path).read_bytes())
        self.offset = 0

    def take(self, size):
        start = self.offset
        self.offset += size
        if self.offset > len(self.data):
            raise ValueError("truncated CDESC file")
        return self.data[start:self.offset]

    def padding(self):
        if any(self.take(-self.offset % 8)):
            raise ValueError("Nonzero CDESC padding")

    def species(self, count):
        if not 1 <= count <= 118:
            raise ValueError("Invalid CDESC species count")
        symbols = []
        for _ in range(count):
            size, reserved = _SPECIES.unpack(self.take(_SPECIES.size))
            if not 1 <= size <= 2 or reserved:
                raise ValueError("Invalid CDESC species record")
            try:
                symbols.append(bytes(self.take(size)).decode("ascii"))
            except UnicodeDecodeError as exc:
                raise ValueError("Invalid CDESC species symbol") from exc
            self.padding()
        species_numbers(symbols)
        return symbols

    def field(self, names, records):
        start = self.offset
        key, code, rank, reserved, size, flags = _FIELD.unpack(self.take(_FIELD.size))
        if key not in names:
            raise ValueError(f"Unknown CDESC field {key}, missing required field")
        if reserved or flags or rank > 4 or code not in _DTYPES or key in records:
            raise ValueError(f"Invalid or duplicate CDESC field {key}")
        shape = struct.unpack(f"<{rank}Q", self.take(8 * rank))
        dtype = _DTYPES[code]
        if size != _elements(shape) * dtype.itemsize or size > len(self.data) - self.offset:
            raise ValueError(f"Invalid CDESC field {key} byte count")
        raw = self.take(size)
        records[key] = self.data[start:self.offset]
        self.padding()
        # Give the caller independent writable CPU tensors, including zero-size fields.
        array = np.frombuffer(raw, dtype=dtype).astype(dtype.newbyteorder("="), copy=True)
        return names[key], torch.from_numpy(array.reshape(shape))


def read_cdesc(path: str | Path) -> dict:
    """Validate a raw CDESC artifact and return metadata, named CPU tensors and parameter digest."""
    reader = _Reader(path)
    magic, version, endian, model, n_species, n_fields, flags, size = _HEADER.unpack(reader.take(_HEADER.size))
    if (magic, version, endian) != (MAGIC, VERSION, ENDIAN_MARKER):
        raise ValueError("Invalid CDESC magic, version or endian marker")
    if flags or size != len(reader.data) or size % 8:
        raise ValueError("Invalid CDESC flags or file size")
    kind = next((name for name, key in MODEL_KINDS.items() if key == model), None)
    if kind is None:
        raise ValueError(f"Unsupported CDESC model kind {model}")
    names = {key: name for name, key in field_ids(kind).items()}
    if n_fields != len(names):
        raise ValueError("Invalid CDESC field count")
    species = reader.species(n_species)
    records = {}
    fields = dict(reader.field(names, records) for _ in range(n_fields))
    if reader.offset != size:
        raise ValueError("Unexpected trailing CDESC data")
    digest = _digest(kind, records)
    checksum = fields[_HASH]
    if checksum.dtype != torch.uint8 or checksum.shape != (32,) or bytes(checksum.tolist()) != digest:
        raise ValueError("CDESC parameter_sha256 mismatch")
    validate_fields(kind, n_species, fields)
    return {"version": version, "model_kind": kind, "species": species,
            "fields": fields, "parameter_sha256": digest.hex()}
