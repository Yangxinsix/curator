"""Portable model packages for LAMMPS pair_style curator.

Reading the manifest never imports Torch or deserializes model payloads.
Checksums detect damage, but do not authenticate a package or make Python
models from an untrusted source safe to execute.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path, PureWindowsPath
from typing import Iterable

SCHEMA = "curator.lammps.model"
VERSION = 1
_FORMATS = {"native_cuda": "cdesc", "torchscript": "torchscript", "mliap": "python"}


def manifest_path(path: str | Path) -> Path:
    path = Path(path).expanduser()
    return path / "model.json" if path.is_dir() or path.suffix != ".json" else path


def is_lammps_package(path: str | Path) -> bool:
    path = Path(path).expanduser()
    return (path / "model.json").is_file() if path.is_dir() else path.suffix == ".json"


def _sha256(filename: Path) -> str:
    digest = hashlib.sha256()
    with filename.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_entry(root: Path, entry: dict, verify: bool) -> None:
    backend = entry.get("backend") if isinstance(entry, dict) else None
    if not isinstance(backend, str) or backend not in _FORMATS:
        raise ValueError("Unknown LAMMPS model backend.")
    runtime = entry.get("runtime")
    if not isinstance(runtime, dict) or type(runtime.get("mpi")) is not bool:
        raise ValueError("LAMMPS runtime must declare MPI support.")
    if runtime.get("newton", "on") != "on":
        raise ValueError("Unified Curator model packages require newton on.")
    payload = entry.get("payload")
    if not isinstance(payload, dict) or payload.get("format") != _FORMATS[backend]:
        raise ValueError("LAMMPS payload format does not match its backend.")
    name = payload.get("path")
    if (not isinstance(name, str) or not name or PureWindowsPath(name).anchor
            or "\\" in name or ".." in Path(name).parts):
        raise ValueError("LAMMPS model payload paths must stay inside the package.")
    filename = (root / name).resolve()
    if not filename.is_relative_to(root):
        raise ValueError("LAMMPS model payload symlinks must stay inside the package.")
    if not filename.is_file():
        raise FileNotFoundError(filename)
    if verify and _sha256(filename) != payload.get("sha256"):
        raise ValueError(f"LAMMPS model payload checksum mismatch: {filename}")


def _unique_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate LAMMPS manifest key: {key!r}")
        result[key] = value
    return result


def read_manifest(path: str | Path, *, verify: bool = True) -> dict:
    """Check the v1 model contract, including every optional fallback payload."""
    from ase.data import atomic_numbers

    path = manifest_path(path)
    metadata = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_unique_keys)
    if not isinstance(metadata, dict) or metadata.get("schema") != SCHEMA:
        raise ValueError("Unsupported Curator LAMMPS model manifest schema.")
    version = metadata.get("version")
    if any(type(v) is not int or v != VERSION for v in (version, metadata.get("schema_version", version))):
        raise ValueError("Unsupported Curator LAMMPS model manifest version.")
    species = metadata.get("species")
    if (not isinstance(species, list) or not species
            or not all(isinstance(s, str) and atomic_numbers.get(s) for s in species)
            or len(set(species)) != len(species)):
        raise ValueError("LAMMPS model species must be a nonempty, unique ordered list of element symbols.")
    cutoff = metadata.get("cutoff")
    if type(cutoff) not in (int, float) or not math.isfinite(cutoff) or cutoff <= 0:
        raise ValueError("LAMMPS model cutoff must be finite and positive.")
    if metadata.get("units") != "metal":
        raise ValueError("Curator LAMMPS deployments currently require units metal.")
    capabilities = metadata.get("capabilities")
    outputs = capabilities.get("outputs") if isinstance(capabilities, dict) else None
    if not isinstance(outputs, list) or not all(isinstance(k, str) and k for k in outputs):
        raise ValueError("LAMMPS model capabilities must declare an outputs list.")
    root = path.parent.resolve()
    _read_entry(root, metadata, verify)
    if "fallback" in metadata:
        fallback = metadata["fallback"]
        _read_entry(root, fallback, verify)
        if metadata["backend"] != "native_cuda" or fallback["backend"] != "mliap":
            raise ValueError("Only native CUDA packages can declare an ML-IAP fallback.")
    return metadata


def validate_capabilities(
    metadata: dict, *, species: Iterable[str] | None = None, units: str = "metal",
    mpi_ranks: int = 1, required_outputs: Iterable[str] = (), kokkos: bool | None = None,
    use_fallback: bool = False,
) -> None:
    """Validate a LAMMPS invocation against the selected executor's contract."""
    if units != metadata["units"]:
        raise ValueError(f"Model requires units {metadata['units']}, input requests {units}.")
    if species is not None and list(species) != metadata["species"]:
        raise ValueError("LAMMPS type order must match the manifest species order exactly.")
    entry = metadata.get("fallback") if use_fallback else metadata
    if not entry:
        raise ValueError("This LAMMPS package has no reference fallback.")
    runtime = entry["runtime"]
    if type(mpi_ranks) is not int or mpi_ranks < 1:
        raise ValueError("mpi_ranks must be a positive integer.")
    if mpi_ranks > 1 and not runtime["mpi"]:
        raise ValueError("This model executor supports one MPI rank.")
    if kokkos is False and (entry["backend"] == "native_cuda" or runtime.get("kokkos_required")
                            or (mpi_ranks > 1 and runtime.get("mpi_requires_kokkos_halo"))):
        raise ValueError("This model executor requires Kokkos.")
    missing = set(required_outputs) - set(metadata["capabilities"]["outputs"])
    if missing:
        raise ValueError(f"Model does not provide required LAMMPS outputs: {sorted(missing)}")
