"""Portable model packages for LAMMPS pair_style curator.

Reading the manifest never imports Torch or deserializes model payloads.
Checksums detect damage, but do not authenticate a package or make Python
models from an untrusted source safe to execute.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
from pathlib import Path, PureWindowsPath
from typing import Iterable

SCHEMA = "curator.lammps.model"
VERSION = 1
_FORMATS = {
    "mliap": "python", "torchscript": "torchscript", "native_cuda": "cdesc",
    "jax": "npz", "pjrt": "stablehlo",
}
JAX_PAYLOAD_SUFFIXES = {"jax": ".npz", "pjrt": ".mlirbc"}
JAX_BACKENDS = tuple(JAX_PAYLOAD_SUFFIXES)
BACKENDS = ("auto", *_FORMATS)
_OUTPUTS = ("energy", "atomic_energy", "forces", "virial", "atomic_virial")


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


def _validate_sha256(value) -> None:
    if not isinstance(value, str) or not re.fullmatch("[0-9a-f]{64}", value):
        raise ValueError("Expected a lowercase hexadecimal SHA-256 checksum.")


def deployment_capacities(backend: str, max_atoms: int | None, max_edges: int | None) -> dict:
    """Check the two fixed buffer sizes shared by the PJRT exporter and runner."""
    if backend != "pjrt":
        if max_atoms is not None or max_edges is not None:
            raise ValueError("--max-atoms and --max-edges require --backend pjrt.")
        return {}
    from curator.backends.jax.lammps.pjrt import validate_capacity

    validate_capacity(max_atoms, max_edges)
    return {"max_atoms": max_atoms, "max_edges": max_edges}


def _check_pjrt_runtime(runtime: dict) -> None:
    abi = runtime.get("pjrt_abi")
    if type(abi) is not int or abi != 1 or runtime.get("platform") != "cuda":
        raise ValueError("PJRT requires pjrt_abi=1 and platform=cuda.")
    deployment_capacities("pjrt", runtime.get("max_atoms"), runtime.get("max_edges"))
    for key in ("python_required", "libtorch_required", "kokkos_required"):
        if runtime.get(key) is not False:
            raise ValueError(f"PJRT requires {key}=false.")
    if runtime.get("mpi_host_only") or runtime.get("mpi_requires_kokkos_halo"):
        raise ValueError("PJRT uses its own MPI halo exchange.")
    if runtime.get("required_lammps_packages") != ["CURATOR"]:
        raise ValueError("PJRT requires only the CURATOR LAMMPS package.")


def _read_entry(root: Path, entry: dict, verify: bool) -> None:
    backend = entry.get("backend") if isinstance(entry, dict) else None
    if not isinstance(backend, str) or backend not in _FORMATS:
        raise ValueError("Unknown LAMMPS model backend.")
    runtime = entry.get("runtime")
    if not isinstance(runtime, dict) or type(runtime.get("mpi")) is not bool:
        raise ValueError("LAMMPS runtime must declare MPI support.")
    for key in ("kokkos_required", "mpi_requires_kokkos_halo", "mpi_host_only",
                "mpi_single_node", "uncertainty_bridge_required"):
        if key in runtime and type(runtime[key]) is not bool:
            raise ValueError(f"LAMMPS runtime flag {key} must be boolean.")
    if backend in JAX_BACKENDS:
        if runtime["mpi"] and (runtime.get("mpi_ghost_semantics") != "owned_energy_ghost_reverse"
                               or (backend == "jax" and not runtime.get("mpi_host_only"))):
            raise ValueError(f"The {backend.upper()} executor requires a compatible MPI halo deployment.")
        if runtime.get("uncertainty_bridge_required"):
            raise ValueError(f"The {backend.upper()} executor does not support an uncertainty bridge.")
    if backend == "pjrt":
        _check_pjrt_runtime(runtime)
    elif {"max_atoms", "max_edges", "pjrt_abi"}.intersection(runtime):
        raise ValueError("Only a PJRT package can declare fixed buffer sizes or a PJRT ABI.")
    if runtime.get("mpi_single_node", False) != (runtime["mpi"] and backend == "native_cuda"):
        raise ValueError("Only single-node MPI is supported for native Curator CUDA models.")
    if runtime.get("newton", "on") != "on":
        raise ValueError("Unified Curator model packages require newton on.")
    payload = _read_payload(root, entry.get("payload"), backend, verify)
    if backend == "pjrt" and runtime["mpi"]:
        halo = _read_payload(root, entry.get("halo_payload"), backend, verify)
        if halo == payload:
            raise ValueError("PJRT requires distinct single-rank and MPI entry points.")
        width = entry["halo_payload"].get("max_width")
        # Leave room for LAMMPS' communication buffer growth factor.
        if type(width) is not int or width < 0 or width * runtime["max_atoms"] > (2**31 - 1) // 2:
            raise ValueError("Invalid PJRT halo max_width for the configured max_atoms.")
    elif "halo_payload" in entry:
        raise ValueError("Only an MPI-capable PJRT package can have a halo payload.")


def _read_payload(root, payload, backend, verify):
    if not isinstance(payload, dict) or payload.get("format") != _FORMATS[backend]:
        raise ValueError("LAMMPS payload format does not match its backend.")
    name = payload.get("path")
    if (not isinstance(name, str) or not name or "\x00" in name or PureWindowsPath(name).anchor
            or "\\" in name or ".." in Path(name).parts):
        raise ValueError("LAMMPS model payload paths must stay inside the package.")
    filename = (root / name).resolve()
    if not filename.is_relative_to(root):
        raise ValueError("LAMMPS model payload symlinks must stay inside the package.")
    # ML-IAP chooses its loader by suffix. Check both sides of any symlink.
    for owner, suffix in JAX_PAYLOAD_SUFFIXES.items():
        if backend == owner:
            if Path(name).suffix != suffix or filename.suffix != suffix:
                raise ValueError(f"{owner.upper()} payloads require the lowercase {suffix} suffix.")
        elif name.lower().endswith(suffix) or filename.name.lower().endswith(suffix):
            raise ValueError(f"The {suffix} suffix requires the {owner} backend.")
    if not filename.is_file():
        raise FileNotFoundError(filename)
    _validate_sha256(payload.get("sha256"))
    if verify and _sha256(filename) != payload["sha256"]:
        raise ValueError(f"LAMMPS model payload checksum mismatch: {filename}")
    return filename


def _unique_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate LAMMPS manifest key: {key!r}")
        result[key] = value
    return result


def _finite_number(text):
    value = float(text)
    if not math.isfinite(value):
        raise ValueError("LAMMPS manifest numbers must be finite.")
    return value


def read_manifest(path: str | Path, *, verify: bool = True) -> dict:
    """Check the v1 model contract, including every optional fallback payload."""
    from ase.data import atomic_numbers

    path = manifest_path(path)
    if path.stat().st_size > 1024 * 1024:
        raise ValueError("LAMMPS model manifest exceeds 1 MiB.")
    metadata = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_unique_keys,
                          parse_float=_finite_number, parse_constant=_finite_number)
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
    trained = metadata.get("model_species", species)
    if (not isinstance(trained, list) or len(trained) != len(species)
            or not all(isinstance(s, str) for s in trained) or set(trained) != set(species)):
        raise ValueError("LAMMPS species and model_species must describe the same elements.")
    if "parameter_sha256" in metadata:
        _validate_sha256(metadata["parameter_sha256"])
    scaling_version = metadata.get("energy_derivative_scaling_version", 1)
    if type(scaling_version) is not int or scaling_version != 1:
        raise ValueError("LAMMPS deployment requires energy derivative scaling version 1.")
    if metadata.get("backend") == "pjrt" and "dtype" not in metadata:
        raise ValueError("A PJRT package must declare its dtype.")
    if metadata.get("dtype", "float32") not in ("float32", "float64"):
        raise ValueError("LAMMPS model dtype must be float32 or float64.")
    cutoff = metadata.get("cutoff")
    if type(cutoff) not in (int, float) or not 0 < cutoff < math.inf:
        raise ValueError("LAMMPS model cutoff must be finite and positive.")
    if metadata.get("units") != "metal":
        raise ValueError("Curator LAMMPS deployments currently require units metal.")
    capabilities = metadata.get("capabilities")
    outputs = capabilities.get("outputs") if isinstance(capabilities, dict) else None
    if (not isinstance(outputs, list) or not all(isinstance(k, str) and k and "\x00" not in k for k in outputs)
            or not {"energy", "forces"}.issubset(outputs)):
        raise ValueError("LAMMPS model capabilities must declare outputs including energy and forces.")
    if metadata.get("backend") == "torchscript" and "atomic_virial" in outputs:
        raise ValueError("Curator TorchScript does not supply per-atom virials.")
    for key in ("charges", "production_md", "force_closure"):
        if key in capabilities and type(capabilities[key]) is not bool:
            raise ValueError(f"LAMMPS capability {key} must be boolean.")
    for key in ("scalar_uncertainty", "per_atom_uncertainty"):
        keys = capabilities.get(key, [])
        if not isinstance(keys, list) or not all(k in outputs for k in keys):
            raise ValueError(f"LAMMPS capability {key} must list declared outputs.")
    if metadata.get("backend") in JAX_BACKENDS:
        size = metadata.get("ensemble_size", 1)
        if type(size) is not int or size != 1 or metadata.get("head") is not None:
            raise ValueError("JAX deployment requires a single model without a selected head.")
        if (capabilities.get("uncertainty", "none") not in (None, "none")
                or capabilities.get("scalar_uncertainty") or capabilities.get("per_atom_uncertainty")
                or capabilities.get("charges") or not capabilities.get("force_closure", True)
                or set(outputs) - set(_OUTPUTS)):
            raise ValueError("JAX deployment requires conservative energy outputs without charges or uncertainty.")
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
    capabilities = metadata["capabilities"]
    if capabilities.get("charges") or not capabilities.get("force_closure", True):
        raise ValueError("QEq and models without force closure are unsupported by this LAMMPS bridge.")
    entry = metadata.get("fallback") if use_fallback else metadata
    if not entry:
        raise ValueError("This LAMMPS package has no reference fallback.")
    runtime = entry["runtime"]
    if type(mpi_ranks) is not int or mpi_ranks < 1:
        raise ValueError("mpi_ranks must be a positive integer.")
    if kokkos and entry["backend"] == "pjrt":
        raise ValueError("PJRT requires pair_style curator/pjrt without Kokkos.")
    if mpi_ranks > 1 and not runtime["mpi"]:
        raise ValueError("This model executor supports one MPI rank.")
    if mpi_ranks > 1 and kokkos and runtime.get("mpi_host_only"):
        raise ValueError("This ML-IAP deployment supports MPI with the host brick communicator only.")
    if kokkos is False and (entry["backend"] == "native_cuda" or runtime.get("kokkos_required")
                            or (mpi_ranks > 1 and runtime.get("mpi_requires_kokkos_halo"))):
        raise ValueError("This model executor requires Kokkos.")
    missing = set(required_outputs) - set(capabilities["outputs"])
    if missing:
        raise ValueError(f"Model does not provide required LAMMPS outputs: {sorted(missing)}")
