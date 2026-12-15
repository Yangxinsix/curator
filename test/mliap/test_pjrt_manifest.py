"""Compare the Python and native readers without loading a PJRT plugin.

Set LAMMPS_SRC to a LAMMPS checkout to include the C++ reader. Only its
source headers, a C++17 compiler and OpenSSL are needed for the CPU checks.
"""

import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess

import pytest

from curator.simulate.lammps_package import SCHEMA, VERSION, read_manifest, validate_capabilities


_LIMIT = 2**31 - 1
_NEIGHMASK = 2**29 - 1
_MISSING = object()


@pytest.fixture(scope="module")
def native_reader(tmp_path_factory):
    # Keep the Python contract tests active in jobs without LAMMPS headers.
    source = os.getenv("LAMMPS_SRC")
    if not source:
        return None
    include = Path(source) / "src"
    compiler = shutil.which("c++")
    assert compiler and (include / "json.h").is_file(), "Check LAMMPS_SRC and the C++17 compiler"
    interface = Path(__file__).resolve().parents[2] / "interface"
    binary = tmp_path_factory.mktemp("manifest") / "reader"
    probe = """
    #include "curator_model_manifest.h"
    #include <iostream>
    int main(int, char **argv) {
      try {
        const std::string style(argv[2]);
        const auto model = style == "curator" ? curator::read_manifest(argv[1], false, false)
          : curator::read_manifest(argv[1], style == "kokkos", false, true);
        std::cout << model.backend << " " << model.dtype << " " << model.max_atoms << " "
                  << model.max_edges << " " << model.species.front() << " " << model.model_species.front();
      } catch (const std::exception &failure) {
        std::cerr << failure.what();
        return 1;
      }
    }
    """
    build = subprocess.run(
        [compiler, "-std=c++17", "-I", interface, "-I", include, interface / "curator_model_manifest.cpp",
         "-x", "c++", "-", "-lcrypto", "-o", binary],
        input=probe, capture_output=True, text=True,
    )
    assert build.returncode == 0, build.stderr
    return binary


@pytest.fixture
def package(tmp_path):
    payload = tmp_path / "model.mlirbc"
    payload.write_bytes(b"fixture for manifest parsing only")
    return dict(
        schema=SCHEMA, version=VERSION, backend="pjrt", dtype="float32", cutoff=4.5, units="metal",
        species=["O", "H"], model_species=["H", "O"],
        capabilities=dict(outputs=["energy", "atomic_energy", "forces", "virial", "atomic_virial"]),
        payload=dict(format="stablehlo", path=payload.name, sha256=hashlib.sha256(payload.read_bytes()).hexdigest()),
        runtime=dict(pjrt_abi=1, platform="cuda", max_atoms=32, max_edges=1024, mpi=False, kokkos_required=False,
                     python_required=False, libtorch_required=False, required_lammps_packages=["CURATOR"]),
    )


def _probe(reader, path, style, *, valid):
    result = subprocess.run([reader, path, style], text=True, capture_output=True)
    assert result.returncode == (0 if valid else 1), result.stderr or result.stdout
    return result.stdout if valid else result.stderr


def _reject(native_reader, tmp_path, package):
    path = tmp_path / "model.json"
    path.write_text(json.dumps(package))
    with pytest.raises(ValueError):
        read_manifest(path)
    if native_reader:
        _probe(native_reader, path, "pjrt" if package["backend"] == "pjrt" else "curator", valid=False)


@pytest.mark.parametrize("dtype,n,m", [
    ("float32", 32, 1024), ("float64", _NEIGHMASK, 1), ("float32", 1, (_LIMIT - 1) // 3),
])
def test_capacity_and_precision(native_reader, tmp_path, package, dtype, n, m):
    package["dtype"] = dtype
    package["runtime"].update(max_atoms=n, max_edges=m)
    path = tmp_path / "model.json"
    path.write_text(json.dumps(package))
    assert read_manifest(path) == package
    with pytest.raises(ValueError, match="Kokkos"):
        validate_capabilities(package, kokkos=True)
    if native_reader:
        assert _probe(native_reader, path, "pjrt", valid=True) == f"pjrt {dtype} {n} {m} O H"


def test_mpi_program_is_distinct_and_validated_by_both_readers(native_reader, tmp_path, package):
    path = tmp_path / "model.json"
    halo = tmp_path / "halo.mlirbc"
    halo.write_bytes(b"fixture for the distributed executable")
    package["runtime"].update(mpi=True, mpi_ghost_semantics="owned_energy_ghost_reverse")
    _reject(native_reader, tmp_path, package)
    package["halo_payload"] = dict(format="stablehlo", path=halo.name, max_width=128,
                                   sha256=hashlib.sha256(halo.read_bytes()).hexdigest())
    path.write_text(json.dumps(package))
    validate_capabilities(read_manifest(path), mpi_ranks=2, kokkos=False)
    if native_reader:
        _probe(native_reader, path, "pjrt", valid=True)
    for width in (-1, 1.5, True, 2**30 // 32):
        package["halo_payload"]["max_width"] = width
        _reject(native_reader, tmp_path, package)
    package["halo_payload"]["max_width"] = 128
    halo.write_bytes(b"corrupt")
    _reject(native_reader, tmp_path, package)
    halo.unlink()
    halo.symlink_to(package["payload"]["path"])
    package["halo_payload"]["sha256"] = package["payload"]["sha256"]
    _reject(native_reader, tmp_path, package)


def test_native_pair_styles_cannot_dispatch_each_others_payload(native_reader, tmp_path, package):
    if native_reader is None:
        pytest.skip("Set LAMMPS_SRC to check the native pair style dispatch")
    path = tmp_path / "model.json"
    path.write_text(json.dumps(package))
    assert "pair_style curator/pjrt" in _probe(native_reader, path, "curator", valid=False)
    assert "Kokkos" in _probe(native_reader, path, "kokkos", valid=False)

    (tmp_path / "model.mlirbc").rename(tmp_path / "model.npz")
    package.update(backend="jax", runtime={"mpi": False})
    package.pop("dtype")
    package["payload"].update(path="model.npz", format="npz")
    path.write_text(json.dumps(package))
    assert _probe(native_reader, path, "curator", valid=True) == "jax float32 0 0 O H"
    assert "pair_style curator/pjrt" in _probe(native_reader, path, "pjrt", valid=False)


@pytest.mark.parametrize("n,m", [
    (0, 1), (-1, 1), (True, 1), (2, 3.0), (3, "4"), (2**32 + 1, 1), (1, 2**64 - 1),
    (_NEIGHMASK + 1, 1),  # LAMMPS reserves three bits in its neighbor indices.
    (1, _LIMIT // 2),  # Both packed tensors overflow.
    (2, (_LIMIT - 1) // 3),  # Only the output N + 3M overflows.
])
def test_invalid_capacity(native_reader, tmp_path, package, n, m):
    package["runtime"].update(max_atoms=n, max_edges=m)
    _reject(native_reader, tmp_path, package)


@pytest.mark.parametrize("field,value", [
    ("backend", []), ("dtype", _MISSING), ("dtype", "float16"), ("ensemble_size", 2), ("head", 0),
    ("payload.format", "npz"), ("payload.sha256", "0" * 64), ("runtime.platform", "cpu"),
    ("runtime.pjrt_abi", True), ("runtime.pjrt_abi", 1.0), ("runtime.pjrt_abi", 2),
    ("runtime.max_atoms", _MISSING), ("runtime.max_edges", _MISSING),
    ("runtime.python_required", _MISSING), ("runtime.libtorch_required", True),
    ("runtime.kokkos_required", 0), ("runtime.mpi", True), ("runtime.mpi_host_only", True),
    ("runtime.mpi_requires_kokkos_halo", True), ("runtime.uncertainty_bridge_required", True),
    ("runtime.required_lammps_packages", ["CURATOR", "PYTHON"]), ("runtime.newton", "off"),
    ("capabilities.charges", True), ("capabilities.force_closure", False),
    ("capabilities.uncertainty", "ensemble"), ("capabilities.scalar_uncertainty", ["energy"]),
    ("capabilities.per_atom_uncertainty", ["forces"]), ("capabilities.outputs", ["energy", "forces", "sd"]),
])
def test_invalid_abi_or_capabilities(native_reader, tmp_path, package, field, value):
    section, _, name = field.rpartition(".")
    target = package.get(section, package)
    if value is _MISSING:
        target.pop(name)
    else:
        target[name] = value
    _reject(native_reader, tmp_path, package)


@pytest.mark.parametrize("backend,link,target", [
    ("pjrt", "link.MLIRBC", "model.mlirbc"), ("pjrt", "link.mlirbc", "model.pt"),
    ("mliap", "link.MLIRBC", "model.pt"), ("mliap", "link.pt", "model.mlirbc"),
])
def test_suffix_before_and_after_symlink_resolution(native_reader, tmp_path, package, backend, link, target):
    if backend != "pjrt":
        package.update(backend=backend, runtime={"mpi": False})
        package["payload"]["format"] = "python"
    (tmp_path / "model.mlirbc").rename(tmp_path / target)
    (tmp_path / link).symlink_to(target)
    package["payload"]["path"] = link
    _reject(native_reader, tmp_path, package)


@pytest.mark.parametrize("field", ["max_atoms", "max_edges", "pjrt_abi"])
def test_pjrt_only_fields(native_reader, tmp_path, package, field):
    (tmp_path / "model.mlirbc").rename(tmp_path / "model.npz")
    package["payload"].update(format="npz", path="model.npz")
    package.update(backend="jax", runtime={"mpi": False, field: 1})
    _reject(native_reader, tmp_path, package)
