"""Model-package portability and deployment contracts. No running LAMMPS required."""
import hashlib
import json

import pytest

from curator.simulate.lammps_package import (
    is_lammps_package, manifest_path, read_manifest, validate_capabilities,
)


@pytest.fixture
def package(tmp_path):
    def entry(backend, filename, format):
        (tmp_path / filename).write_bytes(b"payload")
        return dict(backend=backend, runtime={"mpi": False, "newton": "on"},
                    payload=dict(path=filename, format=format, sha256=hashlib.sha256(b"payload").hexdigest()))

    manifest = dict(schema="curator.lammps.model", version=1, species=["H", "O"], units="metal",
                    cutoff=4.5, capabilities={"outputs": ["energy", "forces", "virial"]},
                    **entry("native_cuda", "model.cdesc", "cdesc"),
                    fallback=entry("mliap", "reference.pt", "python"))
    manifest_path(tmp_path).write_text(json.dumps(manifest))
    return tmp_path


def test_package_selection_and_requirements(package):
    assert is_lammps_package(package) and is_lammps_package(package / "model.json")
    assert not is_lammps_package(package / "model.cdesc")
    info = read_manifest(package)
    validate_capabilities(info, species=["H", "O"], kokkos=True, required_outputs=["virial"])
    validate_capabilities(info, use_fallback=True, kokkos=False)
    with pytest.raises(ValueError, match="type order"):
        validate_capabilities(info, species=["O", "H"])
    with pytest.raises(ValueError, match="units metal"):
        validate_capabilities(info, units="real")
    with pytest.raises(ValueError, match="one MPI rank"):
        validate_capabilities(info, mpi_ranks=2, use_fallback=True)
    with pytest.raises(ValueError, match="Kokkos"):
        validate_capabilities(info, kokkos=False)
    with pytest.raises(ValueError, match="required LAMMPS outputs"):
        validate_capabilities(info, required_outputs=["atomic_charge"])


@pytest.mark.parametrize("filename", ["model.cdesc", "reference.pt"])
def test_package_checks_every_payload(package, filename):
    (package / filename).write_bytes(b"modified")
    with pytest.raises(ValueError, match="checksum"):
        read_manifest(package)
    read_manifest(package, verify=False)
    (package / filename).unlink()
    with pytest.raises(FileNotFoundError):
        read_manifest(package, verify=False)


@pytest.mark.parametrize("name", ["../escape", "/outside", r"C:\outside", r"..\outside", "symlink"])
def test_payload_stays_inside_package(package, name):
    info = read_manifest(package)
    info["fallback"]["payload"]["path"] = name
    (package / "symlink").symlink_to(package.parent / "outside")
    manifest_path(package).write_text(json.dumps(info))
    with pytest.raises(ValueError, match="stay inside"):
        read_manifest(package, verify=False)


@pytest.mark.parametrize("key,value", [
    ("version", True), ("version", 2), ("cutoff", 0), ("species", ["H", "H"]),
    ("species", ["Invalid"]), ("units", "real"), ("backend", "torchscript"), ("runtime", {"mpi": "no"}),
])
def test_package_rejects_invalid_manifest_fields(package, key, value):
    info = read_manifest(package)
    info[key] = value
    manifest_path(package).write_text(json.dumps(info))
    with pytest.raises(ValueError):
        read_manifest(package)
