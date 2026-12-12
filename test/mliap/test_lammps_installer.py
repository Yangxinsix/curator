"""Exercise the manual and Spack entry points without building LAMMPS."""
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tarfile

import pytest


INTERFACE = Path(__file__).resolve().parents[2] / "interface"
MANIFEST = json.loads((INTERFACE / "sources.json").read_text())
TOOLS = ("bash", "patch", "diff")
pytestmark = pytest.mark.skipif(not all(shutil.which(name) for name in TOOLS), reason="Requires bash, patch and diff")


def _write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


@pytest.fixture
def trees(tmp_path, monkeypatch):
    monkeypatch.setenv("PYTHON_EXE", sys.executable)
    root, target = tmp_path / "curator", tmp_path / "lammps"
    _write(target / "src/version.h", '#define LAMMPS_VERSION "22 Jul 2025"\n#define LAMMPS_UPDATE "Update 3"\n')
    _write(target / "src/pair.h", "// upstream\n")
    _write(target / "cmake/CMakeLists.txt", "set(STANDARD_PACKAGES\n  ML-IAP\n)\n"
           "GenerateStyleHeaders(${LAMMPS_STYLE_HEADERS_DIR})\n")
    _write(root / "interface/sources.json", json.dumps(MANIFEST))
    for entry in MANIFEST["files"]:
        _write(root / entry["source"], "// " + entry["source"])
    patch = ""
    for name in ("src/comm_brick.cpp", "src/KOKKOS/mliap_data_kokkos.cpp"):
        _write(target / name, "original\n")
        patch += f"--- a/{name}\n+++ b/{name}\n@@ -1 +1 @@\n-original\n+modified\n"
    _write(root / MANIFEST["patches"][0], patch)
    return root, target


def _install(root, target, *options, check=True):
    return subprocess.run(
        ["bash", INTERFACE / "patch_lammps.sh", *options, "--curator-root", root, target],
        check=check, capture_output=True, text=True,
    )


def test_cmake_sources_match_manifest():
    destinations = [entry["destination"] for entry in MANIFEST["files"]]
    assert len(destinations) == len(set(destinations))
    cmake = (INTERFACE / "cmake/Curator.cmake").read_text()
    references = set(re.findall(r"CURATOR/[^\s)]+\.(?:cpp|h)\b", cmake))
    assert {"src/" + path for path in references} <= set(destinations)
    native = {name for name in destinations if "/native/" in name and name.endswith(".cpp")}
    assert native == {"src/" + path for path in references if path.endswith(".cpp")}
    assert "target_link_libraries(lammps PRIVATE OpenSSL::Crypto)" in cmake


def test_install_is_repeatable_and_supports_symlinks(trees):
    root, target = trees
    for options in ([], ["-e"], ["-e"], []):
        _install(root, target, *options)
        for item in MANIFEST["files"]:
            dest = target / item["destination"]
            assert dest.is_symlink() == bool(options)
            assert dest.read_bytes() == (root / item["source"]).read_bytes()
        assert (target / "src/comm_brick.cpp").read_text() == "modified\n"
        cmake = (target / "cmake/CMakeLists.txt").read_text()
        assert cmake.count("  CURATOR\n") == cmake.count("include(Packages/Curator)") == 1
        assert cmake.index("include(Packages/Curator)") < cmake.index("GenerateStyleHeaders")


@pytest.mark.parametrize("conflict", ["partial", "version", "missing", "legacy"])
def test_preflight_rejects_inconsistent_tree_before_writes(trees, conflict):
    root, target = trees
    cmake = target / "cmake/CMakeLists.txt"
    if conflict == "partial":
        _write(target / "src/comm_brick.cpp", "modified\n")
    elif conflict == "version":
        _write(target / "src/version.h", "#define LAMMPS_VERSION 0\n")
    elif conflict == "missing":
        (root / MANIFEST["files"][0]["source"]).unlink()
    else:
        cmake.write_text("set(CURATOR_SOURCES)\n" + cmake.read_text())
    original = cmake.read_bytes()
    assert _install(root, target, check=False).returncode != 0
    assert cmake.read_bytes() == original
    assert not (target / "src/CURATOR").exists()
    assert (target / "src/KOKKOS/mliap_data_kokkos.cpp").read_text() == "original\n"


def test_spack_patch_matches_manual_install(trees, tmp_path):
    root, target = trees
    archive, spack = tmp_path / "source.tar", tmp_path / "spack"
    with tarfile.open(archive, "w") as tar:
        tar.add(target, arcname="lammps")
    expected = tmp_path / "expected"
    shutil.copytree(target, expected)
    _install(root, expected)
    recipe = spack / "package.py"
    _write(recipe, 'patch("test.patch", sha256="' + "0" * 64 + '")\n')
    subprocess.run([
        "bash", INTERFACE / "spack/rebuild_curator_pytorch_patch.sh",
        "--python-exe", sys.executable, "--lammps-tarball", archive, "--spack-package-dir", spack,
        "--curator-root", root, "--patch-name", "test.patch",
    ], check=True)
    patch = spack / "test.patch"
    assert hashlib.sha256(patch.read_bytes()).hexdigest() in recipe.read_text()
    subprocess.run(["patch", "--batch", "-p1", "-i", patch], cwd=target, check=True)
    for source in expected.rglob("*"):
        if source.is_file():
            assert (target / source.relative_to(expected)).read_bytes() == source.read_bytes()
