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
    name = "src/KOKKOS/fix_nh_kokkos.cpp"
    _write(target / name, "upstream\n")
    _write(root / MANIFEST["optional_patches"]["kokkos_lightweight"],
           f"--- a/{name}\n+++ b/{name}\n@@ -1 +1 @@\n-upstream\n+hinted\n")
    # Lifetime and force patches touch separate hunks of the same Kokkos
    # translation unit. Upgrade, reinstall and Spack generation must all work.
    host = "src/ML-IAP/mliap_unified.cpp"
    kokkos = "src/KOKKOS/mliap_unified_kokkos.cpp"
    _write(target / host, "borrowed\n")
    _write(target / kokkos, "borrowed\nupstream\n")
    _write(root / MANIFEST["patches"][1],
           f"--- a/{kokkos}\n+++ b/{kokkos}\n@@ -2 +2 @@\n-upstream\n+fp32\n")
    _write(root / MANIFEST["patches"][2], "".join(
        f"--- a/{name}\n+++ b/{name}\n@@ -1 +1 @@\n-borrowed\n+owned\n" for name in (host, kokkos)
    ))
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
    # Other translation units may also have per-file compile definitions.
    # Check which sources are actually added to the native target.
    native_block = cmake.split("target_sources(lammps PRIVATE", 1)[1].split(")", 1)[0]
    assert native == {"src/" + path for path in re.findall(r"CURATOR/[^\s)]+\.cpp\b", native_block)}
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
        assert (target / "src/ML-IAP/mliap_unified.cpp").read_text() == "owned\n"
        assert (target / "src/KOKKOS/mliap_unified_kokkos.cpp").read_text() == "owned\nfp32\n"
        cmake = (target / "cmake/CMakeLists.txt").read_text()
        assert cmake.count("  CURATOR\n") == cmake.count("include(Packages/Curator)") == 1
        assert cmake.index("include(Packages/Curator)") < cmake.index("GenerateStyleHeaders")


def test_incremental_install_refreshes_only_changed_files(trees):
    root, target = trees
    _install(root, target)
    entry = next(e for e in MANIFEST["files"] if e["source"].endswith("/curator_cdesc.cpp"))
    source, installed = root / entry["source"], target / entry["destination"]
    # Simulate a checkout older than the compiled objects, even with equal
    # source and installed file sizes and timestamps.
    source.write_bytes(b"x" * installed.stat().st_size)
    for path in (source, installed):
        os.utime(path, (10, 10))
    _install(root, target)
    assert installed.read_bytes() == source.read_bytes()
    assert installed.stat().st_mtime > 10
    os.utime(installed, (20, 20))
    _install(root, target)
    assert installed.stat().st_mtime == 20


def test_upgrade_refreshes_both_unified_loaders(trees):
    root, target = trees
    _install(root, target)
    # CMake invokes Cython on these exact paths. A stale loader would pass a
    # JAX archive to pickle even after the C++ manifest accepted it.
    locations = {
        "mliap_unified_couple.pyx": "ML-IAP",
        "mliap_unified_couple_kokkos.pyx": "KOKKOS",
    }
    for name in locations:
        shutil.copyfile(INTERFACE / "ML-IAP" / name, root / "interface/ML-IAP" / name)
    _install(root, target)
    for name, package in locations.items():
        installed = target / "src" / package / name
        assert installed.read_bytes() == (INTERFACE / "ML-IAP" / name).read_bytes()
        assert "from curator.backends.jax.lammps import load_unified" in installed.read_text()


def test_upgrade_installs_only_new_kokkos_bridge(trees):
    root, target = trees
    _install(root, target)
    bridge = target / "src/KOKKOS/mliap_unified_kokkos.cpp"
    _write(bridge, "owned\nupstream\n")
    _install(root, target)
    assert bridge.read_text() == "owned\nfp32\n"


def test_lifetime_upgrade_preserves_existing_fp32_patch(trees):
    root, target = trees
    host = target / "src/ML-IAP/mliap_unified.cpp"
    kokkos = target / "src/KOKKOS/mliap_unified_kokkos.cpp"
    _write(kokkos, "borrowed\nfp32\n")
    for _ in range(2):
        _install(root, target)
        assert host.read_text() == "owned\n"
        assert kokkos.read_text() == "owned\nfp32\n"


@pytest.mark.parametrize("conflict", ["removed", "moved", "already_installed"])
def test_conflicting_hunks_do_not_modify_the_target(trees, conflict):
    root, target = trees
    name = "src/KOKKOS/mliap_unified_kokkos.cpp"
    # Both dry runs pass. When the first patch moves the line (as the real
    # FP32 patch moves update_pair_forces), even --fuzz=0 accepts an offset.
    # Only a reverse check on the result detects damage to the first patch.
    if conflict != "removed":
        _write(root / MANIFEST["patches"][1],
               f"--- a/{name}\n+++ b/{name}\n@@ -2 +2,2 @@\n-upstream\n+fp32\n+upstream\n")
        if conflict == "already_installed":
            _write(target / name, "borrowed\nfp32\nupstream\n")
    _write(root / MANIFEST["patches"][2],
           f"--- a/{name}\n+++ b/{name}\n@@ -2 +2 @@\n-upstream\n+collision\n")
    before = {p: p.read_bytes() for p in target.rglob("*") if p.is_file()}
    assert _install(root, target, check=False).returncode
    assert {p: p.read_bytes() for p in target.rglob("*") if p.is_file()} == before


@pytest.mark.parametrize("conflict", ["partial", "version", "missing", "legacy", "bridge", "lifetime"])
def test_preflight_rejects_inconsistent_tree_before_writes(trees, conflict):
    root, target = trees
    cmake = target / "cmake/CMakeLists.txt"
    if conflict == "partial":
        _write(target / "src/comm_brick.cpp", "modified\n")
    elif conflict == "bridge":
        _write(target / "src/KOKKOS/mliap_unified_kokkos.cpp", "borrowed\nincompatible\n")
    elif conflict == "lifetime":
        _write(target / "src/ML-IAP/mliap_unified.cpp", "owned\n")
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


def test_lightweight_patch_is_optional_idempotent_and_preflighted(trees):
    root, target = trees
    source = target / "src/KOKKOS/fix_nh_kokkos.cpp"
    source.write_text("incompatible\n")
    assert _install(root, target, "--kokkos-lightweight", check=False).returncode
    assert (target / "src/comm_brick.cpp").read_text() == "original\n"
    _install(root, target)
    assert source.read_text() == "incompatible\n"
    source.write_text("upstream\n")
    for _ in range(2):
        _install(root, target, "--kokkos-lightweight")
        assert source.read_text() == "hinted\n"


@pytest.mark.parametrize("options", [[], ["--kokkos-lightweight"]])
def test_spack_patch_matches_manual_install(trees, tmp_path, options):
    root, target = trees
    archive, spack = tmp_path / "source.tar", tmp_path / "spack"
    with tarfile.open(archive, "w") as tar:
        tar.add(target, arcname="lammps")
    expected = tmp_path / "expected"
    shutil.copytree(target, expected)
    _install(root, expected, *options)
    recipe = spack / "package.py"
    _write(recipe, 'patch("test.patch", sha256="' + "0" * 64 + '")\n')
    build = [
        "bash", INTERFACE / "spack/rebuild_curator_pytorch_patch.sh",
        "--python-exe", sys.executable, "--lammps-tarball", archive, "--spack-package-dir", spack,
        "--curator-root", root, "--patch-name", "test.patch", *options,
    ]
    subprocess.run(build, check=True)
    patch = spack / "test.patch"
    original = patch.read_bytes()
    assert hashlib.sha256(original).hexdigest() in recipe.read_text()
    # Both release archives and archives made from inside the source tree work.
    with tarfile.open(archive, "w") as tar:
        tar.add(target, arcname=".")
    subprocess.run(build, check=True)
    assert patch.read_bytes() == original
    subprocess.run(["patch", "--batch", "-p1", "-i", patch], cwd=target, check=True)
    for source in expected.rglob("*"):
        if source.is_file():
            assert (target / source.relative_to(expected)).read_bytes() == source.read_bytes()


def test_spack_rejects_a_patched_tarball_before_overwriting_outputs(trees, tmp_path):
    root, target = trees
    _install(root, target)
    archive = tmp_path / "installed.tar"
    with tarfile.open(archive, "w") as tar:
        tar.add(target, arcname="lammps")
    existing = tmp_path / "spack/curator_pytorch.patch"
    _write(existing, "existing patch\n")
    result = subprocess.run([
        sys.executable, INTERFACE / "build_patch.py", "--lammps-tarball", archive,
        "--spack-package-dir", existing.parent, "--curator-root", root,
    ], capture_output=True, text=True)
    assert result.returncode and "clean upstream tarball" in result.stderr
    assert existing.read_text() == "existing patch\n"


def test_sdist_installs_the_same_sources_as_a_checkout(tmp_path):
    pytest.importorskip("setuptools")
    repo = INTERFACE.parent
    source = tmp_path / "source"
    required = {entry["source"] for entry in MANIFEST["files"]}
    required.update(MANIFEST["patches"])
    required.update(MANIFEST["optional_patches"].values())
    required.update(f"interface/cmake/profiles/{name}.cmake" for name in ("common", "cpu", "cuda-sm80", "cuda-sm86"))
    required.update(f"interface/modulefiles/lammps/curator-unified-{name}" for name in ("cpu", "sm80", "sm86"))
    required.update({
        "interface/modulefiles/lammps/.curator-native.tcl", "docs/lammps/hhu-build.md",
        "scripts/build_lammps_hhu.sh", "scripts/lammps_hhu.sh", "scripts/lammps_hhu_common.sh",
        "scripts/lammps_hhu_native.sh",
        "interface/sources.json", "interface/build_patch.py", "interface/install_lammps.py",
        "interface/patch_lammps.sh", "interface/spack/rebuild_curator_pytorch_patch.sh",
    })
    for name in required | {"MANIFEST.in", "README.md", "setup.py", "setup.cfg", "pyproject.toml", "LICENSE"}:
        (source / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(repo / name, source / name)
    for name in ("local.yaml", "spack/package.py", "examples/model.pt", "ML-IAP/mliap_unified_couple.cpp"):
        _write(source / "interface" / name, "local files must stay out of the source release\n")

    revision = "ab" * 20
    subprocess.run(
        [sys.executable, "setup.py", "-q", "sdist"], cwd=source,
        env={**os.environ, "CURATOR_GIT_COMMIT": revision}, check=True,
    )
    with tarfile.open(next((source / "dist").glob("*.tar.gz"))) as archive:
        archive.extractall(tmp_path / "unpacked", filter="data")
    (unpacked,) = (tmp_path / "unpacked").iterdir()
    assert (unpacked / "curator" / "_revision.txt").read_text().strip() == revision
    shipped = {str(p.relative_to(unpacked)) for p in (unpacked / "interface").rglob("*") if p.is_file()}
    assert shipped == {p for p in required if p.startswith("interface/")}
    for name in required:
        assert (unpacked / name).read_bytes() == (repo / name).read_bytes()
    subprocess.run(
        [sys.executable, unpacked / "interface/build_patch.py", "--help"],
        cwd=tmp_path, env={**os.environ, "PYTHONSAFEPATH": "1", "PYTHONPATH": ""}, check=True,
    )
