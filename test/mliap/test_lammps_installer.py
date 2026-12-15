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
           "foreach(PKG ${STANDARD_PACKAGES})\nendforeach()\n"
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
    # Check the translation units selected explicitly, not per-file options.
    blocks = re.findall(r"target_sources\(lammps PRIVATE([^)]*)\)", cmake)
    compiled = {"src/" + p for block in blocks for p in re.findall(r"CURATOR/[^\s)]+\.cpp\b", block)}
    assert compiled == {entry["destination"] for entry in MANIFEST["files"]
                        if entry["module"] in {"native_cuda", "manifest", "pjrt"}
                        and entry["destination"].endswith(".cpp")}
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


def test_pjrt_only_install_skips_traditional_sources_and_patches(trees):
    root, target = trees
    for patch in MANIFEST["patches"]:
        (root / patch).unlink()
    expected = {
        "curator_model_manifest.cpp", "curator_model_manifest.h",
        "distributed/curator_devices.h", "distributed/curator_halo.h",
        "pjrt/curator_pjrt.cpp", "pjrt/curator_pjrt_halo.h", "pjrt/curator_pjrt_mpi.h",
        "pjrt/pjrt_c_api_gpu_extension.h",
        "pjrt/curator_pjrt.h", "pjrt/curator_pjrt_api.h", "pjrt/curator_pjrt_cuda.h",
        "pjrt/curator_pjrt_graph.h", "pjrt/pair_curator_pjrt.cpp", "pjrt/pair_curator_pjrt.h",
        "pjrt/pjrt_c_api.h", "pjrt/pjrt_c_api_stream_extension.h", "pjrt/LICENSE.openxla",
    }
    for entry in MANIFEST["files"]:
        if entry["module"] not in {"distributed", "manifest", "pjrt", "build"}:
            (root / entry["source"]).unlink()
    before = {file: file.read_bytes() for file in (target / "src").rglob("*") if file.is_file()}
    assert _install(root, target, "--pjrt-only", "--kokkos-lightweight", check=False).returncode
    assert not (target / "src/CURATOR").exists()
    for args in ([], ["-e"], []):
        result = _install(root, target, "--pjrt-only", *args)
        assert "-DPKG_CURATOR=ON -DCURATOR_PJRT_ONLY=ON" in result.stdout
        base = target / "src/CURATOR"
        assert {p.relative_to(base).as_posix() for p in base.rglob("*") if p.is_file()} == expected
        assert (target / "cmake/Modules/Packages/Curator.cmake").is_file()
        assert all(file.read_bytes() == data for file, data in before.items())


@pytest.fixture
def pjrt_cmake(trees):
    if not (shutil.which("cmake") and shutil.which("c++")):
        pytest.skip("Requires CMake and a C++ compiler")
    root, target = trees
    shutil.copyfile(INTERFACE / "cmake/Curator.cmake", root / "interface/cmake/Curator.cmake")
    _write(target / "cmake/Modules/FindOpenSSL.cmake", "add_library(OpenSSL::Crypto INTERFACE IMPORTED)\n")
    _write(target / "cmake/Modules/FindTorch.cmake", "add_library(Torch::Torch INTERFACE IMPORTED)\n")
    _write(target / "cmake/Modules/FindCUDAToolkit.cmake", "add_library(CUDA::cudart INTERFACE IMPORTED)\n")
    # Model upstream's package loop. The full install contains ordinary
    # styles, but a PJRT-only configure must never register or compile them.
    _write(target / "cmake/CMakeLists.txt", """cmake_minimum_required(VERSION 3.16)
project(CuratorStandalone LANGUAGES CXX)
include(GNUInstallDirs)
set(LAMMPS_SOURCE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../src")
list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/Modules")
add_library(lammps STATIC)
target_include_directories(lammps PRIVATE "${LAMMPS_SOURCE_DIR}")
if(PKG_ML-IAP)
  target_sources(lammps PRIVATE "${LAMMPS_SOURCE_DIR}/ML-IAP/pair_mliap.cpp")
endif()
function(AddStyleHeader filename kind)
  set_property(GLOBAL APPEND PROPERTY ${kind} "${filename}")
endfunction()
function(GenerateStyleHeaders)
  get_property(styles GLOBAL PROPERTY PAIR)
  get_target_property(files lammps SOURCES)
  file(WRITE "${CMAKE_BINARY_DIR}/selected" "${styles};${files}")
  get_target_property(libs lammps LINK_LIBRARIES)
  file(WRITE "${CMAKE_BINARY_DIR}/libraries" "${libs}")
  get_property(languages GLOBAL PROPERTY ENABLED_LANGUAGES)
  if("CUDA" IN_LIST languages)
    message(FATAL_ERROR "Only a host compiler should be required")
  endif()
endfunction()
set(STANDARD_PACKAGES
)
foreach(PKG ${STANDARD_PACKAGES})
  if(PKG STREQUAL "CURATOR" AND PKG_CURATOR)
    file(GLOB legacy "${LAMMPS_SOURCE_DIR}/CURATOR/*.cpp")
    target_sources(lammps PRIVATE ${legacy})
  endif()
endforeach()
GenerateStyleHeaders(${LAMMPS_STYLE_HEADERS_DIR})
""")
    _install(root, target, "-e")
    return root, target


def test_pjrt_only_configure_ignores_legacy_styles_in_full_tree(pjrt_cmake, tmp_path):
    root, target = pjrt_cmake
    build = tmp_path / "build"
    prefix = tmp_path / "install"
    subprocess.run([
        "cmake", "-S", target / "cmake", "-B", build, "-DPKG_CURATOR=ON", "-DCURATOR_PJRT_ONLY=ON",
        "-DCMAKE_DISABLE_FIND_PACKAGE_Torch=ON", "-DCMAKE_DISABLE_FIND_PACKAGE_CUDAToolkit=ON",
        f"-DCMAKE_INSTALL_PREFIX={prefix}",
    ], check=True)
    libraries = (build / "libraries").read_text().split(";")
    assert "CUDA::cudart" not in libraries and "Threads::Threads" not in libraries
    assert sorted(Path(s).name for s in (build / "selected").read_text().split(";")) == [
        "curator_model_manifest.cpp", "curator_pjrt.cpp", "pair_curator_pjrt.cpp", "pair_curator_pjrt.h",
    ]
    subprocess.run(["cmake", "--install", build], check=True)
    license_file = prefix / "share/licenses/curator/LICENSE.openxla"
    assert not license_file.is_symlink()
    assert license_file.read_bytes() == (root / "interface/pjrt/LICENSE.openxla").read_bytes()


@pytest.mark.parametrize("mode", ["CURATOR_PJRT_ONLY", "CURATOR_PJRT"])
def test_pjrt_cuda_requires_only_host_compiler_and_defines_runner_macro(pjrt_cmake, tmp_path, mode):
    root, target = pjrt_cmake
    build = tmp_path / "build"
    # Build tiny source stubs to verify both the presence and scope of the definition.
    for source in (root / "interface").rglob("*.cpp"):
        check = "ifndef" if source.name == "curator_pjrt.cpp" else "ifdef"
        _write(source, f"#{check} CURATOR_PJRT_CUDA\n#error Incorrect PJRT CUDA macro scope\n#endif\n")
    subprocess.run([
        "cmake", "-S", target / "cmake", "-B", build, "-DPKG_CURATOR=ON",
        f"-D{mode}=ON", "-DCURATOR_PJRT_CUDA=ON",
    ], check=True)
    assert "CUDA::cudart" in (build / "libraries").read_text().split(";")
    subprocess.run(["cmake", "--build", build], check=True)


def test_pjrt_cuda_cannot_be_enabled_without_pjrt(pjrt_cmake, tmp_path):
    _, target = pjrt_cmake
    result = subprocess.run([
        "cmake", "-S", target / "cmake", "-B", tmp_path / "build", "-DPKG_CURATOR=ON",
        "-DCURATOR_PJRT_CUDA=ON",
    ], capture_output=True, text=True)
    assert result.returncode and "CURATOR_PJRT_CUDA requires CURATOR_PJRT or CURATOR_PJRT_ONLY" in result.stderr


@pytest.mark.parametrize("mode", ["CURATOR_PJRT_ONLY", "CURATOR_PJRT"])
def test_curator_pairs_find_shared_device_header_without_halo(pjrt_cmake, tmp_path, mode):
    root, target = pjrt_cmake
    for pair in ("pair_curator.cpp", "pjrt/pair_curator_pjrt.cpp"):
        lines = (INTERFACE / pair).read_text().splitlines()
        device_include = next(line for line in lines if "curator_devices.h" in line)
        _write(root / "interface" / pair, device_include + "\n")
    build = tmp_path / "build"
    subprocess.run([
        "cmake", "-S", target / "cmake", "-B", build, "-DPKG_CURATOR=ON", f"-D{mode}=ON",
        "-DCMAKE_DISABLE_FIND_PACKAGE_CUDAToolkit=ON",
    ], check=True)
    subprocess.run(["cmake", "--build", build], check=True)


def test_mliap_can_include_shared_halo_without_curator_package(pjrt_cmake, tmp_path):
    root, target = pjrt_cmake
    build = tmp_path / "build"
    # Exercise the symlink layout. ML-IAP must find the shared header using
    # the upstream LAMMPS include path, even when PKG_CURATOR is disabled.
    pair = Path("ML-IAP/pair_mliap.cpp")
    halo_include = next(line for line in (INTERFACE / pair).read_text().splitlines() if "curator_halo.h" in line)
    _write(root / "interface" / pair, halo_include + "\n")
    subprocess.run([
        "cmake", "-S", target / "cmake", "-B", build, "-DPKG_CURATOR=OFF", "-DPKG_ML-IAP=ON",
        "-DCMAKE_DISABLE_FIND_PACKAGE_Torch=ON", "-DCMAKE_DISABLE_FIND_PACKAGE_CUDAToolkit=ON",
    ], check=True)
    subprocess.run(["cmake", "--build", build], check=True)


@pytest.mark.parametrize("mode", ["CURATOR_PJRT_ONLY", "CURATOR_PJRT"])
def test_pjrt_halo_scopes_ffi_headers_and_macro_to_pjrt(pjrt_cmake, tmp_path, mode):
    root, target = pjrt_cmake
    build, include = tmp_path / "build", tmp_path / "jax include"
    _write(include / "xla/ffi/api/ffi.h", "#define CURATOR_TEST_FFI 1\n")
    _write(include / "curator_test_marker.h", "")
    for source in (root / "interface").rglob("*.cpp"):
        if source.name in {"curator_pjrt.cpp", "pair_curator_pjrt.cpp"}:
            _write(source, """#include <xla/ffi/api/ffi.h>
#include "curator_halo.h"
#if !defined(CURATOR_PJRT_HALO) || !defined(CURATOR_PJRT_CUDA) || !defined(CURATOR_TEST_FFI)
#error Missing PJRT halo configuration
#endif
""")
        else:
            _write(source, """#if defined(CURATOR_PJRT_HALO) || __has_include(<curator_test_marker.h>)
#error PJRT halo options leaked into an unrelated translation unit
#endif
""")
    subprocess.run([
        "cmake", "-S", target / "cmake", "-B", build, "-DPKG_CURATOR=ON", f"-D{mode}=ON",
        "-DCURATOR_PJRT_CUDA=ON", "-DBUILD_MPI=ON", "-DCURATOR_PJRT_HALO=ON",
        f"-DCURATOR_XLA_INCLUDE_DIR={include}",
    ], check=True)
    assert "Threads::Threads" in (build / "libraries").read_text().split(";")
    subprocess.run(["cmake", "--build", build], check=True)


@pytest.mark.parametrize(("cuda", "mpi", "missing"), [
    ("OFF", "ON", "CURATOR_PJRT_CUDA"),
    ("ON", "OFF", "BUILD_MPI"),
    ("ON", "ON", "CURATOR_XLA_INCLUDE_DIR"),
])
def test_pjrt_halo_requires_cuda_mpi_and_xla_headers(pjrt_cmake, tmp_path, cuda, mpi, missing):
    _, target = pjrt_cmake
    result = subprocess.run([
        "cmake", "-S", target / "cmake", "-B", tmp_path / "build", "-DPKG_CURATOR=ON",
        "-DCURATOR_PJRT_ONLY=ON", "-DCURATOR_PJRT_HALO=ON", f"-DCURATOR_PJRT_CUDA={cuda}",
        f"-DBUILD_MPI={mpi}", f"-DCURATOR_XLA_INCLUDE_DIR={tmp_path}",
    ], capture_output=True, text=True)
    assert result.returncode and missing in result.stderr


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


@pytest.mark.parametrize("options", [[], ["--kokkos-lightweight"], ["--pjrt-only"]])
def test_spack_patch_matches_manual_install(trees, tmp_path, options):
    root, target = trees
    archive, spack = tmp_path / "source.tar", tmp_path / "spack"
    with tarfile.open(archive, "w") as tar:
        tar.add(target, arcname="lammps")
    expected = tmp_path / "expected"
    shutil.copytree(target, expected)
    _install(root, expected, *options)
    recipe = spack / "package.py"
    name = "curator_pjrt.patch" if "--pjrt-only" in options else "test.patch"
    _write(recipe, f'patch("{name}", sha256="' + "0" * 64 + '")\n')
    build = [
        "bash", INTERFACE / "spack/rebuild_curator_pytorch_patch.sh",
        "--python-exe", sys.executable, "--lammps-tarball", archive, "--spack-package-dir", spack,
        "--curator-root", root, *options,
    ]
    if "--pjrt-only" not in options:
        build.extend(["--patch-name", name])
    subprocess.run(build, check=True)
    patch = spack / name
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
        "interface/pjrt/README.md",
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
