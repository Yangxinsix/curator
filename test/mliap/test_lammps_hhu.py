"""Test HPC launch choices with shell stand-ins. Never open a CUDA device."""
import os
from pathlib import Path
import re
import shutil
import subprocess

import pytest


ROOT = Path(__file__).resolve().parents[2]
PROFILES = ROOT / "interface/cmake/profiles"
MODULES = ROOT / "interface/modulefiles"
pytestmark = pytest.mark.skipif(not shutil.which("bash"), reason="Requires bash")


def _executable(file, body):
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_text("#!/usr/bin/env bash\nset -eu\n" + body + "\n")
    file.chmod(0o755)


@pytest.fixture()
def site(tmp_path):
    root = tmp_path / "cluster build"
    runtime = tmp_path / "native"
    (runtime / "runtime-site/torch/lib").mkdir(parents=True)
    (root / "cpu-env/lib/python3.11/site-packages/torch/lib").mkdir(parents=True)
    probe = 'printf "arg=%s\\n" "$@"\nenv'
    for profile in ("cpu", "cuda-sm80", "cuda-sm86"):
        build = root / "build" / profile
        _executable(build / "lmp", probe)
        (build / "liblammps.so").touch()
    _executable(runtime / "bin/python", probe)
    _executable(tmp_path / "bin/apptainer", probe)
    _executable(tmp_path / "bin/singularity", probe)
    _executable(tmp_path / "bin/getconf", 'echo "glibc ${VERSION:-2.34}"')
    _executable(tmp_path / "bin/nvidia-smi", '[[ $1 == --id=3 ]] && echo "${CAP:-8.6}"')
    return {
        "HOME": str(tmp_path), "PATH": f"{tmp_path}/bin:{os.environ['PATH']}",
        "CURATOR_LAMMPS_ROOT": str(root), "CURATOR_NATIVE_ROOT": str(runtime),
        "CUDA_VISIBLE_DEVICES": "3", "SLURM_CPUS_PER_TASK": "2", "PMIX_RANK": "4",
    }


def _run(site, script, *args, check=True):
    return subprocess.run(
        ["bash", ROOT / "scripts" / script, *args], env=site, text=True, capture_output=True, check=check,
    )


def test_container_preserves_mask_bootstrap_and_runtime_settings(site):
    site.update(CURATOR_CUDA_MEMORY_FRACTION="0.4", CURATOR_DESC_NEIGHBORS="exact", CURATOR_PAINN_FUSED="1",
                CURATOR_PAINN_COMPILE="1", CURATOR_PRESSURE_TIMING="1", JAX_PLATFORMS="cuda", XLA_CLIENT_MEM_FRACTION="0.3",
                XLA_PYTHON_CLIENT_PREALLOCATE="false", XLA_PYTHON_CLIENT_ALLOCATOR="bfc",
                CUPY_GPU_MEMORY_LIMIT="512000000")
    out = _run(site, "lammps_hhu.sh", "-in", "input with spaces").stdout
    flags = [line[4:] for line in out.splitlines() if line.startswith("arg=")]
    assert "--cleanenv" in flags and "--nv" in flags
    assert flags[-2:] == ["-in", "input with spaces"]
    assert site["CURATOR_LAMMPS_ROOT"] + "/build/cuda-sm86/lmp" in flags
    assert flags[flags.index("-k"):flags.index("-in")] == [
        "-k", "on", "g", "1", "-sf", "kk", "-pk", "kokkos", "newton", "on", "neigh", "half", "gpu/aware", "off",
    ]
    for key in ("CUDA_VISIBLE_DEVICES", "PMIX_RANK", "SLURM_CPUS_PER_TASK", "CURATOR_CUDA_MEMORY_FRACTION",
                "CURATOR_DESC_NEIGHBORS", "CURATOR_PAINN_FUSED", "CURATOR_PAINN_COMPILE", "CURATOR_PRESSURE_TIMING",
                "JAX_PLATFORMS", "XLA_CLIENT_MEM_FRACTION", "XLA_PYTHON_CLIENT_PREALLOCATE",
                "XLA_PYTHON_CLIENT_ALLOCATOR", "CUPY_GPU_MEMORY_LIMIT"):
        assert f"SINGULARITYENV_{key}={site[key]}\n" in out
    site.update(CAP="8.0", CURATOR_CONTAINER_RUNTIME="apptainer")
    out = _run(site, "lammps_hhu.sh", "-k", "on", "g", "2", "-sf", "kk").stdout
    assert out.count("arg=-k\n") == 1 and "/build/cuda-sm80/lmp\n" in out
    assert "APPTAINERENV_CUDA_VISIBLE_DEVICES=3\n" in out


def test_cpu_mask_abi_and_native_python(site):
    site.update(CUDA_VISIBLE_DEVICES="")
    out = _run(site, "lammps_hhu.sh", "-in", "in.lmp").stdout
    assert "arg=--nv\n" not in out and "/build/cpu/lmp\n" in out
    assert "SINGULARITYENV_CUDA_VISIBLE_DEVICES=\n" in out
    assert "SINGULARITYENV_CURATOR_FORCE_CPU=1\n" in out
    out = _run(site, "lammps_hhu_native.sh", "--python", "workflow.py").stdout
    assert "arg=workflow.py\n" in out and "arg=--python\n" not in out
    assert f"PYTHONHOME={site['CURATOR_NATIVE_ROOT']}\n" in out
    assert f"PYTHONPATH={site['CURATOR_LAMMPS_ROOT']}/cpu-env/lib/python3.11/site-packages:" in out
    assert "OMP_NUM_THREADS=2\n" in out and "CURATOR_FORCE_CPU=1\n" in out
    site.update(VERSION="2.17")
    failure = _run(site, "lammps_hhu_native.sh", check=False)
    assert failure.returncode == 2 and "glibc >= 2.34" in failure.stderr


def test_unrecognized_gpu_requires_explicit_profile(site):
    site.update(CAP="9.0")
    result = _run(site, "lammps_hhu.sh", check=False)
    assert result.returncode == 2 and "CURATOR_LAMMPS_PROFILE" in result.stderr
    site.update(CURATOR_LAMMPS_PROFILE="cpu")
    assert "/build/cpu/lmp\n" in _run(site, "lammps_hhu.sh").stdout


def test_build_forwards_custom_prefixes_and_checks_installer(site):
    root = site["CURATOR_LAMMPS_ROOT"]
    site.update(CURATOR_MPI_PREFIX="/opt/mpi", CURATOR_PLUMED_PREFIX="/opt/plumed")
    out = _run(site, "build_lammps_hhu.sh", "cuda-sm80", root).stdout
    assert "arg=--nv\n" not in out and "arg=--inside\n" in out
    assert "SINGULARITYENV_CURATOR_BUILD_JOBS=2\n" in out
    assert "SINGULARITYENV_CURATOR_MPI_PREFIX=/opt/mpi\n" in out
    assert "SINGULARITYENV_CURATOR_PLUMED_PREFIX=/opt/plumed\n" in out
    failure = _run(site, "build_lammps_hhu.sh", "cpu", root, "--inside", check=False)
    assert failure.returncode and "install_lammps.py" in failure.stderr


def test_cuda_build_keeps_driver_stub_in_build_tree(site, tmp_path):
    root = Path(site["CURATOR_LAMMPS_ROOT"])
    source = root / "lammps-source/cmake/Modules/Packages/Curator.cmake"
    source.parent.mkdir(parents=True)
    source.touch()
    cuda = tmp_path / "cuda"
    stub = cuda / "lib/stubs/libcuda.so"
    stub.parent.mkdir(parents=True)
    stub.touch()
    _executable(tmp_path / "bin/python", 'if [[ $1 == -c ]]; then echo /torch; else cat > /dev/null; fi')
    _executable(tmp_path / "bin/cmake", 'printf "cmake=%s\\n" "$@"')
    site.update(CURATOR_CUDA_ROOT=str(cuda), CURATOR_BUILD_PYTHON=str(tmp_path / "bin/python"),
                CURATOR_MPI_PREFIX="/mpi", CURATOR_PLUMED_PREFIX="/plumed")
    out = _run(site, "build_lammps_hhu.sh", "cuda-sm86", root, "--inside").stdout
    assert "cmake=BUILD_MPI=ON" in out and "cmake=PKG_PLUMED=ON" in out
    assert "cmake=MPI_CXX_COMPILER=/mpi/bin/mpicxx" in out
    assert "cmake=CMAKE_CUDA_COMPILER=" + str(cuda / "bin/nvcc") in out
    assert (root / "build/cuda-sm86/stubs/libcuda.so.1").resolve() == stub
    assert not (stub.parent / "libcuda.so.1").exists()


@pytest.mark.skipif(not shutil.which("cmake"), reason="Requires CMake")
@pytest.mark.parametrize("profile", ["cpu", "cuda-sm80", "cuda-sm86"])
def test_profiles_are_overridable_and_select_matching_architecture(tmp_path, profile):
    (tmp_path / "CMakeLists.txt").write_text("cmake_minimum_required(VERSION 3.16)\nproject(Test NONE)\noption(BUILD_MPI test OFF)\n")
    subprocess.run([
        "cmake", "-C", PROFILES / f"{profile}.cmake", "-D", "BUILD_MPI=ON",
        "-S", tmp_path, "-B", tmp_path / "build",
    ], check=True)
    cache = (tmp_path / "build/CMakeCache.txt").read_text()
    for key in ("BUILD_MPI", "PKG_ML-IAP", "PKG_ML-SNAP", "PKG_CURATOR", "MLIAP_ENABLE_PYTHON"):
        assert f"{key}:BOOL=ON\n" in cache
    enabled = "OFF" if profile == "cpu" else "ON"
    for key in ("PKG_KOKKOS", "CURATOR_NATIVE_CUDA"):
        assert f"{key}:BOOL={enabled}\n" in cache
    if profile != "cpu":
        arch = profile[-2:]
        assert f"Kokkos_ARCH_AMPERE{arch}:BOOL=ON\n" in cache
        assert f"CMAKE_CUDA_ARCHITECTURES:STRING={arch}\n" in cache
        assert f"TORCH_CUDA_ARCH_LIST:STRING=8.{arch[-1]}\n" in cache


@pytest.mark.skipif(not shutil.which("modulecmd"), reason="Requires Environment Modules")
def test_native_modules_restore_prior_environment(site):
    version = subprocess.run(["modulecmd", "bash", "--version"], capture_output=True, text=True)
    match = re.search(r"Modules Release (\d+)\.(\d+)", version.stdout + version.stderr)
    if not match or tuple(map(int, match.groups())) < (5, 1):
        pytest.skip("Requires Environment Modules 5.1 or newer")
    site.update(MODULEPATH=str(MODULES), PYTHONPATH="old:python", LD_LIBRARY_PATH="old:libs")
    subprocess.run(["bash", "-ec", """
      prior_path=$PATH
      for profile in cpu sm80 sm86; do
        eval "$(modulecmd bash load lammps/curator-unified-$profile)"
        expected=cuda-$profile
        if [[ $profile == cpu ]]; then expected=cpu; [[ $CUDA_VISIBLE_DEVICES == "" ]]; fi
        [[ $CURATOR_LAMMPS_PROFILE == "$expected" ]]
        [[ $(command -v lmp) == "$CURATOR_LAMMPS_ROOT/build/$expected/lmp" ]]
        eval "$(modulecmd bash unload lammps/curator-unified-$profile)"
        [[ $PYTHONPATH == old:python && $LD_LIBRARY_PATH == old:libs && $PATH == "$prior_path" ]]
        [[ $CUDA_VISIBLE_DEVICES == 3 && ! -v CURATOR_LAMMPS_PROFILE && ! -v PYTHONHOME ]]
      done
    """], env=site, check=True)
