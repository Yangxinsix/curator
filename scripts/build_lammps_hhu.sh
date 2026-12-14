#!/usr/bin/env bash
# Build against an already installed Curator LAMMPS tree, inside a SIF.
set -euo pipefail
here=$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")
source "$here/lammps_hhu_common.sh"
profile=${1:?usage: build_lammps_hhu.sh cpu|cuda-sm80|cuda-sm86 BUILD_ROOT [--inside]}
root=$(cd -- "${2:?missing build root}" && pwd -P)
check_profile
if [[ $# -eq 2 ]]; then
  prepare_container
  CURATOR_BUILD_JOBS=${CURATOR_BUILD_JOBS:-${SLURM_CPUS_PER_TASK:-4}}
  forward_env CURATOR_BUILD_JOBS CURATOR_MPI_PREFIX CURATOR_PLUMED_PREFIX CURATOR_PKGCONF_PREFIX \
    CURATOR_CUDA_ROOT CURATOR_BUILD_PYTHON
  exec "${container[@]}" "$image" bash "$root/curator/scripts/build_lammps_hhu.sh" "$profile" "$root" --inside
fi
if [[ $# -ne 3 || $3 != --inside ]]; then
  echo "The only optional argument is --inside." >&2; exit 2
fi
source_root="$root/lammps-source"
build="$root/build/$profile"
[[ -f "$source_root/cmake/Modules/Packages/Curator.cmake" ]] || {
  echo "Run interface/install_lammps.py on $source_root first." >&2; exit 1;
}
export PYTHONPATH="$root/python:$root/curator" PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python=/opt/conda/bin/python
if [[ $profile == cpu ]]; then python="$root/cpu-env/bin/python"; fi
python=${CURATOR_BUILD_PYTHON:-$python}
export PATH="$(dirname "$python"):$root/python/bin:$PATH"
torch_prefix=$("$python" -c 'import torch; print(torch.utils.cmake_prefix_path)')
prefixes="$torch_prefix;/opt/conda"
cmake_args=(-C "$root/curator/interface/cmake/profiles/$profile.cmake"
  -S "$source_root/cmake" -B "$build" -D "Python_EXECUTABLE=$python")
if [[ -f /opt/conda/lib/libblas.so && -f /opt/conda/lib/liblapack.so ]]; then
  cmake_args+=(-D BLAS_LIBRARIES=/opt/conda/lib/libblas.so
    -D LAPACK_LIBRARIES=/opt/conda/lib/liblapack.so)
fi
if [[ -n ${CURATOR_MPI_PREFIX:-} ]]; then
  export PATH="$CURATOR_MPI_PREFIX/bin:$PATH" OMPI_CC="${CC:-gcc}" OMPI_CXX="${CXX:-g++}"
  prefixes+=";$CURATOR_MPI_PREFIX"
  cmake_args+=(-D BUILD_MPI=ON -D "MPI_CXX_COMPILER=$CURATOR_MPI_PREFIX/bin/mpicxx")
else
  cmake_args+=(-D BUILD_MPI=OFF)
fi
if [[ -n ${CURATOR_PLUMED_PREFIX:-} ]]; then
  export PKG_CONFIG_PATH="$CURATOR_PLUMED_PREFIX/lib/pkgconfig${PKG_CONFIG_PATH:+:$PKG_CONFIG_PATH}"
  prefixes+=";$CURATOR_PLUMED_PREFIX"
  cmake_args+=(-D PKG_PLUMED=ON -D DOWNLOAD_PLUMED=OFF -D PLUMED_MODE=runtime)
  if [[ -n ${CURATOR_PKGCONF_PREFIX:-} ]]; then
    cmake_args+=(-D "PKG_CONFIG_EXECUTABLE=$CURATOR_PKGCONF_PREFIX/bin/pkg-config")
  fi
else
  cmake_args+=(-D PKG_PLUMED=OFF)
fi
if [[ $profile != cpu ]]; then
  cuda=${CURATOR_CUDA_ROOT:-$root/toolchain/cuda-12.8.1}
  lib="$cuda/lib"
  if [[ -d $cuda/lib64 ]]; then lib="$cuda/lib64"; fi
  export PATH="$cuda/bin:$PATH" CUDA_HOME="$cuda" CUDA_PATH="$cuda"
  export LD_LIBRARY_PATH="$lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
  export NVCC_WRAPPER_DEFAULT_COMPILER="${CXX:-g++}"
  cmake_args+=(-D "CMAKE_CXX_COMPILER=$source_root/lib/kokkos/bin/nvcc_wrapper"
    -D "CMAKE_CUDA_COMPILER=$cuda/bin/nvcc" -D "CUDAToolkit_ROOT=$cuda"
    -D "CUDA_TOOLKIT_ROOT_DIR=$cuda")
  if [[ -f $lib/libnvrtc.so.12 ]]; then
    cmake_args+=(-D "CUDA_nvrtc_LIBRARY=$lib/libnvrtc.so.12" -D "CUDA_NVRTC_LIB=$lib/libnvrtc.so.12")
  fi
  # A CPU build node may have no driver. Keep SDK stubs out of runtime paths.
  if [[ -f $lib/stubs/libcuda.so ]]; then
    mkdir -p "$build/stubs"
    if [[ ! -e $build/stubs/libcuda.so.1 ]]; then
      ln -s "$lib/stubs/libcuda.so" "$build/stubs/libcuda.so.1"
    fi
    cmake_args+=(-D "CMAKE_EXE_LINKER_FLAGS=-Wl,-rpath-link,$build/stubs")
  fi
fi
cmake "${cmake_args[@]}" -D "CMAKE_PREFIX_PATH=$prefixes"
cmake --build "$build" --target lmp --parallel "${CURATOR_BUILD_JOBS:-4}"
LD_LIBRARY_PATH="$build/stubs${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" "$build/lmp" -h > "$build/lammps-help.txt"
"$python" - "$build" "$profile" <<'PY'
import hashlib, json, pathlib, platform, sys, torch
root = pathlib.Path(sys.argv[1])
files = (root / 'lmp', root / 'liblammps.so')
manifest = dict(profile=sys.argv[2], python=sys.version, platform=platform.platform(),
                torch=torch.__version__, torch_cxx11_abi=torch._C._GLIBCXX_USE_CXX11_ABI,
                artifacts={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files})
(root / 'build-manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
PY
echo "BUILD_COMPLETE $profile $build/lmp"
