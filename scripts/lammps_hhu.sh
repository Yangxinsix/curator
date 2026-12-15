#!/usr/bin/env bash
# Launch an existing Curator LAMMPS build in its SIF or native Python runtime.
set -euo pipefail
here=$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")
source "$here/lammps_hhu_common.sh"
native=false
if [[ ${1:-} == --native ]]; then native=true; shift; fi
root=$(cd -- "${CURATOR_LAMMPS_ROOT:-$HOME/curator-lammps}" && pwd -P)
profile=${CURATOR_LAMMPS_PROFILE:-auto}
if [[ $profile == auto ]]; then
  # nvidia-smi can list host GPUs even with an empty CUDA visibility mask.
  selector=()
  if [[ -v CUDA_VISIBLE_DEVICES ]]; then
    case $CUDA_VISIBLE_DEVICES in
      ''|-1|none|NoDevFiles) profile=cpu ;;
      *) selector=("--id=${CUDA_VISIBLE_DEVICES%%,*}") ;;
    esac
  fi
  if [[ $profile == auto ]]; then
    caps=$(nvidia-smi "${selector[@]}" --query-gpu=compute_cap --format=csv,noheader 2>/dev/null || true)
    case "${caps%%$'\n'*}" in
      8.0) profile=cuda-sm80 ;;
      8.6) profile=cuda-sm86 ;;
      '') profile=cpu ;;
      *) echo "No matching build, set CURATOR_LAMMPS_PROFILE explicitly." >&2; exit 2 ;;
    esac
  fi
fi
check_profile
build="$root/build/$profile"
[[ -x $build/lmp && -f $build/liblammps.so ]] || { echo "Missing lmp or liblammps.so in $build." >&2; exit 1; }
export CURATOR_LAMMPS_PROFILE="$profile" LAMMPS_PYTHON_LIBRARY="$build/liblammps.so"
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-${SLURM_CPUS_PER_TASK:-1}}
export MKL_NUM_THREADS=${MKL_NUM_THREADS:-$OMP_NUM_THREADS}
export TORCHINDUCTOR_COMPILE_THREADS=${TORCHINDUCTOR_COMPILE_THREADS:-1}
export PYTHONNOUSERSITE=1
if [[ -n ${CURATOR_PLUMED_PREFIX:-} ]]; then
  export PLUMED_KERNEL=${PLUMED_KERNEL:-$CURATOR_PLUMED_PREFIX/lib/libplumedKernel.so}
fi

runtime=${CURATOR_NATIVE_ROOT:-$HOME/curator-lammps-native-runtime}
pyver=${CURATOR_PYTHON_VERSION:-3.11}
python_path="$root/curator:$root/python:$root/lammps-source/python"
site="/opt/conda/lib/python$pyver/site-packages"
libs="/opt/conda/lib"
if $native; then
  glibc=$(getconf GNU_LIBC_VERSION)
  if [[ ! $glibc =~ ^glibc\ ([0-9]+)\.([0-9]+) ]] ||
     (( BASH_REMATCH[1] < 2 || (BASH_REMATCH[1] == 2 && BASH_REMATCH[2] < 34) )); then
    echo "The HHU native runtime requires glibc >= 2.34. Use lammps_hhu.sh instead." >&2; exit 2
  fi
  [[ -x $runtime/bin/python ]] || { echo "Missing native Python in $runtime." >&2; exit 1; }
  site="$runtime/runtime-site"
  python_path+=":$site"
  libs="$runtime/lib"
fi
if [[ -n ${CURATOR_MPI_PREFIX:-} ]]; then
  libs+=":$CURATOR_MPI_PREFIX/lib"
  if $native; then export PATH="$CURATOR_MPI_PREFIX/bin:$PATH"; fi
fi

lmp_args=()
if [[ $profile == cpu ]]; then
  site="$root/cpu-env/lib/python$pyver/site-packages"
  python_path="$site:$python_path"
  export CUDA_VISIBLE_DEVICES='' CURATOR_FORCE_CPU=1
else
  cuda=${CURATOR_CUDA_ROOT:-$root/toolchain/cuda-12.8.1}
  libs+=":$cuda/lib:$cuda/lib64"
  if $native; then
    for dir in "$site"/nvidia/*/lib; do
      [[ ! -d $dir ]] || libs+=":$dir"
    done
  fi
  # Use all user-specified launch settings as a unit (e.g. MPI -k on g 2).
  lmp_args=(-k on g 1 -sf kk -pk kokkos newton on neigh half gpu/aware off)
  for arg in "$@"; do
    case "$arg" in -k|-kokkos|-sf|-suffix|-pk|-package) lmp_args=(); break ;; esac
  done
fi
if [[ $profile == cpu || $native == true ]] && [[ ! -d $site/torch/lib ]]; then
  echo "Missing Torch runtime in $site. Check CURATOR_PYTHON_VERSION and the selected environment." >&2
  exit 1
fi
libs="$build:$site/torch/lib:$libs"
if $native; then
  export LD_LIBRARY_PATH="$libs${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
  export PYTHONHOME="$runtime" PYTHONPATH="$python_path"
  export PATH="$build:$runtime/bin:$PATH"
  cache=${XDG_CACHE_HOME:-$HOME/.cache}/curator
  export TORCHINDUCTOR_CACHE_DIR=${TORCHINDUCTOR_CACHE_DIR:-$cache/inductor}
  export TRITON_CACHE_DIR=${TRITON_CACHE_DIR:-$cache/triton}
  if [[ ${1:-} == --python ]]; then
    shift
    exec "$runtime/bin/python" "$@"
  fi
  exec "$build/lmp" "${lmp_args[@]}" "$@"
fi

prepare_container
if [[ $profile != cpu ]]; then container+=(--nv); fi
export "${env_prefix}PYTHONPATH=$python_path"
export "${env_prefix}LD_LIBRARY_PATH=/.singularity.d/libs:$libs"
# Keep the scheduler's masks, process manager bootstrap and Curator runtime
# settings across --cleanenv. Leave the host Python environment behind.
forward_env "${!SLURM_@}" "${!OMPI_@}" "${!PMI_@}" "${!PMIX_@}" \
  CUDA_VISIBLE_DEVICES OMP_NUM_THREADS MKL_NUM_THREADS PYTHONNOUSERSITE LAMMPS_PYTHON_LIBRARY PLUMED_KERNEL \
  JAX_PLATFORMS JAX_DEFAULT_MATMUL_PRECISION JAX_ENABLE_X64 CUPY_GPU_MEMORY_LIMIT CUPY_CUDA_PER_THREAD_DEFAULT_STREAM \
  XLA_PYTHON_CLIENT_PREALLOCATE XLA_PYTHON_CLIENT_ALLOCATOR XLA_CLIENT_MEM_FRACTION XLA_PYTHON_CLIENT_MEM_FRACTION \
  TORCHINDUCTOR_COMPILE_THREADS TORCHINDUCTOR_CACHE_DIR TRITON_CACHE_DIR \
  CURATOR_LAMMPS_PROFILE CURATOR_CUDA_MEMORY_FRACTION CURATOR_FORCE_CPU CURATOR_ALLOW_CPU \
  CURATOR_TIME CURATOR_DEBUG CURATOR_PRESSURE_TIMING CURATOR_MLIAP_DUMP_DIR "${!CURATOR_PROFILE@}" "${!CURATOR_DESC_@}" "${!CURATOR_PAINN_@}"
exec "${container[@]}" "$image" "$build/lmp" "${lmp_args[@]}" "$@"
