# Curator LAMMPS on HHU and similar clusters

Use the same LAMMPS `stable_22Jul2025_update3` installer and
[model package](../../interface/README.md) for all profiles. Each profile
has a separate build directory, Python ABI and matching LibTorch library.
Start from a clean source tree when migrating an old installation.

| Initial CMake cache | Execution | Environment Module |
| --- | --- | --- |
| `cpu` | CPU Torch, ML-IAP and TorchScript | `lammps/curator-unified-cpu` |
| `cuda-sm80` | Kokkos CUDA, Ampere 8.0, e.g. A800 | `lammps/curator-unified-sm80` |
| `cuda-sm86` | Kokkos CUDA, Ampere 8.6, e.g. RTX 3090 or A40 | `lammps/curator-unified-sm86` |

## Direct CMake build

Run these commands from the Curator checkout after installing the
[build prerequisites](../../interface/README.md#build-lammps). Make
`cythonize` available to CMake from the chosen Python environment.

```bash
export LAMMPS_SRC=/path/to/lammps-stable_22Jul2025_update3
python interface/install_lammps.py "$LAMMPS_SRC"
cmake -C "$PWD/interface/cmake/profiles/cpu.cmake" \
  -S "$LAMMPS_SRC/cmake" -B build/cpu \
  -D Python_EXECUTABLE="$(command -v python)" \
  -D Torch_DIR="$(python -c 'import torch; print(torch.utils.cmake_prefix_path + "/Torch")')"
cmake --build build/cpu --target lmp --parallel 2
build/cpu/lmp -h
```

For either GPU profile, select CUDA Torch and its matching toolkit, replace
`cpu` in both paths and pass
`-D CMAKE_CXX_COMPILER="$LAMMPS_SRC/lib/kokkos/bin/nvcc_wrapper"`.
The profiles set the matching Kokkos and Torch architecture, C++17,
shared libraries, Python, ML-IAP, ML-SNAP, MC, KSPACE and REPLICA.
They default to serial execution. Pass `-D BUILD_MPI=ON` after `-C` for MPI.
Use a fresh build directory when changing compilers, profiles or ABIs.

An optional `--kokkos-lightweight` flag on the installer or
[Spack patch generator](../../interface/spack/README.md) applies the
same Kokkos launch hints to the thermostat, barostat, domain transforms
and temperature reductions. The installer checks the two patches together
before writing and can be run repeatedly. The flag modifies upstream
Kokkos sources. Use separate source trees to compare with the default,
since reinstalling without the flag leaves previously applied hints intact.

## Container build and launch

The Bash helpers use a prepared build root, a Singularity or Apptainer
executable and a SIF containing a compatible compiler, CMake, Python and
Torch. Use the same root and image for compilation and simulation.
The image layout defaults to Python 3.11 under `/opt/conda`.

| Path below `CURATOR_LAMMPS_ROOT` | Contents |
| --- | --- |
| `curator/` | Curator checkout or source release with these scripts |
| `lammps-source/` | Clean LAMMPS tree and the installed Curator sources |
| `cpu-env/` | CPU virtual environment with matching Python and CPU Torch |
| `python/` | Optional additional Python packages and `bin/cythonize` |
| `toolchain/cuda-12.8.1/` | CUDA toolkit with nvcc, headers and libraries for GPU builds |
| `build/PROFILE/` | Generated `lmp`, `liblammps.so`, `lammps-help.txt` and `build-manifest.json` with hashes and ABI metadata |

Set site-specific environment variables in the job script before building.
The MPI and PLUMED prefixes are optional. A prefix selects that dependency
and enables it during configuration.

```bash
export CURATOR_LAMMPS_ROOT="$HOME/curator-lammps"
export CURATOR_CONTAINER_RUNTIME=singularity
export CURATOR_CONTAINER_IMAGE="$HOME/images/curator-dev.sif"
# export CURATOR_MPI_PREFIX=/path/to/openmpi
# export CURATOR_PLUMED_PREFIX=/path/to/plumed
# export CURATOR_PKGCONF_PREFIX=/path/to/pkgconf
# export CURATOR_CUDA_ROOT=/path/to/cuda-toolkit
root=$CURATOR_LAMMPS_ROOT
python "$root/curator/interface/install_lammps.py" "$root/lammps-source"
bash "$root/curator/scripts/build_lammps_hhu.sh" cpu "$root"
bash "$root/curator/scripts/build_lammps_hhu.sh" cuda-sm80 "$root"
```

The outer helper invokes the image with `--cleanenv` and binds the root.
Make paths outside it visible through the container runtime's bind settings.
Set `CURATOR_CONTAINER_DNS` only when the site requires an explicit resolver.
`CURATOR_BUILD_JOBS` defaults to `SLURM_CPUS_PER_TASK` or four.
`CURATOR_BUILD_PYTHON` selects the build interpreter inside the image.
If the Python minor version differs, also set `CURATOR_PYTHON_VERSION`
for the runtime. Use the appropriate CPU or GPU Torch variant in that
environment. The CUDA compiler can build an explicit architecture on
a CPU node with driver stubs. The helper uses a build-local stub link
for the link and help checks.

Inside an allocation, launch one job with an existing input file.

```bash
export CURATOR_LAMMPS_PROFILE=cuda-sm80
bash "$CURATOR_LAMMPS_ROOT/curator/scripts/lammps_hhu.sh" -in in.lammps
```

The default `auto` profile uses the first visible GPU's capability. An
empty CUDA mask or unavailable GPU query selects CPU. Set the profile
explicitly for scheduler-specific device numbering or a heterogeneous
allocation. The launcher preserves device masks, MPI bootstrap variables,
Curator memory limits and runtime flags. A GPU profile adds
`-k on g 1 -sf kk -pk kokkos newton on neigh half gpu/aware off`.
Passing any Kokkos, suffix or package flag supplies the **entire** launch
configuration. Use the [single-node MPI guide](../../interface/README.md#native-mtp-and-nep-on-multiple-gpus)
for supported models and device mapping.

## Native runtime and Environment Modules

The HHU native binaries require glibc 2.34 or newer. Use the container on
older hosts. Provide a matching Python prefix under `CURATOR_NATIVE_ROOT`
with `bin/python`, its standard library, `libpython` and dependent libraries
under `lib/`. Put the image-compatible packages under `runtime-site/`,
including Torch and its NVIDIA wheel directories with their original
relative paths. The CPU profile prepends the CPU virtual environment's
site-packages. Keep the same MPI and PLUMED prefixes as the build.

```bash
export CURATOR_NATIVE_ROOT="$HOME/curator-lammps-native-runtime"
export CURATOR_LAMMPS_PROFILE=cpu
bash "$CURATOR_LAMMPS_ROOT/curator/scripts/lammps_hhu_native.sh" -in in.lammps
bash "$CURATOR_LAMMPS_ROOT/curator/scripts/lammps_hhu_native.sh" --python workflow.py
```

For an interactive shell with Environment Modules 5.1 or newer, use the
module directory directly. Copy the hidden `.curator-native.tcl` too if
installing it elsewhere. The module exposes the real binary, so GPU flags
are explicit.

```bash
module use "$CURATOR_LAMMPS_ROOT/curator/interface/modulefiles"
module load lammps/curator-unified-sm86
lmp -k on g 1 -sf kk -pk kokkos newton on neigh half gpu/aware off -in in.lammps
module unload lammps/curator-unified-sm86
```

Before production runs, check the build manifest, the backend selected
by `run 0` and a short trajectory against the trained potential. The
[executable tests](../../interface/README.md#build-lammps) cover the CPU
path. Local launcher tests use stand-ins and require no allocated GPUs.
