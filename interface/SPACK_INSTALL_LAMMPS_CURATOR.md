# Build Curator-enabled LAMMPS with a local Spack recipe

Use LAMMPS **stable_22Jul2025_update3**. This guide assumes a site-maintained
`lammps` recipe and a Curator checkout or unpacked source distribution.
The [commands](SPACK_INSTALL_LAMMPS_CURATOR_COMMANDS.md) use a dedicated
environment and an external Python interpreter.

**Verification scope.** Direct CMake builds produced CPU and Kokkos CUDA
executables with ML-IAP and Python. The generated archive patch reproduced
the installed source tree byte for byte. Full Spack concretization and
installation remain untested. Check variants and dependency resolution
against your local recipe.

## Prepare the recipe

1. Pin the recipe to the release above. Use `spack repo list` and
   `spack info lammps` to confirm the selected repository and variants.
   Register your local repository once with `spack repo add "$SPACK_REPO"`
   if needed. `SPACK_PACKAGE_DIR` is the directory containing its LAMMPS
   `package.py`.
2. [Generate the patch](spack/README.md) from the same source archive the
   recipe fetches. Declare `curator_pytorch.patch` in the recipe with its
   printed SHA256 and strip level 1. The helper updates an existing hash.
   Apply the patch once. The direct installer and Spack use the same
   [source manifest](sources.json), including the Kokkos bridge changes.
3. Make the dependencies below visible inside the Spack build environment
   and pass the settings through the recipe's CMake arguments. The patch
   registers `CURATOR` as a LAMMPS package. The recipe enables it.

| Component | Recipe and CMake settings |
| --- | --- |
| Core | `PKG_CURATOR=ON`, a C++17 compiler, LibTorch via `Torch_DIR`, OpenSSL development files providing `OpenSSL::Crypto`. Use `BUILD_SHARED_LIBS=ON` for the LAMMPS Python module. |
| ML-IAP and packaged CPU references | `PKG_ML-SNAP=ON`, `PKG_ML-IAP=ON`, `PKG_PYTHON=ON`, `MLIAP_ENABLE_PYTHON=ON`. Set `Python_EXECUTABLE` to the intended interpreter. Supply Python headers, NumPy and `cythonize`. |
| CPU build | `PKG_KOKKOS=OFF`, `CURATOR_NATIVE_CUDA=OFF`. A native model needs its bundled ML-IAP reference for this route. |
| Native MTP and NEP | `PKG_KOKKOS=ON`, `Kokkos_ENABLE_CUDA=ON`, `CURATOR_NATIVE_CUDA=ON`, CUDA-enabled LibTorch and a compatible toolkit. Set `Kokkos_ARCH_<target>=ON` for your GPU. The verified build used `lib/kokkos/bin/nvcc_wrapper` as `CMAKE_CXX_COMPILER`. |
| Optional features | Enable `BUILD_MPI`, `PKG_PLUMED` or `PKG_MC` as needed. For PLUMED or MC, check the corresponding fix with a small input before production use. |

A recipe may expose `+python +ml-iap` and optional `+plumed +mc` variants.
Check which variant or recipe setting actually enables `PKG_CURATOR`.
Use LibTorch compatible with the runtime PyTorch installation. For an
external CUDA toolkit, add a versioned `cuda` entry to the environment's
`packages` section following the external Python example. Match the recipe's
`cuda_arch` to the target hardware. Keep the compiler, Torch and CUDA
paths in the build record alongside the patch hash and `spack.lock`.

## Diagnose the installed executable

- **Missing pair style.** Check the loaded `lmp` path and `lmp -h`. Inspect
  `CMakeCache.txt` for the package flags above. A successful patch alone
  leaves `PKG_CURATOR` disabled by default.
- **ML-IAP import failure.** Check the embedded interpreter's import path
  for Curator, Torch and NumPy. If using LAMMPS from Python, check
  `from lammps import lammps` in that environment. A retained shared-library
  build supports `cmake --build "$BUILD_DIR" --target install-python`.
- **Unexpected backend.** Read the `Curator selected backend` log line.
  For `model.json`, use `units metal`, `newton on` and element symbols in
  manifest order. Legacy raw TorchScript uses `newton off` and atomic
  numbers. See the [interface guide](README.md) for complete inputs.
- **MPI failure.** Check `runtime.mpi` and `runtime.mpi_host_only` for the
  selected executor, including the fallback. Start native CUDA with one
  rank. CUDA-aware MPI alone cannot enable distributed model execution.
