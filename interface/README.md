# Curator potentials in LAMMPS

Use `curator-deploy --target lammps` to export a directory. Give LAMMPS
`model.json` and give `curator-simulate` either that file or its directory.
The same input works with ML-IAP, TorchScript and the native CUDA
executor. Keep the manifest and its payloads together.

## First run with a trained model

Use a [Curator-enabled build](#build-lammps) and activate the environment
that provides Curator and the LAMMPS Python package. Start in the Curator
checkout. The [Torch quick start](../README.md#quick-start)
writes to `runs/train`. For the [JAX example](../docs/jax.md), replace
`runs/train/model_path` below with `runs/jax-painn`.

```bash
curator-deploy runs/train/model_path --target lammps \
  --element-types Li O P Fe --target-path runs/lammps-painn
(
  cd example/simulate/lammps
  CUDA_VISIBLE_DEVICES="" curator-simulate cfg=simulate.yaml
)
```

The [example](../example/simulate/lammps/simulate.yaml) starts from frame
448 of `example/LiFePO4.traj`. It runs three NVE steps and writes
`runs/lammps-smoke/in.lammps`, `system.data`, `lammps.log`,
`lammps.stdout`, `dump.lammpstrj` and `trajectory.traj`. Expect four frames
including step zero. The default input uses a 1 fs step, keeps supplied
velocities, and initializes no random temperature. Set
`simulator.run_kwargs.steps=0` for a single point. For a different executable
use `++simulator.engine.command=/absolute/path/to/lmp` with the example
config. The double plus lets Hydra accept a key from the LAMMPS recipe
before reading `cfg`.

For a standalone calculation, run from a directory containing a LAMMPS
`system.data` with types 1 through 4 in the order Li, O, P, Fe. Replace
the model path with the location of your export.

```lammps
units metal
atom_style atomic
boundary p p p
newton on
read_data system.data
pair_style curator
pair_coeff * * /path/to/runs/lammps-painn/model.json Li O P Fe
neighbor 0.3 bin
neigh_modify every 1 delay 0 check yes
compute pairpress all pressure NULL pair
thermo_style custom step pe c_pairpress[1] c_pairpress[2] c_pairpress[3] c_pairpress[4] c_pairpress[5] c_pairpress[6] vol
thermo_modify format float %.16g
run 0
```

Check `Curator selected backend` in the LAMMPS log. For MD, set the time
step and integrator explicitly, for example `timestep 0.001` followed by
`fix integrate all nve` and `run 100`. After `read_restart`, specify the
pair style and coefficients again. Keep the same package and element order.

## Choose an executor

| `--backend` | Payload and requirements | Supported execution |
| --- | --- | --- |
| `auto` or `mliap` | Python model, PyTorch, ML-IAP with Python and the Curator bridge | CPU or Kokkos CUDA. The default for ensembles, uncertainty and selected domain heads. |
| `torchscript` | Scripted potential with LibTorch | Single rank. A conservative, scriptable model with one head. Host neighbor construction. The Torch module may run on CPU or CUDA. |
| `native_cuda` | FP32 CDESC parameters, LibTorch and Kokkos CUDA | Supported MTP, NEP, ACE, CACE and DPA4C Nano configurations. One GPU or experimental [single-node MPI](#native-mtp-and-nep-on-multiple-gpus). |

- The default is ML-IAP. An explicit native export includes a reference
  ML-IAP model unless you pass `--no-reference-fallback`. A launch without
  the native executor or without Kokkos uses that packaged reference if
  available. A missing library, a malformed package or a failed kernel is an
  error. Look for `(packaged reference fallback)` in the log.
- A standard single-domain JAX PaiNN run is converted once on CPU with the
  EMA weights, merged LoRA updates and energy calibration. The deployed
  calculation uses the selected Torch executor. An arbitrary JAX graph
  cannot be embedded through this route.
- A Torch multi-domain model needs `--head ID` and ML-IAP. Pass all ensemble
  checkpoints explicitly. Use the original checkpoints to preserve training
  metadata. When supplying an in-memory potential, make sure it was trained
  without a neighbor cap. That information can be lost in bare weights.
- Single-model PaiNN, MTP, NEP, ACE, CACE and DPA4C ML-IAP packages support
  host MPI with `comm_style brick`, no uncertainty and no selected head.
  ML-IAP on Kokkos, ensembles, uncertainty and TorchScript require one rank.
  Check `runtime` in `model.json` for the capabilities of each package.
  The CPU regression covers 1, 2 and 4 ranks on one node.
- QEq, charge outputs and nonconservative forces are outside this package
  contract. Do not exclude neighbors, limit the neighbor group or use
  training-time `max_neighbors`. A system with explicit bonds must retain
  all neighbors via `special_bonds lj/coul 1 1 1`.

For native CUDA, export a trained FP32 model with one energy head and
conservative derivatives. The exporter checks each representation before
writing CDESC parameters. See the [descriptor guide](../docs/descriptor_training.md)
for training options.

- MTP, ACE and CACE require a Bessel basis with up to 32 radial weights
  and a cosine or polynomial cutoff. ACE supports `l_max` up to 4 and
  correlation orders 1–4.
- CACE requires fixed Bessel frequencies, `l_max` up to 4, embedding
  dimension 1–4 and up to 32 mixed radial channels. Use a scalar readout
  with a uniform identity, SiLU or tanh hidden activation.
- DPA4C supports Nano with `channels=8`, `l_max=2`, `radial_modes=0` and
  three 96-wide SiLU hidden layers. Select ML-IAP for DPA4C Small.

Use the directory of the corresponding trained model in these examples.

```bash
curator-deploy runs/mtp/model_path --target lammps --backend native_cuda \
  --element-types Li O P Fe --target-path runs/lammps-mtp
curator-deploy runs/nep/model_path --target lammps --backend native_cuda \
  --element-types Li O P Fe --target-path runs/lammps-nep
curator-deploy runs/dpa4c-nano/model_path --target lammps --backend native_cuda \
  --element-types Li O P Fe --target-path runs/lammps-dpa4c
curator-deploy runs/train/model_path --target lammps --backend torchscript \
  --element-types Li O P Fe --target-path runs/lammps-script
```

For a CUDA build on a single GPU, run one job at a time. The Kokkos
settings below allow Newton pair communication. Curator requests a full
directed neighbor list for its own calculation.

```bash
lmp -k on g 1 -sf kk -pk kokkos neigh half newton on -in in.lammps
```

`CURATOR_CUDA_MEMORY_FRACTION` limits the Torch caching allocator on
CUDA. Allow additional space for Kokkos, the driver, other allocations and
the desktop. On a shared desktop check total free memory and monitor total
usage throughout the run. To force CPU TorchScript use `CURATOR_FORCE_CPU=1`.
ML-IAP follows the location of the LAMMPS buffers. It rejects CPU execution
with CUDA buffers. With the current Kokkos bridge it passes contiguous FP32
edge forces directly to the CUDA scatter and accumulates forces and virials
in double precision. Existing builds continue to accept the FP64 buffer.
Rerun the installer and rebuild LAMMPS to enable direct FP32 writeback.

PaiNN has two independent opt-ins for supported single-model configurations.
`CURATOR_PAINN_SINGLE_RANK=1` maps periodic images to local owners when a
valid map is available. `CURATOR_PAINN_FUSED=1` requests fused message
passing where supported. Verify the reference trajectory before enabling
either on a new model. See the [operator map](../docs/code-layout.md) and
[benchmark commands](../scripts/benchmarks/README.md).

## Native MTP and NEP on multiple GPUs

This experimental path uses one MPI rank per physical GPU on **one node**.
It needs MPI 3 or newer, the native CUDA build and a new export with
`runtime.mpi` and `runtime.mpi_single_node` both set to `true`. Older
single-rank packages continue to run on one GPU. Re-export from the
checkpoint to enable MPI. All ranks must read byte-identical `model.json`
files and select the same backend. Use a shared package directory or copy
the entire export unchanged to each location. The following example requires the native
executor and avoids loading a reference model.

```bash
curator-deploy runs/mtp/model_path --target lammps --backend native_cuda \
  --element-types Li O P Fe --no-reference-fallback --target-path runs/mtp-mpi
```

Set `pair_coeff * * /absolute/path/to/runs/mtp-mpi/model.json Li O P Fe`
in the input above. Within a two-GPU allocation where both ranks can see
both devices, run

```bash
mpirun -n 2 lmp -k on g 2 -sf kk \
  -pk kokkos neigh half newton on gpu/aware off -in in.lammps
```

If the launcher exposes a different GPU to each rank, use `-k on g 1`.
Check the per-rank PCI device IDs in the log. Two ranks sharing a physical
GPU, including MIG slices of one GPU, are rejected. Keep Kokkos classic
host staging (`gpu/aware off`, `comm no`). Leave other communication
options at their defaults. `comm host` uses a different path. Each rank
computes local centers with ghost neighbors. LAMMPS returns ghost forces
to the owners through Newton reverse communication.

With `curator-simulate`, specify the rank count in the launch command,
for example `mpirun -n 2 lmp -sf kk`. The engine fills in missing GPU
counts and package options. Supply `-k on g 1` explicitly when devices
are masked per rank. The optional ML-IAP reference retains its own CPU
MPI restrictions. See the [cluster check and scaling procedure](../scripts/benchmarks/README.md#single-node-multi-gpu-checks).

For `hybrid/overlay`, assign Curator to **all** type pairs, even if a
second potential acts on a subset. Skipping a pair would change the
descriptor. Curator rejects missing assignments and neighbor exclusions.

## Physical outputs and package checks

The export checks a small graph against the calibrated eager model and
records the ordered species, cutoffs, dtype, calibration version, available
outputs, runtime requirements and payload SHA-256 values. A changed file
or a mismatched element order fails at load time. Checksums detect an
inconsistent package. Only load trusted manifests and models, especially
pickled ML-IAP payloads.

- Energies are in eV and forces in eV/Å. Curator's global virial uses
  `xx yy zz yz xz xy`. LAMMPS pressure uses `xx yy zz xy xz yz`.
  Compare the pair contribution using `compute pressure NULL pair`.
  Multiply pressure in bar by the cell volume in Å³ and divide by
  1,602,176.5 to compare with the pair virial in eV in LAMMPS order.
- Use `compute e all pe/atom pair` for atomic energies. ML-IAP and native
  packages declaring `atomic_virial` support `compute s all stress/atom NULL pair`.
  Each directed edge contributes half to each endpoint. Sum the six columns
  with a minus sign to compare with pressure times volume. This partition
  differs from a centroid construction. `centroid/stress/atom` is unsupported.
- An old TorchScript artifact without a global virial must be exported
  again for pressure or stress calculations. Curator reports the missing
  output. A successful `run 0` does not establish the scientific suitability
  of a fitted potential for production MD.

### Native CUDA pressure

The standard LAMMPS pressure compute works with all three executors.
For a three-dimensional atomic system using only the native CUDA Curator
pair, `curator/pressure/kk` can defer the virial transfer until the first
pressure request. The following example uses the same temperature compute
for the pressure and barostat.

```lammps
compute t all temp
compute p all curator/pressure/kk t
fix integrate all npt temp 300 300 0.1 iso 0.0 0.0 1.0
fix_modify integrate temp t press p
thermo 10
thermo_style custom step c_t c_p c_p[1] c_p[2] c_p[3] vol
run 100
unfix integrate
thermo_style custom step temp press
uncompute p
uncompute t
```

Use `compute q all curator/pressure/kk NULL pair` to exclude the kinetic
contribution. Scalar and tensor requests reuse the same global virial
until the next force evaluation. The MPI path reduces six doubles on the
host. A simultaneous standard pressure or global energy request retains
the usual host tally. Some LAMMPS versions schedule every energy and pressure
compute at each thermo output, even with a custom header. Use a thermo
interval greater than one to allow deferred transfers between outputs.
Set `CURATOR_PRESSURE_TIMING=1` to log refreshes, deferred copies and
reduction time.

Use standard pressure for hybrid pair styles, additional virials from
fixes, bonded interactions, long-range solvers or tail corrections.
A package running its ML-IAP fallback cannot use `curator/pressure/kk`.

To check all five native descriptors and the pressure handoff, run the
opt-in tests serially on a free GPU with a native CUDA build.

```bash
CURATOR_TEST_LAMMPS_CUDA=1 CURATOR_LAMMPS_EXECUTABLE=/path/to/lmp \
  CURATOR_CUDA_MEMORY_FRACTION=0.55 \
  python -m pytest -q test/mliap/test_lammps_descriptor_cuda.py
```

For a build with ML-IAP Python support, also set
`CURATOR_TEST_LAMMPS_MLIAP_CUDA=1` to include FP32 and FP64 force writeback
tests. Set `CURATOR_LAMMPS_PYTHONPATH` if the embedded interpreter needs a
different Python module search path.

### Uncertainty

```bash
curator-deploy first.ckpt second.ckpt --target lammps --uncertainty ensemble \
  --element-types Li O P Fe --target-path runs/lammps-ensemble
curator-deploy model.ckpt --target lammps --uncertainty mahalanobis \
  --dataset reference.traj --element-types Li O P Fe --target-path runs/lammps-maha
```

Read `capabilities.scalar_uncertainty` and `capabilities.per_atom_uncertainty`
before requesting keys. For a packaged ensemble the following example
requests one scalar and one array.

```lammps
compute fsd all uncertainty force_sd
compute fsda all uncertainty/atom force_sd_per_atom
thermo_style custom step pe c_fsd
dump uq all custom 10 uq.dump id type x y z c_fsda
```

| Method | Scalars | Per-atom arrays |
| --- | --- | --- |
| Ensemble | `energy_min`, `energy_max`, `energy_sd`, `energy_var`, `force_sd`, `force_var` | `atomic_energy_sd`, `force_sd_per_atom` |
| Mahalanobis | `maha_dist` | `maha_dist_per_atom` for local kernels |

Configure detailed fitting through `--cfg_path` and `deploy.uncertainty`.
Keep method setup in [the uncertainty registry](../curator/simulate/uncertainty/_deploy.py).
Mahalanobis fitting uses the shared feature calculator. The LAMMPS bridge
only receives the declared keys. For a periodic ensemble, the force
uncertainty must include both endpoints of each edge. The bridge requires
a valid owner mapping when ghost endpoints occur.

## Build LAMMPS

The [cluster build guide](../docs/lammps/hhu-build.md) provides reusable
CPU, SM80 and SM86 CMake configurations, optional Kokkos launch hints,
container and native launchers, and Environment Modules for these builds.

The tested source is LAMMPS `stable_22Jul2025_update3`. Use a clean, writable
copy and a new build directory. The installer updates the LAMMPS source tree
in place from [the source inventory](sources.json). Use the same Python
installation for Cython, NumPy, PyTorch and the embedded ML-IAP interpreter.
Install its development headers, LibTorch, a C++17 compiler, CMake and
OpenSSL development files. The example assumes a configured MPI toolchain.

```bash
export LAMMPS_SRC=/path/to/lammps-stable_22Jul2025_update3
python interface/install_lammps.py "$LAMMPS_SRC"
cmake -S "$LAMMPS_SRC/cmake" -B build/lmp-cpu \
  -D CMAKE_BUILD_TYPE=Release -D BUILD_SHARED_LIBS=ON -D BUILD_MPI=ON \
  -D PKG_CURATOR=ON -D PKG_ML-SNAP=ON -D PKG_ML-IAP=ON \
  -D PKG_PYTHON=ON -D MLIAP_ENABLE_PYTHON=ON \
  -D Python_EXECUTABLE="$(command -v python)" \
  -D Torch_DIR="$(python -c 'import torch; print(torch.utils.cmake_prefix_path + "/Torch")')"
cmake --build build/lmp-cpu --target lmp --parallel 2
export PATH="$PWD/build/lmp-cpu:$PATH"
export PYTHONPATH="$LAMMPS_SRC/python:$PWD:$PYTHONPATH"
lmp -h
```

For TorchScript alone use `PKG_CURATOR=ON`, `Torch_DIR` and the common
build flags. ML-IAP, Python, ML-SNAP, MPI and Kokkos may all be disabled.
For a CUDA build use a CUDA-enabled PyTorch, matching CUDA toolkit and a
Kokkos architecture for your GPU. The example below targets Blackwell SM120.
Use the same Python and Torch options as above in a fresh build directory.

```bash
cmake -S "$LAMMPS_SRC/cmake" -B build/lmp-gpu \
  -D CMAKE_BUILD_TYPE=Release -D BUILD_SHARED_LIBS=ON -D BUILD_MPI=ON \
  -D PKG_CURATOR=ON -D PKG_ML-SNAP=ON -D PKG_ML-IAP=ON \
  -D PKG_PYTHON=ON -D MLIAP_ENABLE_PYTHON=ON \
  -D Python_EXECUTABLE="$(command -v python)" \
  -D Torch_DIR="$(python -c 'import torch; print(torch.utils.cmake_prefix_path + "/Torch")')" \
  -D CMAKE_CXX_COMPILER="$LAMMPS_SRC/lib/kokkos/bin/nvcc_wrapper" \
  -D PKG_KOKKOS=ON -D Kokkos_ENABLE_CUDA=ON -D Kokkos_ARCH_BLACKWELL120=ON \
  -D CMAKE_CUDA_ARCHITECTURES=120 -D CURATOR_NATIVE_CUDA=ON
cmake --build build/lmp-gpu --target lmp --parallel 2
```

When updating an existing build, repeat the installer and rebuild all
affected sources, including the ML-IAP Cython bindings. For Spack see the
[installation notes](SPACK_INSTALL_LAMMPS_CURATOR.md) and the
[command list](SPACK_INSTALL_LAMMPS_CURATOR_COMMANDS.md).

Run the optional executable tests with a CPU ML-IAP build.

```bash
export CURATOR_LAMMPS_EXECUTABLE="$PWD/build/lmp-cpu/lmp"
export CURATOR_LAMMPS_PYTHONPATH="$PWD:$LAMMPS_SRC/python:$PYTHONPATH"
export CURATOR_LAMMPS_MPIEXEC="mpirun"
python -m pytest -q test/mliap test/simulation/test_lammps_engine.py
```

## Legacy files

Existing naked payloads use their original LAMMPS commands. Choose the
matching row and put `newton` before `read_data`. Keep the element mapping
consistent with the data file.

| Export | Newton | Pair style | Coefficients |
| --- | --- | --- | --- |
| `curator-deploy model.ckpt --target-path raw.pt` | `off` | `pair_style curator` | `pair_coeff * * raw.pt 3 8 15 26` |
| `curator-deploy model.ckpt --mliap --element-types Li O P Fe --target-path raw.pt` | `on` | `pair_style mliap unified raw.pt 0` | `pair_coeff * * Li O P Fe` |

Use `pair_style curator uncertainty KEY ...` only with raw TorchScript
artifacts that include the requested outputs. For a versioned package
the manifest supplies the keys. Raw ML-IAP models use `mliap unified`
directly. They bypass the package checks and require the patched bridge
for uncertainty, tags and distributed feature communication.
