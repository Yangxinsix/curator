# Curator potentials in LAMMPS

Use `curator-deploy --target lammps` to export a directory. Give LAMMPS
`model.json` and give `curator-simulate` either that file or its directory.
ML-IAP, TorchScript, JAX Unified and native CUDA share `pair_style curator`.
The [standalone JAX path](pjrt/README.md) uses `pair_style curator/pjrt`.
The Python launcher selects the style from the manifest.
Keep the manifest and its payloads together.

## First run with a trained model

Use a [Curator-enabled build](#build-lammps) and activate the environment
that provides Curator and the LAMMPS Python package. Start in the Curator
checkout. The [Torch quick start](../README.md#quick-start)
writes to `runs/train`. The [JAX quick start](../docs/jax.md#run-a-jax-model-in-lammps)
uses the same simulation with `--backend jax`.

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
| `auto` or `mliap` | Python model, PyTorch, ML-IAP with Python and the Curator bridge | CPU or Kokkos CUDA. See [MPI support by model](#mpi-with-ml-iap). Use one rank for ensembles, uncertainty and selected heads. |
| [`jax`](#jax-on-cpu-or-one-gpu) | Weights-only NPZ, JAX and Curator's patched ML-IAP Python bridge | CPU with optional MPI, or one rank on Kokkos CUDA. Single-domain short-range models. |
| [`pjrt`](pjrt/README.md) | StableHLO with frozen JAX weights and a CUDA PJRT plugin | One GPU per rank, host neighbors and fixed capacities. The [MPI build](pjrt/README.md#run-with-mpi) uses XLA FFI. |
| `torchscript` | Scripted potential with LibTorch | Single rank. A conservative, scriptable model with one head. Host neighbor construction. The Torch module may run on CPU or CUDA. |
| `native_cuda` | FP32 CDESC parameters, LibTorch and Kokkos CUDA | Supported MTP, NEP, ACE, CACE and DPA4C Nano configurations. One GPU or experimental [single-node MPI](#native-mtp-and-nep-on-multiple-gpus). |

- The default is ML-IAP. An explicit native export includes a reference
  ML-IAP model unless you pass `--no-reference-fallback`. A launch without
  the native executor or without Kokkos uses that packaged reference if
  available. A missing library, a malformed package or a failed kernel is an
  error. Look for `(packaged reference fallback)` in the log.
- For standard single-domain JAX PaiNN, `auto` converts the calibrated
  EMA weights to Torch on CPU and selects ML-IAP. Pass `--backend jax`
  explicitly to use JAX for inference.
- A Torch multi-domain model needs `--head ID` and ML-IAP. Pass all ensemble
  checkpoints explicitly. Use the original checkpoints to preserve training
  metadata. When supplying an in-memory potential, make sure it was trained
  without a neighbor cap. That information can be lost in bare weights.
- QEq, charge outputs and nonconservative forces are outside this package
  contract. Do not exclude neighbors, limit the neighbor group or use
  training-time `max_neighbors`. A system with explicit bonds must retain
  all neighbors via `special_bonds lj/coul 1 1 1`.

### MPI with ML-IAP

[Reinstall the patches and rebuild LAMMPS](#build-lammps) with MPI and the
current ML-IAP Python bindings. Use `comm_style brick` and the same package
on every rank. Check `runtime.mpi` in `model.json` and re-export older
single-rank packages to enable MPI. A package with `runtime.mpi_host_only`
requires the host pair style for MPI.

| Single model | Host CPU | Kokkos Serial or CUDA |
| --- | --- | --- |
| Torch PaiNN, MACE, NequIP | MPI | MPI |
| Torch MTP, NEP, ACE, CACE, DPA4C | MPI | One rank |
| [JAX families](../docs/jax.md#run-a-jax-model-in-lammps) | MPI | One rank |

Each rank computes energies for its own atoms using neighbors within one
model cutoff. At each message layer, ranks refresh the ghost features needed
by the next calculation. The backward pass sums their gradients on the
owners in reverse order. LAMMPS returns ghost forces to the owners. Local
descriptors use neighboring species directly. Keep the same cutoff as in
training, regardless of network depth.

With the [input above](#first-run-with-a-trained-model), run a Torch
model on two CPU ranks. For JAX on CPU also set `JAX_PLATFORMS=cpu`.

```bash
CUDA_VISIBLE_DEVICES="" mpirun -np 2 lmp -in in.lammps
```

For Torch message passing, select the command matching the Kokkos build.
The CUDA example assumes two GPUs visible to both ranks on one node.
Use `g 1` if the scheduler exposes one distinct GPU to each rank.

```bash
# Kokkos Serial
CUDA_VISIBLE_DEVICES="" mpirun -np 2 lmp -k on t 1 -sf kk \
  -pk kokkos neigh half newton on comm no gpu/aware off -in in.lammps
# Kokkos CUDA
mpirun -np 2 lmp -k on g 2 -sf kk \
  -pk kokkos neigh half newton on comm no gpu/aware off -in in.lammps
```

Curator registers its Torch message layers automatically. For an external
backbone, [declare the node inputs and edge direction](../docs/code-layout.md#register-an-external-torch-layer)
before export. Verify energies, forces and pressure against one rank on
a structure with neighbors across a partition boundary.

### JAX on CPU or one GPU

[Reinstall the Curator patches and rebuild LAMMPS](#build-lammps) with
ML-IAP and Python enabled. The embedded interpreter in `lmp` must be able
to import `curator` and `jax`. For CUDA it must also import `cupy`. Match
GPU-enabled JAX and [CuPy 13.6 or newer](https://docs.cupy.dev/en/v13.6.0/reference/generated/cupy.from_dlpack.html)
to the CUDA version used by Kokkos.
JAX inference in Python requires no Torch import. The current CMake
build still links LibTorch.

For JAX 0.12 on CUDA, prefer a matching JAX, jaxlib and CUDA plugin
installation at 0.12.1 or newer. With jaxlib 0.12.0 or 0.12.0.1 the
LAMMPS kernel disables GEMM Fusion V2 to avoid an
[XLA layout bug](https://github.com/openxla/xla/pull/51630) that can
give incorrect forces even when energies agree. The option applies
only to that kernel. It leaves training and process-wide flags unchanged.

Supply a JAX run directory or a training checkpoint ending in `.npz`.
List every trained element once, in LAMMPS type order. For a two-element
model with type 1 H and type 2 O, replace the input and output paths below.

```bash
curator-deploy JAX_RUN_OR_NPZ --target lammps --backend jax \
  --element-types H O --target-path DIR
```

Use the [standalone input](#first-run-with-a-trained-model) with the
corresponding `system.data`, unique atom IDs and the following pair lines.
Keep `units metal` and `newton on`. Pass the package manifest to LAMMPS.

```lammps
pair_style curator
pair_coeff * * DIR/model.json H O
```

For host CPU execution, choose the rank count to match your allocation.

```bash
CUDA_VISIBLE_DEVICES="" JAX_PLATFORMS=cpu lmp -in in.lammps
CUDA_VISIBLE_DEVICES="" JAX_PLATFORMS=cpu mpirun -np 2 lmp -in in.lammps
```

For one free GPU, `-sf kk` selects `pair_style curator/kk` for the same input.
Keep JAX ML-IAP on one rank with Kokkos. For GPU MPI, use [PJRT](pjrt/README.md#run-with-mpi).
The global Kokkos settings allow Newton pair communication. Curator
requests its own full directed neighbor list.

```bash
CUDA_VISIBLE_DEVICES=0 JAX_PLATFORMS=cuda JAX_DEFAULT_MATMUL_PRECISION=highest \
  XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_CLIENT_MEM_FRACTION=0.3 \
  lmp -k on g 1 -sf kk -pk kokkos neigh half newton on -in in.lammps
```

The example requests full FP32 matrix product precision for comparison
with CPU predictions. Keep the precision setting consistent with training.
Use only one XLA memory fraction setting. Older jaxlib builds use
`XLA_PYTHON_CLIENT_MEM_FRACTION=0.3` in place of `XLA_CLIENT_MEM_FRACTION`.
Leave space for CuPy, Kokkos and the desktop. Monitor total GPU memory
usage during the run.

Check for `Curator selected backend: jax` in the LAMMPS log. JAX compiles
for fixed atom and edge capacities. Smaller lists reuse the same buffers
with masked padding. Larger lists grow the buffers and can trigger a new
compilation without dropping neighbors. On CUDA, CuPy assembles the
graph on device and shares arrays with [JAX through DLPack](https://docs.jax.dev/en/latest/_autosummary/jax.dlpack.from_dlpack.html).
A requested global energy still returns to the host as a scalar.

See [training and checkpoint requirements](../docs/jax.md#run-a-jax-model-in-lammps)
for the seven supported families and the LiFePO₄ walkthrough.

### Native CUDA and Torch executors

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

On one rank, registered Torch message layers automatically map periodic
images to local owners using host atom IDs or a valid Kokkos owner map.
Older bridges that provide exchange callbacks without a rank count keep
using halo exchange. For PaiNN, `CURATOR_PAINN_SINGLE_RANK=0` forces
self-exchange on Kokkos. The host path still uses atom IDs.
`CURATOR_PAINN_FUSED=1` independently requests fused message passing on
supported inputs. For standalone PaiNN, [compile the single-rank tensor
blocks](../docs/lammps/painn-compile.md) with `CURATOR_PAINN_COMPILE=1`.
Check a reference trajectory before benchmarking.
See the [operator map](../docs/code-layout.md) and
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

Torch exports check a small graph against the calibrated eager model.
JAX exports verify the restored model, calibration and parameter checksum.
Each package records ordered species, cutoffs, dtype, calibration version,
available outputs, runtime requirements and payload SHA-256 values. A
changed file or a mismatched element order fails at load time.
Checksums detect an inconsistent package. Only load trusted manifests and
models, especially pickled ML-IAP payloads.

- Energies are in eV and forces in eV/Å. Curator's global virial uses
  `xx yy zz yz xz xy`. LAMMPS pressure uses `xx yy zz xy xz yz`.
  Compare the pair contribution using `compute pressure NULL pair`.
  Multiply pressure in bar by the cell volume in Å³ and divide by
  1,602,176.5 to compare with the pair virial in eV in LAMMPS order.
- Use `compute e all pe/atom pair` for atomic energies. ML-IAP, JAX and native
  packages declaring `atomic_virial` support `compute s all stress/atom NULL pair`.
  Each directed edge contributes half to each endpoint. Sum the six columns
  with a minus sign to compare with pressure times volume. This partition
  differs from a centroid construction. `centroid/stress/atom` is unsupported.
- An old TorchScript artifact without a global virial must be exported
  again for pressure or stress calculations. Curator reports the missing
  output. A successful `run 0` does not establish the scientific suitability
  of a fitted potential for production MD.

### Native CUDA pressure

The standard LAMMPS pressure compute works with every executor.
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

For a small standalone PJRT installation follow the [PJRT build instructions](pjrt/README.md#build-standalone-lammps).
For a full installation with the extra `curator/pjrt` style, include
`-DCURATOR_PJRT=ON` in the CMake configuration below.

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
For Kokkos Serial, add `-D PKG_KOKKOS=ON -D Kokkos_ENABLE_SERIAL=ON` to
the CPU configuration in a fresh build directory.

For a Kokkos CUDA build select the architecture for your GPU. The example
below targets Blackwell SM120 and enables the native descriptor executors,
which require CUDA-enabled PyTorch and a matching CUDA toolkit. For **JAX
on GPU** you can use CPU LibTorch and set `-D CURATOR_NATIVE_CUDA=OFF`.
Keep Kokkos CUDA, ML-IAP, Python, GPU-enabled JAX and CuPy available.
Use a fresh build directory.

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

With Curator's JAX extra installed, verify a complete export and simulation
for every supported JAX family. Use the Python path above for the embedded
interpreter. The tests compare to an independent CPU JAX calculation.

```bash
CUDA_VISIBLE_DEVICES="" JAX_PLATFORMS=cpu CURATOR_TEST_LAMMPS_JAX=cpu \
  python -m pytest -q test/mliap/test_lammps_jax.py test/mliap/test_jax_lammps_mpi.py
```

For the GPU check, select one idle device and run the tests serially.
The pytest process stays on CPU. Each LAMMPS child selects CUDA.

```bash
CUDA_VISIBLE_DEVICES=0 JAX_PLATFORMS=cpu CURATOR_TEST_LAMMPS_JAX=gpu \
  CURATOR_LAMMPS_EXECUTABLE="$PWD/build/lmp-gpu/lmp" \
  XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_CLIENT_MEM_FRACTION=0.3 \
  python -m pytest -q test/mliap/test_lammps_jax.py
```

To check the CUDA buffer lifetimes independently of LAMMPS, run the
following test separately. It alternates the default stream and two
nonblocking streams, grows and reuses buffers, and checks the force
arrays only after all 40 calls for each precision.

```bash
CUDA_VISIBLE_DEVICES=0 JAX_PLATFORMS=cuda CURATOR_TEST_CUDA=1 \
  XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_CLIENT_MEM_FRACTION=0.3 \
  python -m pytest -q test/mliap/test_jax_cuda_buffers.py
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
