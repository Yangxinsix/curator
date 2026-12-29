# Run a Curator JAX potential through PJRT

`pair_style curator/pjrt` uses one CUDA GPU per LAMMPS rank. Start with
[one GPU](#run-on-one-gpu) or enable [MPI](#run-with-mpi) for multiple GPUs.
LAMMPS runs the neighbor list and integrator on the host. A C++ adapter sends a
packed graph to the [PJRT plugin](https://openxla.org/xla/pjrt) and
accumulates the returned energy derivatives into LAMMPS forces and virials.
The standalone build runs without Python, LibTorch, Kokkos, CuPy or ML-IAP.
The GPU still needs its driver, a compatible CUDA runtime and the plugin.

Use a single-domain JAX PaiNN, MACE, NequIP, Allegro, eSEN, DPA4C, MTP or NEP
checkpoint trained with a full neighbor list. FP32 and FP64 follow the
weights. Direct force heads, QEq, uncertainty, ensembles and capped training
lists are unsupported. For CPU inference or variable capacities, see the
[ML-IAP JAX adapter](../README.md#jax-on-cpu-or-one-gpu).

## Build standalone LAMMPS

Start in the Curator source checkout with a fresh Linux LAMMPS tree.
The tested release is `stable_22Jul2025_update3`. Building needs C++17,
CMake, a Python interpreter for installation and configuration, and the
OpenSSL development headers. For direct CUDA stream transfers, also install
the CUDA toolkit and CMake 3.17 or newer. Set `LAMMPS_SRC` to the LAMMPS
checkout root and `CUDA_HOME` to the toolkit root.

```bash
python interface/install_lammps.py --pjrt-only "$LAMMPS_SRC"
cmake -S "$LAMMPS_SRC/cmake" -B build/lammps-pjrt \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_STANDARD=17 \
  -DBUILD_MPI=OFF -DBUILD_OMP=OFF -DBUILD_SHARED_LIBS=OFF \
  -DPKG_CURATOR=ON -DCURATOR_PJRT_ONLY=ON \
  -DCURATOR_PJRT_CUDA=ON -DCUDAToolkit_ROOT="$CUDA_HOME"
cmake --build build/lammps-pjrt --target lmp --parallel 4
export LMP_PJRT="$PWD/build/lammps-pjrt/lmp"
"$LMP_PJRT" -h | grep -F curator/pjrt
```

With `CURATOR_PJRT_CUDA=ON`, the C++ host compiler uses the CUDA runtime
headers and links `libcudart`. The log reports `transfers cuda_stream`.
The plugin must support PJRT's stream extension. Omit both options on
the last CMake line for the portable build without a CUDA SDK. That
build uses the PJRT host transfer API and reports `transfers pjrt_host`.
Both use the same CUDA plugin, payload and input file.

The small installation skips all upstream ML-IAP and Kokkos patches.
To add this style to a [full Curator build](../README.md#build-lammps),
use the full installer and add `-DCURATOR_PJRT=ON` and optionally
`-DCURATOR_PJRT_CUDA=ON` to its existing CMake options. Keep Kokkos disabled at run time when using this style.

## Export on CPU

From the checkout root after the [JAX quick start](../../docs/jax.md),
export a model for the example 28-atom cell. A run directory selects its
best checkpoint. A specific `.npz` file also works.

```bash
CUDA_VISIBLE_DEVICES="" JAX_PLATFORMS=cpu curator-deploy runs/jax-painn \
  --target lammps --backend pjrt --element-types Li O P Fe \
  --max-atoms 32 --max-edges 2048 --target-path runs/lammps-pjrt
curator-inspect model runs/lammps-pjrt/model.json
```

The example capacities are for one rank. Choose limits that cover the
largest partition at any step, including atom migration and compression.

| Capacity | One rank | Multiple ranks |
| --- | --- | --- |
| `--max-atoms` | Owned atoms. Periodic images use their owner's index. | Owned **plus all ghost atoms** on each rank, including periodic copies. |
| `--max-edges` | All directed edges inside the cutoff. | Directed edges inside the cutoff whose center is owned by that rank. |

Count each periodic image, including self-images. A pair contributes both
directions when both centers belong to the rank. Neighbors in the skin
outside the model cutoff use no edge slots. Oversizing increases GPU work
and transfer volume. Exceeding either limit stops the calculation. Export
again with larger capacities.

The exporter merges LoRA into EMA weights and freezes the parameters and
calibration into [StableHLO](https://openxla.org/stablehlo/compatibility)
with highest matrix multiplication precision. Keep `model.json` and both
content-addressed `.mlirbc` files together. One rank uses `payload`.
Multiple ranks require `runtime.mpi=true` and use `halo_payload`. The exporter
records the largest packed feature width in `halo_payload.max_width` so LAMMPS
can allocate communication buffers before the first timestep. Earlier
single-payload exports still run on one rank. Re-export them to enable MPI.
Only load trusted models and plugin binaries.

## Run on one GPU

Tested with JAX, jaxlib and `jax-cuda12-pjrt` 0.12.1. Use a matching CUDA
plugin with PJRT C API 0.118 or a compatible newer minor. Avoid the 0.12.0
CUDA plugin because its [GEMM fusion regression](https://github.com/openxla/xla/pull/51630)
can affect force derivatives. With the matching wheel installed, locate
the shared object once on the build or deployment host.

```bash
export CURATOR_PJRT_PLUGIN="$(python -c 'from importlib.metadata import distribution
print(distribution("jax-cuda12-pjrt").locate_file("jax_plugins/xla_cuda12/xla_cuda_plugin.so").resolve())')"
test -f "$CURATOR_PJRT_PLUGIN"
export CUDA_VISIBLE_DEVICES=0 XLA_CLIENT_MEM_FRACTION=0.10
```

Alternatively set `CURATOR_PJRT_PLUGIN` to an absolute path on the compute
node. The CUDA libraries must be visible to the plugin. With a system
toolkit you may need `XLA_FLAGS=--xla_gpu_cuda_data_dir=/path/to/cuda`.
The client uses the BFC allocator with preallocation off and defaults
to 10% of device memory. The fraction limits the model allocator. CUDA
contexts, compilation and driver allocations can require additional memory.
The stream build also allocates two fixed device input buffers outside
the BFC allocator, one for the int32 graph and one for the FP32 or FP64
edge displacements.

To run directly, save the following as `in.pjrt` in the checkout root
alongside a metal-unit `system.data` in Li, O, P, Fe type order. Run
`"$LMP_PJRT" -in in.pjrt` without `-k` or `-sf kk`.

```lammps
units metal
atom_style atomic
boundary p p p
newton on
read_data system.data
pair_style curator/pjrt
# Source is the JAX quick-start LiFePO4 checkpoint exported above.
pair_coeff * * runs/lammps-pjrt/model.json Li O P Fe
neighbor 0.5 bin
neigh_modify every 1 delay 0 check yes
thermo_style custom step temp pe etotal press
thermo 1
timestep 0.00001
fix motion all nve
run 3
```

The model compiles during `pair_coeff`. The same executable handles changing
neighbor counts, empty edge lists and atom sorting within its capacities.
Use positive, unique atom IDs, `atom_style atomic`, `units metal`,
`newton on` and all pair interactions with no exclusions. Reapply the
pair style and coefficients after `read_restart`. The quick-start model
and short timestep are for testing the interface.

To generate the example system and input automatically, use the Python
launcher. It selects `curator/pjrt` from the manifest and runs the same
standalone executable.

```bash
(
  cd example/simulate/lammps
  curator-simulate cfg=simulate.yaml model_path=../../../runs/lammps-pjrt \
    run_path=../../../runs/lammps-pjrt-smoke \
    "++simulator.engine.command=$LMP_PJRT"
)
grep -F 'Curator selected backend: pjrt' runs/lammps-pjrt-smoke/lammps.log
```

## Run with MPI

Use MPI 3 or newer, the CUDA toolkit and a PJRT plugin with the stream and
GPU custom call extensions. Reapply the current installer. Configure a
separate build using the JAX headers that contain `xla/ffi/api/ffi.h`.

```bash
python interface/install_lammps.py --pjrt-only "$LAMMPS_SRC"
cmake -S "$LAMMPS_SRC/cmake" -B build/lammps-pjrt-mpi \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_STANDARD=17 \
  -DPKG_CURATOR=ON -DCURATOR_PJRT_ONLY=ON -DBUILD_MPI=ON \
  -DCURATOR_PJRT_CUDA=ON -DCUDAToolkit_ROOT="$CUDA_HOME" \
  -DCURATOR_PJRT_HALO=ON \
  -DCURATOR_XLA_INCLUDE_DIR="$(python -c 'from jax import ffi; print(ffi.include_dir())')"
cmake --build build/lammps-pjrt-mpi --target lmp --parallel 4
```

Set `CURATOR_PJRT_PLUGIN` as [above](#run-on-one-gpu). Use
`pair_style curator/pjrt` and `comm_style brick`. All ranks must read
the same manifest and [payloads sized for every partition](#export-on-cpu).
Leave Kokkos disabled. On a cluster node with two GPUs assigned to the job, run

```bash
mpirun -np 2 build/lammps-pjrt-mpi/lmp -in in.pjrt
```

Keep the scheduler's device mask for this run. With multiple visible
GPUs, each process selects a GPU by its node-local MPI rank.
If the launcher exposes only its assigned GPU, the process uses device
zero within that mask. Ranks on a node must have distinct physical GPUs.

The neighbor list covers one model cutoff. Ranks refresh ghost features
between message layers and return gradients in reverse order. Only owned
atoms contribute energy. XLA FFI stages exchanged rows through host
memory for LAMMPS communication. CUDA graph capture cannot span these
calls. Multi-GPU scaling has yet to be measured. Check energy, forces
and pressure against a one-rank run before benchmarking.

## Compare with Kokkos

Set `LMP_KK` to the matching Curator Kokkos CUDA executable with the
[patched ML-IAP bridge](../README.md#jax-on-cpu-or-one-gpu), JAX and CuPy.
Both executables must use the same CUDA PJRT release. Run with one idle
GPU. Choose a new directory for each benchmark. For the stream build,
run the following from the Curator source checkout.

```bash
python -m benchmarks.lammps_pjrt --checkpoint runs/jax-painn \
  --data runs/lammps-pjrt-smoke/system.data --elements Li O P Fe \
  --kokkos "$LMP_KK" --pjrt "$LMP_PJRT" --replicate 2 2 2 \
  --tilt 0.44 0.27 -0.21 --timestep 0.0001 --transfers cuda_stream \
  --trials 4 --warmup 150 --blocks 5 --steps 100 \
  --output runs/compare-pjrt-224
```

Use `--transfers pjrt_host` for the portable build. The benchmark freezes
the Kokkos deployment's weights and calibration into the PJRT package.
It matches the first Kokkos run's padded shape and checks for extra JIT
compilations. Launches alternate in pairs, one process at a time. For a
same-binary comparison, pass the path of a full build with both styles to
both `--kokkos` and `--pjrt`. The script enables Kokkos only on its runs.

The timed blocks use `run ... pre no` to preserve neighbor displacement
history across block boundaries. Each block includes the NVE integrator,
any neighbor list rebuilds and one final thermodynamic output. Dumps are
outside the timed loops. `--rebuild` forces neighbor construction every
step. `results.json` records per-block times and neighbor counts, the time
from pair configuration through `run 0`, and total process wall time,
including diagnostic checks. Throughput is the median of per-process
medians after warm-up. The summary reports both the ratio of those rates
and each paired ratio. Initial cell, positions, energy, forces and
pressure must agree. Final trajectory differences are reported separately.

This is an end-to-end comparison of two LAMMPS execution paths. The
Kokkos route builds the graph on the GPU and shares device buffers with
the Python adapter. The standalone route copies two packed inputs to the
device and one packed output back on every force call. Transfer cost
grows with capacity, and the faster path can depend on system size.
In the stream build, the plugin sees fresh views of reusable CUDA
allocations. The runner orders the result copy after execution on the
plugin's external stream and checks the execution event before returning.
There is still a host-device round trip each step.

## Implementation and attribution

- [pjrt.py](../../curator/backends/jax/lammps/pjrt.py) reuses the JAX
  [edge derivative kernel](../../curator/backends/jax/lammps/kernel.py).
  Curator ABI 1 takes an int32 vector with live counts, atomic numbers
  and interleaved endpoints, plus a real array of Cartesian edge vectors.
  The flat result contains atomic energies followed by edge derivatives.
- [pair_curator_pjrt.cpp](pair_curator_pjrt.cpp) owns the LAMMPS callbacks.
  [curator_pjrt_graph.h](curator_pjrt_graph.h) folds periodic images by ID
  on one rank and retains ghost rows with MPI. It preserves image coordinates
  for virials and validates results before force and energy writeback.
- [XLA FFI handlers](curator_pjrt_halo.h) pass feature rows to the
  [MPI adapter](curator_pjrt_mpi.h). The LAMMPS thread handles
  [brick communication](../distributed/curator_halo.h).
- [curator_pjrt.cpp](curator_pjrt.cpp) loads the plugin with `dlopen`,
  compiles once and manages buffers and completion events. It uses
  [OpenXLA's compile options](https://github.com/openxla/xla/blob/97b8433b3ed82b78b742f751d2c7f510e5d78d25/xla/pjrt/proto/compile_options.proto)
  for one replica and one partition.
- [curator_pjrt_cuda.h](curator_pjrt_cuda.h) manages the optional CUDA
  stream transfers. [curator_pjrt_api.h](curator_pjrt_api.h) provides
  common error handling and PJRT handle lifetimes.
- [pjrt_c_api.h](pjrt_c_api.h), the [GPU extension](pjrt_c_api_gpu_extension.h)
  and the [stream extension](pjrt_c_api_stream_extension.h) come from
  [OpenXLA 97b8433](https://github.com/openxla/xla/blob/97b8433b3ed82b78b742f751d2c7f510e5d78d25/xla/pjrt/c/pjrt_c_api.h)
  under [Apache 2.0](LICENSE.openxla). The local C++ macro qualifies
  callback types for GCC without changing the C ABI. Both extension headers
  include the adjacent C API header.
