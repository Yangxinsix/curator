# Benchmark Curator inference

Run from the checkout root with Curator, CUDA PyTorch, a compatible CUDA
toolkit and Ninja installed. Use a trusted FP32 `NeuralNetworkPotential`
exported with `curator-deploy --python-object`. The supported native profiles
are [ACE, CACE, DPA4C Nano, MTP and NEP](../../docs/descriptor_training.md).
The examples assume a periodic atomic LAMMPS data file in metal units. Replace
`Li O P Fe` with the elements in ascending LAMMPS type-ID order.

## Before each CUDA run

Check `nvidia-smi` for other compute processes and available memory. Use one
visible GPU, one process and one model at a time. On a shared 24 GiB desktop,
cap the process at 55% or 13 GiB, whichever is lower, and leave at least
8–10 GiB free. Monitor total usage and stop the run and any queued work on
OOM, a sluggish desktop or usage approaching 18 GiB.

```sh
export CURATOR_GPU_FRACTION=0.45
export CURATOR_CUDA_MEMORY_FRACTION=0.45
```

The first limit applies to Torch replay and the second to Torch or LibTorch
inside LAMMPS. Lower them if needed. Kokkos and other CUDA allocations can
fall outside these limits. The LAMMPS helper only prepares and reads files.
You control the actual launch, monitoring and shutdown.

## Replay a fixed neighbor list

```sh
python -m scripts.benchmarks.descriptor_runtime model.pth atoms.data \
  --specorder Li O P Fe --backend both --mode all --warmup 10 --steps 100 \
  --output replay.json
```

For ASE input, replace `atoms.data --specorder Li O P Fe` with
`frames.traj --frames 4`. Keep the cell, atom order and periodicity fixed.
The inferred skin covers twice the largest minimum-image displacement from
frame zero. An explicit `--skin` in Å must cover the same motion.

`--backend both` runs `native` and the Torch autograd `reference` serially.
Compare `max_abs_difference` for total energy, force components and virial
components before interpreting speed. Both paths update geometry, apply
FP32 calibration and accumulate in FP64. With `--neighbors exact` (the
default), a positive skin triggers compaction on each call. `--neighbors full`
reuses the entire candidate list. Both enforce the descriptor cutoffs.
NEP uses explicit int32 rows. The other descriptors use int64 CSR. Native
kernels return edge gradients and skip the atomic force scatter, which
the harness measures separately. CACE runs the atomic network in Torch
and obtains descriptor gradients with autograd.
Pass the **same** explicit skin, for example `--skin 0.3`, in both runs.
Without it, full mode reserves at least 0.3 Å and exact mode uses the minimum
required by the frames. Do not start with coincident atoms. Edges excluded
at list construction cannot reappear on later frames.
The timed loop excludes compilation, initial transfers, list construction,
integration, communication and LAMMPS write-back.

| Replay mode | Work per step |
| --- | --- |
| `ef` | Device energy sum and force scatter |
| `virial` | Also form a 3 × 3 device virial |
| `pressure` | Also read configurational pressure in bar on the host, excluding kinetic pressure |

In `results.<backend>.timings.<mode>`, `wall_ms_per_step` includes the final
synchronization. `cuda_event_ms` reports median and P95 of single-step stream
intervals, including launch gaps. `host_submit_ms` includes Python and any
synchronous reads. Peak allocated and reserved bytes refer to the Torch allocator.

## Compare LAMMPS paths with the same CUDA kernels

Use a [Curator-enabled LAMMPS build](../../interface/SPACK_INSTALL_LAMMPS_CURATOR.md)
with native CUDA, Kokkos and Python ML-IAP. Start with two empty run directories.
The ML-IAP control re-exports the supplied model and checks the CDESC bytes,
including calibration, against the package. Both paths call the same CUDA edge
kernels. The [control](descriptor_mliap.py) retains Python graph preparation,
validation and ML-IAP write-back. Current bridges honor LAMMPS energy flags
and reduce global energy in FP64 when requested.

```sh
curator-deploy model.pth --device cpu --target lammps --backend native_cuda \
  --element-types Li O P Fe --no-reference-fallback --target-path package
python -m scripts.benchmarks.lammps_runtime native prepare package atoms.data \
  --mode production --warmup 100 --windows 15 --steps 100
python -m scripts.benchmarks.lammps_runtime control prepare package atoms.data \
  --mode production --warmup 100 --windows 15 --steps 100 --control model.pth
```

Run once with `run=native`. After the process exits, recheck the GPU and
repeat with `run=control`. Keep the checkout on the embedded Python search
path so it can load the control. Check `stdout.log` for `native_cuda` in the
native run and `mliap/kk` in the control.

```sh
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
run=native
(cd "$run" && lmp -k on g 1 -sf kk -pk kokkos neigh half newton on \
  -in bench.in > stdout.log 2>&1)
python -m scripts.benchmarks.lammps_runtime "$run" summarize > "$run/summary.json"
```

Keep `--temperature` (K), `--timestep` (ps), `--skin` (Å) and output mode
identical. Each run integrates NVE with the same velocity seed.

| LAMMPS mode | Output schedule |
| --- | --- |
| `production` | Thermodynamics with pressure every 100 steps and sorted atom dumps every 200 |
| `ef` | Potential energy every step |
| `pressure` | Potential energy and six pair-pressure components every step |
| `drift` | Thermodynamics every 10 steps and a sorted geometry snapshot every 500 steps |

Window boundaries can add thermo records. `summarize` reads `settings.json`
and `log.lammps`. It discards the warmup loop for timing, divides each remaining
loop time by its step count and reports the median and P95 of **window averages**
in ms/step. LAMMPS timer sections can overlap. In `production` and `drift`,
the `nve` statistics use distinct logged steps from step zero, including
warmup. They report sampled total energy changes in eV/atom and a fitted
slope in eV/atom/ps. Check the initial, final and extreme temperatures in
`nve.temperature_K`. A model can conserve energy and still allow atoms
to collapse onto each other.

For `drift`, keep `geometry.dump` in the run directory. The summary gives
the smallest sampled periodic distance within the model cutoff and its
step under `contacts`. A null distance means that no pair was found
inside that radius. Sampling can miss a transient between dumps. Check
the trajectory and the expected distances for your material separately
before using any benchmark potential for science.

## Single-node multi-GPU checks

The [MPI driver](lammps_multigpu.py) uses only the Python standard library
and a [native descriptor export](../../interface/README.md).
Use a LAMMPS data file in metal units with consecutive atom IDs, masses and
types in manifest order. The following dry run prepares the input decks and
`plan.json` in a new directory. It does not start LAMMPS.

```bash
launcher='mpirun -n {ranks} lmp -k on g {ranks} -sf kk -pk kokkos neigh half newton on gpu/aware off'
python -m scripts.benchmarks.lammps_multigpu --command "$launcher" \
  --model package/model.json --data atoms.data --out plan --mode both --ranks 1 2 4
```

Run the next example **inside an allocation on one cluster node with four
distinct GPUs** visible to every rank. Adjust the launcher to the MPI
installation. With per-rank GPU masking, replace `g {ranks}` with `g 1`.
For two GPUs pass `--ranks 1 2`. Include the one-rank baseline.

```bash
launcher='mpirun -n {ranks} lmp -k on g {ranks} -sf kk -pk kokkos neigh half newton on gpu/aware off'
CURATOR_DESC_NEIGHBORS=exact python -m scripts.benchmarks.lammps_multigpu \
  --confirm-cluster-job --command "$launcher" --model package/model.json \
  --data atoms.data --out measured --mode both --ranks 1 2 4 \
  --warmup 60 --steps 60 --windows 9 --skin 0.3
python -m scripts.benchmarks.lammps_multigpu --summarize measured
```

- `--mode check` runs a short NVE trajectory with sorting, plus a separate
  forced migration across a processor boundary and a periodic face with
  initially empty partitions. The driver checks global and per-atom energy
  and virial, forces and unwrapped positions against the one-rank run. It
  checks initial velocities and reports later differences. It also verifies
  the rank grid and physical GPU identifiers in the logs.
- `--mode scale` holds the total number of atoms fixed. Each timing is a loop
  duration divided by its step count. P50 and P95 summarize measured windows
  after warmup. Speedup divides the one-rank median by the current median.
  Use a larger input for scaling when the small correctness case would be
  dominated by communication. Keep the starting data, skin, outputs and
  number of steps identical when comparing implementations.
- `--mode both` runs all three inputs. The driver returns a nonzero status
  on a failed comparison. `--summarize` recomputes the results from saved
  logs and dumps without invoking MPI or reading the original model.

## Optional native LAMMPS diagnostics

The native executor defaults to `CURATOR_DESC_NEIGHBORS=exact` and
compacts active directed edges on the GPU. Use `full` to reuse candidate
rows until the next rebuild. The optional `auto` heuristic chooses `full`
when the maximum neighbor radius is at most 1.05 times the descriptor
cutoff and `exact` otherwise. With zero skin and no larger pair cutoff,
all three modes take the same fast path. Inspect
the actual rows with `CURATOR_DESC_REPORT_NEIGHBOR_STATS=1`. Multi-rank
edge statistics describe rank zero.

Set a switch to `1` for a separate diagnostic run and unset it before timing.
The first three switches write JSON records to standard output.

| Switch | Effect |
| --- | --- |
| `CURATOR_DESC_REPORT_MEMORY` | Report descriptor buffers and weights in bytes |
| `CURATOR_DESC_REPORT_NEIGHBOR_STATS` | Report edge counts, topology rebuilds and compactions |
| `CURATOR_DESC_PROFILE_STAGES` | Synchronize each call and report stage means including setup and warmup. Topology time is per rebuild |
| `CURATOR_DESC_BENCHMARK_DEVICE_VIRIAL` | In `ef` mode, add a device-only virial reduction without requesting host pressure |
| `CURATOR_DESC_SYNC_SWAPS` | Force the original fence after each single-rank `atomic/kk` reverse swap |
| `CURATOR_MTP_SERIAL` | Disable the cooperative MTP row kernel for comparison |

For a separate PaiNN ML-IAP package, omit `--control`. Compare the default
with `CURATOR_PAINN_SINGLE_RANK=1` (fold periodic ghosts on eligible single-rank
models) and `CURATOR_PAINN_FUSED=1` (Triton messages for eligible FP32 inference).
Test each switch independently before combining them. Unsupported inputs may
fall back to the regular path.
