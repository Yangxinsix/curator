# Training, data and deployment checks

The standard PaiNN example still uses the Torch backend, the Native CPU
neighbor list, the 5 Å cutoff and variable-length batches. The JAX backend,
static topology cache, padded batches, batched cell list and native MTP kernels
are independent options. The choice of equivariant wrapper stays in
`wrapper.backend`.

## Run the two CPU examples

From a source checkout, install the extras needed for the checks you want.
The base package includes Torch. The JAX preset uses Lightning CSV logging
and the configured validation metrics by default. Configuration checks and
JAX data loading remain independent of these imports. See the [logging
settings](jax.md#lightning-loggers-callbacks-and-metrics).

```sh
python -m pip install -e '.[jax,selection,mcp]' pytest
export CUDA_VISIBLE_DEVICES='' JAX_PLATFORMS=cpu OMP_NUM_THREADS=1
python -m pytest -q test
cd example/train
curator-train cfg=bucketed.yaml
curator-train cfg=jax.yaml
cd ../..
```

Both configurations read [the same frame IDs](../benchmarks/lifepo4_split.json).
The examples are small functional checks. The Torch example accumulates two
microbatches per step across two epochs. The JAX example takes one step per
batch for one epoch. Both perform eight updates. Independent random
initializations and different grouping make their training curves unsuitable
for numerical parity checks.

The Torch run writes `runs/bucketed/manifest.json`, `split.json`, `config.yaml`,
`training.log`, checkpoints in `model_path/` and an automatically exported
`compiled_model.pt`. The JAX run writes `runs/jax-painn/manifest.json`,
`split.json`, `config.yaml`, `train.log`, `metrics.json` and two NPZ checkpoints
in `checkpoints/`. The manifests include the source revision when the checkout
or wheel provides one. Supply `CURATOR_GIT_COMMIT` when building from a
source archive without Git metadata.

## Read a training result

Use `manifest.json` for both engines. The `training` section has schema
version 1. Older top-level fields remain available. For example, run the
following from the repository root after the two examples.

```python
import json
from pathlib import Path

for name in ("bucketed", "jax-painn"):
    run = Path("runs") / name
    record = json.loads((run / "manifest.json").read_text())["training"]
    print(name, record["status"], record["progress"], record["monitor"])
    for key, path in record["artifacts"].items():
        if path:
            print(key, run / path)
```

| Field under `training` | What to check |
|---|---|
| `engine`, `status`, `resumable` | Engine, lifecycle status and availability of a restart point. A checkpoint can exist while a job is still running. |
| `progress` | One-based epoch, consumed batches, real optimizer updates, native global step, eligible validation count and eligibility of the latest result. Historical counters can be unknown. |
| `domains`, `units`, `metrics` | Domain weights, output units and current validation scalars. |
| `monitor`, `early_stopping` | Ranking rule, current and best values, winning validation, and patience state. Physical monitors include units and valid component count. |
| `reporting`, `artifacts` | Logger and metric settings plus paths to configuration, native log, available metrics, best and last checkpoints. Paths inside the run are relative. |

Use [the same physical monitor](jax.md#choose-a-validation-monitor) to
compare across domains. Historical `val_total_loss` retains each backend's
objective reduction. The temporary `curator-tmptrain` command publishes a
best model only. It cannot resume optimizer state.

## Resume and compare validation results

For Torch use `model_path: {mode: resume, path: /path/to/run}`. For JAX the
same mapping works, as does `jax.resume=/path/to/run`. Use the original
configuration and increase the cumulative epoch or step limit. A Torch
restart between validations uses the latest available restart file.
After an interruption before a manifest is written, Torch looks for
`last.ckpt` and Lightning's versioned variants first.

The default Torch preset updates `last.ckpt` at eligible checkpoints, even
when the validation score ties or gets worse. The best checkpoint remains
available for evaluation. When building your own Lightning trainer, use
`curator.train.callbacks.ModelCheckpoint(save_last=True, monitor="val_total_loss")`
for this behavior. Custom Lightning checkpoint callbacks keep their own
save rules. Only resume from trusted Curator files. Full Torch checkpoints
contain Python model objects as well as weights and optimizer state.

The ordinary single-process Torch loader records the iterator and CPU
random state. On resume it replays sampler indices, including short domains
that cycled, without loading skipped frames. This does not capture private
random state in user-defined worker transforms. Distributed validation masks
replicas used only to equalize the lengths of the per-rank loaders.

For dense Hessians the two atoms in a matrix entry must belong to the same
structure. Cross-structure padding no longer lowers the loss or physical
error in a multi-structure batch. Historical scores that included those
zeros should be recomputed before comparison.

## Learning rate schedules

The default `task.scheduler_interval=auto` preserves the engine's existing
schedule. To control exponential decay independently of the validation
frequency, use `task/scheduler=exponential task.scheduler_interval=step`
or `task/scheduler=exponential task.scheduler_interval=epoch`. Both engines
count optimizer updates after gradient accumulation for `step`. A window
with no weighted labels leaves the rate unchanged.

Use `task/scheduler=reduce_on_plateau task.scheduler_interval=validation`
with a recorded `task.scheduler_monitor` to react to fresh validation metrics.
The JAX engine validates once per completed epoch. A partial epoch saved
at the step limit does not advance the epoch or plateau schedule. Keep the
same interval when resuming. The learning rate monitor's logging interval
only affects reporting.

## Compare the same weights

Run the following in a fresh checkout with the CPU environment above. The
reference command deserializes a full Lightning checkpoint. Only use a
checkpoint you trust. The script checks the quickstart geometry, not
arbitrary architectures or datasets.

```sh
(cd example/train && curator-train cfg=config.yaml data.split_file=../../benchmarks/lifepo4_split.json)
python -m benchmarks.reference_batch example/LiFePO4.traj benchmarks/lifepo4_split.json \
  runs/train/model_path/best_model_*.ckpt runs/reference
python -m benchmarks.padded_painn runs/reference --output runs/padding.json --compile
python -m benchmarks.jax_parity runs/reference --output runs/parity.json
python -m benchmarks.torch_resume --output runs/resume.json
python -m benchmarks.jax_steps --output runs/jax-steps.json
```

Use a single checkpoint path if the run contains more than one best file.
The reference contains coordinates, cell, per-axis periodicity, directed
edges and integer shifts, target masks and calibrated weights. The parity
check replays the 20 structures and compares energy, forces, normalized loss,
parameter gradients and one clipped AdamW step on the first pair. The
padding check covers all ten pairs. Its Dynamo eager backend measures
capture and graph reuse. Gradient calls and data-dependent control flow
can still split the graph.

## Compatibility and rollback

| Area | Behavior and recovery |
| --- | --- |
| [Calibration and data formats](data-compatibility.md) | Use the explicit comparison command before upgrading a legacy model. Keep original artifacts. A scalar-PBC database cannot recover partial periodicity. Rebuild from the source trajectory. |
| [Loader and sampler](data-cache.md) | To restore ordinary batches, remove `cache_dir`, `cache_topology`, `micro_padding`, bucket settings and atom/edge budgets. A capacity error requires a larger bucket. `max_neighbors` changes the graph. |
| Training objectives | Losses count valid observations separately per target. Sample and domain weights affect the numerator. Missing components, dummy items and repeated DDP tail batches contribute no observations. A window with no labels makes no optimizer or EMA update. Save on optimizer boundaries for exact resume. |
| Checkpoints | `model_path.mode=model` keeps learned calibration. `weights` initializes the configured target for transfer. `resume` restores Lightning state and requires a completed accumulation window. Evaluation and automatic CPU export prefer ranked weights. A resume directory selects the recorded last checkpoint. |
| [JAX](jax.md) | Set `training_backend=torch` and load a matching Torch checkpoint to return to Lightning. JAX supports seven native representations, QEq, fine-tuning, distillation, stress, virial, multiple domains and local data parallelism. Exchange standard single-domain PaiNN weights with the conversion CLI. Resume on the original backend. |
| [Batched neighbors](batched_neighbors.md) | Use `neighbor_list="Native"` for the reference. Test candidate limits, periodic geometry and the optional skin on the target workload before enabling reuse. |
| [Local descriptors](descriptor_training.md) | ACE, CACE, DPA4C Nano and Small, MTP and NEP offer opt-in CUDA paths in eager Torch. Select `model.representation.inference_backend=reference` for Torch autograd. Explicit native requests reject unsupported combinations. Validate energy and force training at a nonzero learning rate before switching. |
| [LAMMPS](../interface/README.md) | Export with `--target lammps`. ML-IAP is the default. Native CUDA packages for ACE, CACE, DPA4C Nano, MTP and NEP include the reference payload unless disabled. Check the selected backend in the log. |
| [Selection and simulation](selection_and_branch_inventory.md) | Fixed-budget selection, ASE and ordinary exports remain available. The inventory records the extracted KME, Agent and LAMMPS components and research code kept separately. |
| [MCP runtimes](../runtimes/README.md) | Install the MCP extra only where needed. Give each request a fresh output directory. Host execution needs no separate project. Use a source checkout for isolated uv projects. |

## Validation environments

The CPU workflow runs the regression suite, training, export, a coordinate
finite difference, an ML-IAP edge-force comparison and a full checkpoint
versus TorchScript evaluation. A separate job installs JAX and Optax. A
manual CUDA workflow needs an idle self-hosted runner with CUDA-enabled
Torch, a matching compiler and a single visible GPU. It runs the directed
edge test, descriptor training and edge replay checks and fused PaiNN tests
serially. To run a real CPU LAMMPS or multi-rank integration test, set
`CURATOR_LAMMPS_EXECUTABLE`, `CURATOR_LAMMPS_PYTHONPATH` and
`CURATOR_LAMMPS_MPIEXEC` as described in the [build guide](../interface/README.md#build-lammps).
The [benchmark guide](../scripts/benchmarks/README.md) separates model
replay from timed MD steps and pressure output.
