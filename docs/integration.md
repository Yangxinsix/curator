# Training, data and deployment checks

The standard PaiNN example still uses the Torch backend, the Native CPU
neighbor list, the 5 Å cutoff and variable-length batches. The JAX backend,
static topology cache, padded batches, batched cell list and native MTP kernels
are independent options. The choice of equivariant wrapper stays in
`wrapper.backend`.

## Run the two CPU examples

From a source checkout, install the extras needed for the checks you want.
The base package retains its Torch dependency. By default the JAX runner and its
input pipeline import neither Torch nor Lightning. See the [optional logging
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
| Checkpoints | `model_path.mode=model` keeps learned calibration. `weights` initializes the configured target for transfer. `resume` restores Lightning state and requires a completed accumulation window. Run directories and automatic CPU exports refer to the current trainer's best checkpoint. |
| [JAX](jax.md) | Set `training_backend=torch` and load a matching Torch checkpoint to return to Lightning. JAX supports seven native representations, QEq, fine-tuning, distillation, stress, virial, multiple domains and local data parallelism. Exchange standard single-domain PaiNN weights with the conversion CLI. Resume on the original backend. |
| [Batched neighbors](batched_neighbors.md) | Use `neighbor_list="Native"` for the reference. Test candidate limits, periodic geometry and the optional skin on the target workload before enabling reuse. |
| [MTP and NEP](descriptor_training.md) | Select `model.representation.inference_backend=reference`. Explicit native requests reject unsupported combinations. NEP uses the Torch reference. The MTP CUDA path needs independent device validation. |
| [Selection and simulation](selection_and_branch_inventory.md) | Fixed-budget selection, ASE and ordinary exports remain available. The inventory records the extracted KME, Agent and LAMMPS components and research code kept separately. |
| [MCP runtimes](../runtimes/README.md) | Install the MCP extra only where needed. Give each request a fresh output directory. Host execution needs no separate project. Use a source checkout for isolated uv projects. |

## Validation environments

The CPU workflow runs the regression suite, training, export, a coordinate
finite difference, an ML-IAP edge-force comparison and a full checkpoint
versus TorchScript evaluation. A separate job installs JAX and Optax. A
manual CUDA workflow needs an idle self-hosted runner with CUDA-enabled
Torch, a matching compiler and a single visible GPU. It runs the directed
edge test and MTP mixed derivative tests serially. CPU and offline builds
cannot establish GPU accuracy, latency or peak memory. Python ML-IAP checks
do not run a LAMMPS or MPI job.
