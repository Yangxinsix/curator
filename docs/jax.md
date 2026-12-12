# Training PaiNN with JAX

Use `training_backend: jax` in the input YAML or `training_backend=jax` on the
training command line. Torch remains the default. The JAX backend trains
single-domain PaiNN on energies and conservative forces using JAX autodiff
and Optax. It supports one device and one energy head. CURATOR retains its
Torch dependency, and JAX training runs independently of Lightning.

## First run on CPU

Start at the checkout root in your Python environment. The JAX extra is
installed separately from `.[all]`.

```bash
python -m pip install -e '.[jax]'
export CUDA_VISIBLE_DEVICES="" JAX_PLATFORMS=cpu
cd example/train
curator-train cfg=jax.yaml
run=../../runs/jax-painn
cat "$run/train.log"
```

The [example YAML](../example/train/jax.yaml) selects [16 training and four
validation structures](../benchmarks/lifepo4_split.json) from LiFePO₄. The
last log entry should show `"step": 8` and `"complete": true`. Check
`manifest.json` for `"backend": "jax"`, the actual device and the batch
shapes. Run the remaining commands from `example/train`. Relative paths use
your working directory. Give each fresh run a new directory to avoid
replacing logs and checkpoints.

## Choose a configuration

| Goal | Input YAML | Settings to change |
|---|---|---|
| Reproduce the included example | [jax.yaml](../example/train/jax.yaml) | Leave the fixed frame IDs and bucket in place. |
| Train on another trajectory | [jax_custom.yaml](../example/train/jax_custom.yaml) | Supply `data.datapath` and a fresh `run_path`. The template selects a random 90/10 split and infers one bucket. |
| Compare with Torch | Either backend with the same `data.split_file` | Share the actual IDs. Torch and JAX can draw different permutations from the same seed. |

For example, replace the input path below with an ASE trajectory containing
energy and force labels.

```bash
curator-train cfg=jax_custom.yaml data.datapath=/absolute/path/to/train.traj \
    run_path=../../runs/my-painn trainer.max_epochs=100
```

Both splits need usable labels. For small datasets use integer counts, for
example `data.num_train=16 data.num_val=4`. A non-null `data.split_file`
overrides the counts. Its `train`, `validation` and optional `test` lists
must contain disjoint zero-based frame IDs. If adapting the LiFePO₄ example
directly, reset both `data.split_file=null` and `'jax.buckets=[]'` for the
new trajectory.

## Resume a run

This example uses a separate output directory. It trains to step 10 and
then resumes to **20 total optimizer updates**. Each epoch has eight
updates. Raise the epoch limit above the example default of one for both
commands.

```bash
resume_run=../../runs/jax-resume
curator-train cfg=jax.yaml "run_path=$resume_run" \
    trainer.max_epochs=3 trainer.max_steps=10
curator-train cfg=jax.yaml "run_path=$resume_run" "jax.resume=$resume_run" \
    trainer.max_epochs=3 trainer.max_steps=20
tail -1 "$resume_run/train.log"
```

A directory supplied to `jax.resume` selects `checkpoints/last.npz`. Use
your original input YAML and CLI overrides, keeping the split, seed,
model, dtype, optimizer, loss weights and batch settings fixed. Set
`trainer.max_steps=-1` to use only the epoch limit. Keep `best.npz` next
to `last.npz` to retain the best previous validation checkpoint.

## Evaluate

Use `--training-backend jax` for evaluation. A run directory selects
`checkpoints/best.npz`. To evaluate the latest state, pass the full path
to `checkpoints/last.npz`. Both use exponential moving average (EMA)
weights. Use a separate output folder to protect training metrics.

```bash
run=../../runs/jax-painn
curator-evaluate --training-backend jax --device cpu --model "$run" \
    --data ../LiFePO4.traj --batch-size 2 --save-data --out "$run/eval-all"
```

Evaluation reads every frame of its input. The command above includes
training frames. For held-out metrics, pass a separate test trajectory or
follow the [four-frame validation example](source/tutorials/jax.rst#evaluate-saved-weights).
That tutorial also shows how to match the training bucket to avoid small
floating-point differences from a change in padded shape.

## Data and objectives

Use a single ASE-readable file with energy in eV, coordinates in Å and forces in eV/Å. The reader indexes `.traj` frames individually and loads other formats with ASE. This version keeps the selected frames and their fixed directed topology in host memory. Use `data.max_neighbors` only for a deliberate physical neighborhood limit. `data.max_atoms_per_batch` and `data.max_edges_per_batch` limit batch size without changing any graph.

Each `jax.buckets` item gives the total graph, atom and directed-edge capacities. Reserve one dummy graph and one atom for safe edge endpoints. A smaller final batch uses the same shape. If the list is empty, one capacity is inferred from the selected frames and batch size. A frame exceeding all capacities raises an error before that frame can be trained. The manifest records the effective capacities and counts of real graphs, atoms, edges and steps by shape.

By default the per-atom energy shift and force RMS are computed on training labels only. The energy scale also scales conservative forces. The loss averages squared per-atom energy errors over valid structures and squared force errors over valid Cartesian components, in standardized units. The default objective weights are 1 and 100. Optional nonnegative `atoms.info["weight"]` multiplies sample contributions to the numerator. Missing targets, non-finite reference components and padding contribute neither error nor count. Batches without active labels leave AdamW and EMA untouched. Use `jax.dtype=float64` for precision checks.

## Artifacts and boundaries

- `config.yaml`, `split.json` and `manifest.json` record configuration, sample IDs, data fingerprint, model, calibration and optimizer settings.
- `train.log` contains JSON lines. `metrics.json` reports the latest EMA validation in physical units, including a standardized `total_loss`.
- `checkpoints/last.npz` stores raw and EMA weights, optimizer moments, plateau and early-stop state, and partial epoch totals. Resume with the same data, split, model, optimization and batching settings. Increase the epoch or step limit. Keep `best.npz` alongside it to carry forward the previous best model. A mid-epoch step limit saves progress without advancing validation callbacks.
- Evaluation writes `metrics.json` and `evaluation.json`. With `--save-data`, `results.npz` keeps predictions in input order. `energy_mask` indexes graphs and `forces_mask` indexes atoms. Use `forces_component_mask` when individual Cartesian labels are missing. Force norm metrics use complete vectors only. Interpret zero-filled targets only where their masks are true.

Use `training_backend=torch` with a Torch model for deployment, adapters, distillation, distributed training, stress prediction, or other representations. JAX checkpoints have their own format. For controlled comparisons, `PaiNN.from_torch` and `Calibration.from_torch` accept matching state dictionaries from the single-head Curator model with version-1 global calibration. The scalar linear weights already have input-by-output layout. No Torch checkpoint is loaded automatically.

Run `python -m pytest -q test/test_jax_painn.py test/test_jax_training.py` from the checkout root to check FP32/FP64 forces, parameter gradients, AdamW updates, masking, independent evaluation and restart equivalence.

## Measure CPU updates and validation

From the checkout root with the JAX extra installed, run

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python -m benchmarks.jax_steps --output jax-steps.json
```

The benchmark uses `benchmarks/lifepo4_split.json`, the 3-block, 128-channel model, a batch size of two, a 3/64/2560 bucket and AdamW at 0.0005. Each of the default five epochs has eight optimizer updates and two EMA validation batches. Use `--epochs` or `--dtype float64` to change the workload. The script forces CPU execution. BLAS thread limits do not set the size of the XLA thread pool.

The report separates host data preparation, JAX initialization, lowering, compilation and warm-up. Compilation counts refer to the explicitly compiled training and validation programs per shape. Warm-up outputs are discarded, leaving the initial model, EMA and optimizer unchanged. A new compiled shape in a measured epoch fails the benchmark.

Each steady step includes host collation, `jax.device_put`, execution and host result reads. The timer waits on every transferred array and executable output with `jax.block_until_ready`. Training execution includes the energy, conservative force, mixed derivative, clipping, AdamW and EMA computations. The report includes per-step measurements, medians, P95 and throughput over summed step times using real atoms and directed candidate edges. Epoch timing also includes planning, validation and loss aggregation. Data loading, graph construction and checkpoint I/O are outside the timed epochs.
