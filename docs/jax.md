# Training PaiNN with JAX

Install the optional backend from the checkout root with `python -m pip install '.[jax]'`. The distribution retains its Torch dependencies. JAX training uses the native NumPy neighbor builder, JAX autodiff and Optax. It runs on CPU by default and supports a single energy head, one domain and one device.

## Reproduce a short run

From the checkout root, run the following commands in the same shell. The example selects 16 structures for training and four for validation. It stops in the second epoch and then resumes to a total of 20 optimizer updates.

```bash
cd example/train
export JAX_PLATFORMS=cpu
run="$PWD/../../runs/jax-painn"
curator-train cfg=config.yaml training_backend=jax "run_path=$run" \
    trainer.max_epochs=3 trainer.max_steps=10 \
    'jax.buckets=[{graphs:3,atoms:64,edges:2560}]'
curator-train cfg=config.yaml training_backend=jax "run_path=$run" \
    trainer.max_epochs=3 trainer.max_steps=20 "jax.resume=$run" \
    'jax.buckets=[{graphs:3,atoms:64,edges:2560}]'
```

To compare backends on identical data, pass the same `data.split_file=/absolute/path/split.json` to both. The JSON fields `train`, `validation` and `test` hold disjoint zero-based frame IDs. Torch and JAX can draw different permutations from a shared seed. JAX shuffles the training IDs using the seed and epoch. To compare graphs near a cutoff or a neighbor tie, use the same coordinate precision in the two builders. JAX builds the graph with the original ASE coordinates before casting the batch to the model dtype. Checkpoints record the seed, split, epoch and next batch index.

The supplied run directory selects the best completed validation epoch for inference. Use an explicit `checkpoints/last.npz` to evaluate the latest step. This example evaluates the entire input trajectory, which includes training frames. For held-out metrics supply a separate test trajectory.

```bash
curator-evaluate --training-backend jax --model "$run" \
    --data ../LiFePO4.traj --batch-size 2 --save-data --out "$run/evaluate"
```

## Data and objectives

Use a single ASE-readable file with energy in eV, coordinates in Å and forces in eV/Å. The reader indexes `.traj` frames individually and loads other formats with ASE. This version keeps the selected frames and their fixed directed topology in host memory. Use `data.max_neighbors` only for a deliberate physical neighborhood limit. `data.max_atoms_per_batch` and `data.max_edges_per_batch` limit batch size without changing any graph.

Each `jax.buckets` item gives the total graph, atom and directed-edge capacities. Reserve one dummy graph and one atom for safe edge endpoints. A smaller final batch uses the same shape. If the list is empty, one capacity is inferred from the selected frames and batch size. A frame exceeding all capacities raises an error before that frame can be trained. The manifest records the effective capacities and counts of real graphs, atoms, edges and steps by shape.

By default the per-atom energy shift and force RMS are computed on training labels only. The energy scale also scales conservative forces. The loss averages squared per-atom energy errors over valid structures and squared force errors over valid Cartesian components, in standardized units. The default objective weights are 1 and 100. Optional nonnegative `atoms.info["weight"]` multiplies sample contributions to the numerator. Missing targets, non-finite reference components and padding contribute neither error nor count. Batches without active labels leave AdamW and EMA untouched. Use `jax.dtype=float64` for precision checks.

## Artifacts and boundaries

- `config.yaml`, `split.json` and `manifest.json` record configuration, sample IDs, data fingerprint, model, calibration and optimizer settings.
- `train.log` contains JSON lines. `metrics.json` reports the latest EMA validation in physical units, including a standardized `total_loss`.
- `checkpoints/last.npz` stores raw and EMA weights, optimizer moments, plateau and early-stop state, and partial epoch totals. Resume with the same data, split, model, optimization and batching settings. Increase the epoch or step limit. Keep `best.npz` alongside it to carry forward the previous best model. A mid-epoch step limit saves progress without advancing validation callbacks.
- Evaluation writes `metrics.json` and `evaluation.json`. With `--save-data`, `results.npz` keeps predictions in input order. `energy_mask` indexes graphs and `forces_mask` indexes atoms. Use `forces_component_mask` when individual Cartesian labels are missing. Force norm metrics use complete vectors only. Interpret zero-filled targets only where their masks are true.

Use `training_backend=torch` for deployment, adapters, distillation, distributed training, stress prediction, or other representations. JAX checkpoints have their own format. For controlled comparisons, `PaiNN.from_torch` and `Calibration.from_torch` accept matching state dictionaries from the single-head Curator model with version-1 global calibration. The scalar linear weights already have input-by-output layout. No Torch checkpoint is loaded automatically.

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
