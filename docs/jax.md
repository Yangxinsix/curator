# Training Curator models with JAX

Use `training_backend: jax` in the input YAML or `training_backend=jax` on the
training command line. Torch remains the default. The optional extra installs JAX, Optax and e3nn-jax.
The training loop handles seven model families, QEq, multiple domains,
local devices and teacher supervision. CURATOR retains its Torch dependency.
JAX training runs independently of Lightning. See the [code map](code-layout.md#jax-packages) for implementation and import paths.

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

## Lightning loggers, callbacks and metrics

By default JAX writes `train.log`, `metrics.json` and NPZ files without
importing Torch or Lightning. The following command adds CSV logging and
CPU regression metrics to the example in `example/train`.

```bash
curator-train cfg=jax.yaml run_path=../../runs/jax-logged \
    jax.lightning_logger=true trainer/logger=csv trainer.log_every_n_steps=1 \
    jax.torchmetrics=true \
    trainer.callbacks.early_stopping.monitor=val_energy_mae \
    trainer.callbacks.model_checkpoint.monitor=val_forces_rmse
```

A fresh run adds `logs/curator-train/version_0/metrics.csv` and `hparams.yaml`.
Eight optimizer steps produce eight step rows and one validation row. They can
share a step number. Use nonempty `val_total_loss` to select validation rows.
Resuming continues the step counter. CSVLogger normally starts a new version.

| Setting | Scope |
|---|---|
| `jax.lightning_logger=true` | Construct the single [Lightning logger](https://lightning.ai/docs/pytorch/stable/extensions/logging.html) specified by `trainer.logger`. Only host scalars and basic run parameters cross the boundary. CSV works locally. The W&B preset requires its optional dependency and defaults to offline mode. |
| `jax.torchmetrics=true` | Run scalar [TorchMetrics](https://lightning.ai/docs/torchmetrics/stable/pages/overview.html) from `task.outputs.*.metrics` during training validation. Use `torchmetrics.regression.*` metrics accepting flat predictions and targets. Each domain gets independent CPU state. Missing labels and padding are removed before updates. |
| `trainer.callbacks.early_stopping` | The JAX loop applies `monitor`, `mode`, `min_delta`, `patience` and `trainer.min_epochs`. Removing the callback disables early stopping. |
| `trainer.callbacks.model_checkpoint` | JAX selects the best completed epoch by `monitor` and `mode`. Use `save_top_k=1`. JAX writes `checkpoints/best.npz` and `checkpoints/last.npz` under `run_path`. Leave the Torch filename and directory fields at their preset values. |
| `trainer.callbacks.learning_rate_monitor` and `ema` | Use `logging_interval=epoch` or `step` for the reference learning rate. Set `decay` and `use_num_updates` for native EMA updates. |

The two JAX switches are independent and default to false. Native physical
MAE/RMSE, per-atom and per-species reporting remain available with both off.
To add force MSE to the configured metrics, run

```bash
curator-train cfg=jax.yaml run_path=../../runs/jax-mse \
    jax.lightning_logger=true jax.torchmetrics=true \
    '++task.outputs.forces.metrics.mse._target_=torchmetrics.regression.MeanSquaredError'
```

Inspect `forces.torchmetrics.mse` in `metrics.json` and `val_forces_mse` in
the CSV. If a configured metric shares a native name, loggers and monitors
use the configured scalar. The native result stays in `metrics.json`.
`val_forces_count` counts loss observations, normally valid Cartesian
components. `forces.count` in JSON counts atoms with a valid component.
Multi-domain columns use `/dataloader_idx_0`, `/dataloader_idx_1`, etc. in
manifest domain order. The unsuffixed `val_total_loss` is the joint JAX loss.

[Lightning callbacks](https://lightning.ai/docs/pytorch/stable/extensions/callbacks.html)
that need a Trainer or LightningModule cannot run in this loop. Unsupported
targets are rejected during configuration checks. Optimizer state, gradients
and checkpoints stay in JAX. The plateau scheduler tracks `val_total_loss`
independently of checkpoint and early-stop monitors. Setting the scheduler
to null in the resolved config disables it. Keep monitored metrics fixed
when resuming.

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

## Select a model

Use `model/representation` to choose a native JAX representation. All examples in this section run from `example/train` after installing the JAX extra. Each command writes to a separate directory.

```bash
curator-train cfg=jax_mace.yaml
curator-train cfg=jax.yaml model/representation=nequip run_path=../../runs/jax-nequip
curator-train cfg=jax.yaml model/representation=mtp run_path=../../runs/jax-mtp
curator-train cfg=jax.yaml model/representation=nep run_path=../../runs/jax-nep
curator-train cfg=jax.yaml model/representation=allegro run_path=../../runs/jax-allegro
curator-train cfg=jax.yaml model/representation=esen run_path=../../runs/jax-esen
```

| Selector | JAX implementation and limits |
|---|---|
| `painn` | Scalar and vector messages with a summed atomic energy readout. The standard single-domain variant supports the conversion CLI below. |
| `mace` | Symmetric products in the e3nn-jax basis. Supported `lmax` values are 0 through 3 and correlation orders are 1 through 3. See [jax_mace.yaml](../example/train/jax_mace.yaml). |
| `nequip` | Equivariant node messages, Clebsch–Gordan paths and gated tensor features with native parameter layout. |
| `mtp` | Linear moment tensor potential with rank up to 2 and correlation up to 3. The fitted coefficients belong to the readout. |
| `nep` | Radial and angular descriptors, shared or typewise readout. Set `data.cutoff` to cover both `cutoff` and `angular_cutoff`. |
| `allegro` | Native strictly local edge model. Neighbors contribute to their center's environment. |
| `esen` | Native eSEN-style smooth edge-axis convolutions with `lmax=1` or `2`. Set a graph neighbor limit with `data.max_neighbors`. |

Use the corresponding JAX checkpoint for each model. MACE and NequIP use their own parameter layouts. The Allegro and eSEN selectors train native implementations from scratch and accept JAX weights. External Torch backbones, hooks, FairChem weights and third-party checkpoints are unsupported. Set `jax.dtype=float64` for precision checks. Leave `wrapper.backend`, `compile` and `deploy_model` at their JAX defaults.

## Train stress, virial or charges

The bundled LiFePO₄ trajectory has energy and force labels only. For stress use [jax_stress.yaml](../example/train/jax_stress.yaml) with a labeled dataset and a nonzero cell volume. Supply ASE stress in eV/Å³ with Voigt order `xx, yy, zz, yz, xz, xy`. The reader derives virial in eV as minus volume times stress unless the file supplies virial directly.

```bash
curator-train cfg=jax_stress.yaml data.datapath=/path/to/stress.traj
curator-train cfg=jax_custom.yaml data.datapath=/path/to/stress.traj \
    task/outputs=energy_force_virial_per_species run_path=../../runs/jax-virial
curator-evaluate --training-backend jax --model ../../runs/jax-virial \
    --data /path/to/test.traj --properties energy forces stress virial \
    --out ../../runs/jax-virial/eval --save-data
```

The `energy_force`, `energy_force_pa`, `energy_force_per_species`, `energy_force_virial`, `energy_force_virial_pa`, `energy_force_virial_per_species` and `energy_force_stress` presets share the same optimizer. The `_pa` and `_per_species` presets request additional reporting. A species-balanced loss requires an explicit `reduction: per_species` on the force output. Check the target counts in `train.log` to confirm that each requested label contributed.

For charge equilibration, select the model and residual penalty together.

```bash
curator-train cfg=jax_custom.yaml model=qeq task/outputs=energy_force_residual \
    data.datapath=/path/to/charged.traj data.batch_size=1 run_path=../../runs/jax-qeq
curator-evaluate --training-backend jax --model ../../runs/jax-qeq \
    --data /path/to/test.traj --properties energy forces atomic_charge \
    --batch-size 1 --save-data --out ../../runs/jax-qeq/eval
```

JAX QEq minimizes a Gaussian-charge energy under each structure's total charge from `atoms.info["total_charge"]` (default zero). It supports isolated structures and nonsingular fully periodic 3D cells. Forces differentiate the full energy. The residual penalty uses the derivative of the local electronegativity and hardness terms. This differs from the older Torch projected-charge and point-charge Ewald model. The dense solve scales cubically in padded atom count. For periodic cells check convergence with `++model.representation.qeq_reciprocal_shell=8` and larger values. The default Gaussian width is 0.8 Å.

## Fine-tuning

Run `cfg=jax.yaml` first. The following examples reuse its best EMA weights. A plain `model_path` or `mode: model` carries over the architecture and calibration. For `mode: weights`, define a matching model and species order in the destination config to use new training statistics. Both start a new optimizer. Use `jax.resume` for an interrupted run.

```bash
curator-train cfg=jax.yaml model_path=../../runs/jax-painn \
    finetune=head_only run_path=../../runs/jax-head
curator-train cfg=jax.yaml model_path=../../runs/jax-painn \
    finetune=lora wrapper.lora_rank=4 run_path=../../runs/jax-lora
```

`finetune=full` updates all trainable parameters. `head_only` updates the readout. LoRA applies to the model's declared linear maps. With `wrapper.lora_freeze_base=true`, the selected weights and biases freeze while unselected parameters retain their optimizer settings. Use `wrapper.lora_target_groups` to restrict the selection and `task.optimizer_groups` to assign group learning rates or weight decay. For example, set the base optimizer rate to zero and the `adapter` group rate to a positive value for adapter-only updates.

## Distill a JAX teacher

The [student example](../example/train/jax_distill.yaml) uses the PaiNN run above as an online teacher for a smaller network. The teacher and student can use different native architectures. Keep the teacher species and neighbor list compatible with the student graph. The data cutoff must cover both models.

```bash
curator-train cfg=jax_distill.yaml
curator-train cfg=jax.yaml task/outputs=energy_force_distill task/distill=offline \
    task.distill.teacher_model_path=../../runs/jax-painn \
    model.representation.num_features=32 run_path=../../runs/jax-offline
curator-train cfg=jax.yaml task/outputs=energy_force_teacher_dynamic_projected_hessian_distill \
    task/distill=online task.distill.teacher_model_path=../../runs/jax-painn \
    model.representation.num_features=32 run_path=../../runs/jax-hvp
```

When using `cfg=jax_distill.yaml`, override the path with `++task.distill.teacher_model_path=/path/to/run` so Hydra can add the key before the YAML defaults are composed.

| `task/outputs` | Additional training signals |
|---|---|
| `energy_force_distill` | Teacher energy and forces alongside observed labels |
| `energy_force_hessian_distill` or `energy_force_teacher_hessian_distill` | Sampled Hessian rows, controlled by `task.hessian_num_samples` |
| `energy_force_projected_hessian_distill` or `energy_force_teacher_projected_hessian_distill` | Fixed projections with shared probe vectors |
| `energy_force_teacher_dynamic_projected_hessian_distill` | Probes regenerated by frame and update, controlled by `task.projected_hessian.num_probes` |

Online sampling and projections use Hessian-vector products. For offline sampling and dynamic projection, budget for the full teacher Hessian, whose storage grows quadratically with atom count. Set `task.distill.batch_size=1` for generation. The default offline cache stores requested source IDs in `distill_dataset/dataset.npz`. Use `task.distill.resume=true` to add missing rows. To consume existing labels, omit the teacher and set `task.distill.teacher_labels_path` to a compatible NPZ or Curator SQLite file. Validation skips targets marked `only_train`.

## Train multiple domains and use multiple devices

The [two-domain example](../example/train/jax_multi_domain.yaml) uses disjoint slices of the included file. Replace the slices with paths to your own datasets. Each domain has its own split, calibration and readout, and the trunk is shared. Each training position contributes one batch per domain. Shorter domains cycle to the length of the longest. Domain and structure weights multiply loss numerators. The default multi-domain loss applies the physical scale per domain. Use `task.normalize_domain_loss=false` for standardized errors.

```bash
curator-train cfg=jax_multi_domain.yaml
curator-evaluate --training-backend jax --domain target --model ../../runs/jax-domains \
    --data '../LiFePO4.traj@18:20' --save-data --out ../../runs/jax-domains/eval
JAX_NUM_CPU_DEVICES=2 curator-train cfg=jax.yaml trainer.devices=2 \
    trainer.accumulate_grad_batches=2 run_path=../../runs/jax-two-cpus
```

The last command uses two logical CPU devices to exercise local data parallelism. With `data.batch_size=2`, two devices and two accumulation rounds, a full update covers eight structures per domain. Only real labels contribute to the reduction, including in the tail. The runner clips and updates AdamW and EMA once per window. Multi-host training is unsupported. For hardware acceleration, select `device=gpu` in a JAX environment with a GPU backend and visible devices. The CPU settings at the top of this page deliberately hide accelerators.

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

Use an ASE-readable file, ordered shard list, Curator SQLite file or a domain mapping. For independent splits, set `data.datapath=null` and provide `data.train_path` and `data.val_path`. Supply energy in eV, coordinates in Å and forces in eV/Å. The reader indexes `.traj` frames individually and loads other ASE formats in full. Set `data.cache_dir` to reuse statistics and `data.cache_topology=true` to cache the graph. This version keeps the selected frames and their fixed directed topology in host memory. Use `data.max_neighbors` only for a deliberate physical neighborhood limit. `data.max_atoms_per_batch` and `data.max_edges_per_batch` limit batch size without changing any graph.

Each `jax.buckets` item gives the total graph, atom and directed-edge capacities. Reserve one dummy graph and one atom for safe edge endpoints. A smaller final batch uses the same shape. If the list is empty, one capacity is inferred from the selected frames and batch size. A frame exceeding all capacities raises an error before that frame can be trained. The manifest records the effective capacities and counts of real graphs, atoms, edges and steps by shape.

By default the per-atom energy shift and force RMS are computed on training labels only. The energy scale also scales conservative forces. The loss averages squared per-atom energy errors over valid structures and squared force errors over valid Cartesian components, in standardized units. The default objective weights are 1 and 100. Optional nonnegative `atoms.info["weight"]` multiplies sample contributions to the numerator. Missing targets, non-finite reference components and padding contribute neither error nor count. Batches without active labels leave AdamW and EMA untouched. Use `jax.dtype=float64` for precision checks.

## Artifacts and boundaries

- `config.yaml`, `split.json` and `manifest.json` record configuration, sample IDs, data fingerprint, model, calibration and optimizer settings.
- `train.log` contains JSON lines. `metrics.json` reports the latest EMA validation in physical units, including a standardized `total_loss`.
- `checkpoints/last.npz` stores raw and EMA weights, optimizer moments, plateau and early-stop state, and partial epoch totals. Resume with the same data, split, model, optimization and batching settings. Increase the epoch or step limit. Keep `best.npz` alongside it to carry forward the previous best model. A mid-epoch step limit saves progress without advancing validation callbacks.
- Evaluation writes `metrics.json` and `evaluation.json`. With `--save-data`, `results.npz` keeps predictions in input order. `energy_mask` indexes graphs and `forces_mask` indexes atoms. Use `forces_component_mask` when individual Cartesian labels are missing. Force norm metrics use complete vectors only. Interpret zero-filled targets only where their masks are true.

## Exchange standard PaiNN weights with Torch

JAX uses non-pickled NPZ files. Version 2 stores the model, domains and objectives. Earlier Curator JAX PaiNN v1 checkpoints remain readable. Use a new training run when changing backends. Optimizer states stay with their original backend.

```bash
python -m curator.backends.jax.interop to-torch ../../runs/jax-painn painn-weights.pt
python -m curator.backends.jax.interop from-torch painn-weights.pt converted.npz
python -m curator.backends.jax.interop to-torch ../../runs/jax-painn deployed.pt --format torchscript
```

The converter handles standard single-domain PaiNN with version-1 global calibration, including merged JAX LoRA updates. Add `--raw` for non-EMA weights. A bare state dictionary needs `--cutoff`. Only pass `--trusted` for a full Torch model from a trusted source. For CPU ML-IAP export, supply `--format mliap --element-types Li Fe P O` in the desired type order. The converter requires a new output path.

Run `python -m pytest -q test/backends/jax` from the checkout root for numerical, configuration, checkpoint and training checks.

## Measure CPU updates and validation

From the checkout root with the JAX extra installed, run

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python -m benchmarks.jax_steps --output jax-steps.json
```

The benchmark uses `benchmarks/lifepo4_split.json`, the 3-block, 128-channel model, a batch size of two, a 3/64/2560 bucket and AdamW at 0.0005. Each of the default five epochs has eight optimizer updates and two EMA validation batches. Use `--epochs` or `--dtype float64` to change the workload. The script forces CPU execution. BLAS thread limits do not set the size of the XLA thread pool.

The report separates host data preparation, JAX initialization, lowering, compilation and warm-up. Compilation counts refer to the explicitly compiled training and validation programs per shape. Warm-up outputs are discarded, leaving the initial model, EMA and optimizer unchanged. A new compiled shape in a measured epoch fails the benchmark.

Each steady step includes host collation, `jax.device_put`, execution and host result reads. The timer waits on every transferred array and executable output with `jax.block_until_ready`. Training execution includes the energy, conservative force, mixed derivative, clipping, AdamW and EMA computations. The report includes per-step measurements, medians, P95 and throughput over summed step times using real atoms and directed candidate edges. Epoch timing also includes planning, validation and loss aggregation. Data loading, graph construction and checkpoint I/O are outside the timed epochs.
