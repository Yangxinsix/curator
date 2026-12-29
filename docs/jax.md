# Training Curator models with JAX

Use `training_backend: jax` in the input YAML or `training_backend=jax` on the
training command line. Torch remains the default. The optional extra installs JAX, Optax and e3nn-jax.
The training loop handles eight model families, QEq, multiple domains,
local devices and teacher supervision. CURATOR retains its Torch dependency.
JAX and Optax run training. The two backends share validation ranking, early
stopping and a run manifest. See the [code map](code-layout.md#training-management)
for the implementation.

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

For supported configurations, change `training_backend` to `jax`. The training
preset already supplies a Lightning CSV logger and validation metrics. This
example records every update and uses force RMSE for selection.

```bash
curator-train cfg=jax.yaml run_path=../../runs/jax-logged \
    trainer.log_every_n_steps=1 monitor=val_forces_rmse_global
```

In a fresh run, open `logs/curator-train/version_0/metrics.csv`. Eight updates
produce eight rows with `train_total_loss_step` and one validation row with
`val_total_loss`. The last two rows can share a step. CSVLogger normally
starts a new version when resuming. Check `training.artifacts.metrics_csv`
in `manifest.json` for the current file.

| Setting | Behavior on JAX |
|---|---|
| `trainer.logger` | One [Lightning logger](https://lightning.ai/docs/pytorch/stable/extensions/logging.html) receives host scalars and basic run settings. CSV is the preset. Use `trainer.logger=false` to keep only the native logs and artifacts. W&B needs its optional dependency and defaults to offline mode. |
| `task.outputs.*.metrics` | Configured scalar [TorchMetrics](https://lightning.ai/docs/torchmetrics/stable/pages/overview.html) regression metrics run on the CPU with independent state per validation domain. Per-atom and per-species errors use native statistics. |
| `trainer.callbacks.early_stopping` | Set `monitor`, `mode`, `min_delta` and `patience`. Patience counts eligible validations. `trainer.min_epochs` sets the earliest stopping epoch. Removing this callback disables early stopping. |
| `trainer.callbacks.model_checkpoint` | Set `monitor` and `mode`. Keep `save_top_k=1`, `save_last=true` and the preset path fields. JAX writes `checkpoints/{best,last}.npz` under `run_path`. |
| `trainer.callbacks.learning_rate_monitor` and `ema` | Use `logging_interval=epoch` or `step` for the reference learning rate. Configure native EMA with `decay` and `use_num_updates`. |

For exponential decay, `task/scheduler=exponential task.scheduler_interval=step`
updates the rate after each effective optimizer update. See
[learning rate schedules](integration.md#learning-rate-schedules) for epoch
and plateau behavior.

The JAX engine runs JIT-compiled updates and owns its optimizer, scheduler and
checkpoints. It validates the supported callback settings before training.
Arbitrary Lightning hooks that need a Trainer or LightningModule require the
Torch backend. JAX validates at epoch boundaries. Use `1.0` for a full
epoch. Integer intervals specify batch counts in Lightning.

Existing inputs can still set `jax.lightning_logger=false` or
`jax.torchmetrics=false` independently. With both integrations disabled,
the JAX training path can run without importing Torch. Native `train.log`,
`metrics.json`, physical scores and checkpoints remain available.

### Choose a validation monitor

The top-level `monitor` supplies the default for checkpoint ranking, early
stopping and ReduceLROnPlateau. Override them independently through
`trainer.callbacks.model_checkpoint.monitor`,
`trainer.callbacks.early_stopping.monitor` and `task.scheduler_monitor`.

```yaml
training_backend: jax
monitor: val_forces_rmse_global
trainer:
  callbacks:
    early_stopping:
      monitor: val_energy_mae_pa_global
      patience: 50
```

Use the [multi-domain example](../example/train/jax_multi_domain.yaml) for
a comparison across backends. Global metrics pool absolute or squared errors
in physical units across all valid components before dividing by their count.
RMSE takes the square root last. Padding, missing labels and non-finite labels
contribute no observations. Training weights and domain weights do not enter
these metrics. A missing or non-finite monitored value fails selection.

| Name | Meaning |
|---|---|
| `val_forces_rmse_global` | Force RMSE in eV/Å across valid Cartesian components. `val_forces_component_count_global` gives the denominator. |
| `val_forces_rmse/domain/target` | Same reduction for the domain named `target` in a multi-domain validation. |
| `val_energy_mae_pa_global` | Mean absolute energy error in eV/atom after dividing each structure's error by its atom count. |
| `val_forces_rmse_H_global` | Hydrogen force components when per-species statistics are configured. |
| `val_total_loss` | Historical default. Torch weights domain losses by structure count. JAX pools each objective across domains. The rankings can differ. |

For example, run the same two-domain input from `example/train` on CPU.

```bash
curator-train cfg=jax_multi_domain.yaml run_path=../../runs/domains-jax
curator-train cfg=jax_multi_domain.yaml training_backend=torch trainer.accelerator=cpu \
    deploy_model=false run_path=../../runs/domains-torch
```

Compare `training.monitor` in the two manifests. It records the name, mode,
units, aggregation, current denominator, value, best score and winning
validation number. Different initial weights can give different scores.

### Add a validation metric

Use a scalar `torchmetrics.regression` metric that accepts flat predictions
and targets. For example, add force MSE to the existing output.

```bash
curator-train cfg=jax.yaml run_path=../../runs/jax-mse \
    '++task.outputs.forces.metrics.mse._target_=torchmetrics.regression.MeanSquaredError'
```

Read `forces.torchmetrics.mse` in `metrics.json` and `val_forces_mse` in
the CSV. A configured scalar owns the matching log name. Its native
counterpart remains in `metrics.json`. `val_forces_count` counts objective
observations, while `forces.count` in JSON counts atoms with a valid
component. Existing multi-domain columns retain `/dataloader_idx_0`,
`/dataloader_idx_1` and so on in domain order.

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
| `dpa4c`, `dpa4c_small` | [Nano and Small](dpa4c.md#jax-training) use ordered pair amplitudes, normalized moments and a residual energy readout. |
| `mtp` | Linear moment tensor potential with rank up to 2 and correlation up to 3. The fitted coefficients belong to the readout. |
| `nep` | Radial and angular descriptors, shared or typewise readout. Set `data.cutoff` to cover both `cutoff` and `angular_cutoff`. |
| `allegro` | Native strictly local edge model. Neighbors contribute to their center's environment. |
| `esen` | Native eSEN-style smooth edge-axis convolutions with `lmax=1` or `2`. For LAMMPS, keep `data.max_neighbors=null`. |

[Automatic graph bucketing](auto-bucketing.md) works with either engine.
Select Torch for ACE, CACE, direct forces, the optional PaiNN
engineering variants and [node-feature or auxiliary force distillation](torch-distillation.md).
For charge labels, JAX accepts `model=qeq task/outputs=energy_force_charge`.
The [Torch stationarity preset](charge-supervision.md) uses a different residual definition.

Use the corresponding JAX checkpoint for each model. MACE and NequIP use their own parameter layouts. The Allegro and eSEN selectors train native implementations from scratch and accept JAX weights. External Torch backbones, hooks, FairChem weights and third-party checkpoints are unsupported. Set `jax.dtype=float64` for precision checks. Leave `compile` and `deploy_model` at their JAX defaults. For MACE, [optional cuEquivariance operators](jax-mace.md) can be selected with `wrapper.backend`.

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

JAX QEq minimizes a Gaussian-charge energy under each structure's total charge from `atoms.info["total_charge"]` (default zero). It supports isolated structures and nonsingular fully periodic 3D cells. A shared electronegativity bias contributes its value times the prescribed total charge to the graph energy. It leaves the equilibrium charges and forces unchanged. Forces differentiate the full energy. The residual penalty uses the derivative of the local electronegativity and hardness terms. This differs from the older Torch projected-charge and point-charge Ewald model. The dense solve scales cubically in padded atom count. For periodic cells check convergence with `++model.representation.qeq_reciprocal_shell=8` and larger values. The default Gaussian width is 0.8 Å.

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

The teacher packs geometry from the original coordinates in its own checkpoint
precision. A mixed-precision student reuses the graph and receives labels
in the student dtype. Generated teacher caches track the geometry policy
and JAX matrix multiplication precision. If an older cache cannot safely
accept new rows, select a new path or explicitly regenerate it with
`task.distill.overwrite=true`. A restart can retain a complete cache
pinned by the original checkpoint hash. User-provided fixed labels remain
independent of these generation settings.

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

A directory supplied to `jax.resume` or `model_path.mode=resume` selects the
last checkpoint. Increase the cumulative step or epoch limit. Keep the
original data, split, seed, model, dtype, objective, monitor, optimizer and
batch settings. Use `trainer.max_steps=-1` for the epoch limit alone.
Keep `best.npz` beside `last.npz` to carry over earlier rankings. A step
limit inside an epoch produces a diagnostic validation with `complete=false`.
It leaves ranking, patience and the plateau schedule unchanged.

## Evaluate

Use `--training-backend jax` for evaluation. A run directory selects the
recorded best checkpoint. If a completed run stopped before the first
eligible validation, it has only `checkpoints/last.npz`. In that case
evaluation uses the last checkpoint. Pass the explicit path to
`checkpoints/last.npz` to select it in any run. Both use exponential moving average (EMA)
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

Set `data.batching=auto` with an empty `jax.buckets` to [plan shapes separately for training and validation](auto-bucketing.md). Set `jax.compilation_cache_dir` to a trusted local directory to reuse compatible compiled functions across runs.

Each manual `jax.buckets` item gives the total graph, atom and directed-edge capacities. Reserve one dummy graph and one atom for safe edge endpoints. A smaller final batch uses the same shape. With automatic planning off and an empty list, one capacity is inferred from the selected frames and batch size. A frame exceeding all capacities raises an error before that frame can be trained. The manifest records the effective capacities and counts of real graphs, atoms, edges and steps by shape.

By default the per-atom energy shift and force RMS are computed on training labels only. The energy scale also scales conservative forces. The loss averages squared per-atom energy errors over valid structures and squared force errors over valid Cartesian components, in standardized units. The default objective weights are 1 and 100. Optional nonnegative `atoms.info["weight"]` multiplies sample contributions to the numerator. Missing targets, non-finite reference components and padding contribute neither error nor count. Batches without active labels leave AdamW and EMA untouched. Use `jax.dtype=float64` for precision checks.

### Mixed precision during training

Use `jax.dtype=float32` with `trainer.precision=bf16-mixed` or
`trainer.precision=16-mixed` for [mixed-precision projections](jax-mixed-precision.md).
Validation and export read the master weights at their saved precision.

### Periodic coordinates and GPU precision

For FP32 runs the collator folds periodic coordinates in FP64 and adjusts
the integer image shifts of the same directed edges before casting. This
keeps a short bond accurate even when atoms have crossed many cell
boundaries. If a sparse or strongly skewed cell cannot preserve an edge
at the requested precision, use `jax.dtype=float64`. Supply unrounded
input positions. Rounding in the source file cannot be recovered.

For an FP32 precision check on GPU, start the training process with
`JAX_DEFAULT_MATMUL_PRECISION=highest`. Keep that setting the same across
training, teacher generation, resume and evaluation. The progress record
includes `jax_default_matmul_precision` and, when relevant, the periodic
packing version. A change on resume can change the numerical trajectory.
The default remains the JAX setting of the launching environment.

## Artifacts and boundaries

- `config.yaml`, `split.json` and `manifest.json` record configuration, sample IDs, data fingerprint, model, calibration and optimizer settings.
- `train.log` contains JSON lines. `metrics.json` reports the latest EMA validation in physical units, including a standardized `total_loss`.
- `checkpoints/last.npz` stores raw and EMA weights, optimizer moments, plateau and early-stop state, and partial epoch totals. Resume with the same data, split, model, optimization and batching settings. Increase the epoch or step limit. Keep `best.npz` alongside it to carry forward the previous best model. A mid-epoch step limit saves progress without advancing validation callbacks.
- Evaluation writes `metrics.json` and `evaluation.json`. With `--save-data`, `results.npz` keeps predictions in input order. `energy_mask` indexes graphs and `forces_mask` indexes atoms. Use `forces_component_mask` when individual Cartesian labels are missing. Force norm metrics use complete vectors only. Interpret zero-filled targets only where their masks are true.

## Run a JAX model in LAMMPS

Choose `--backend jax` for ML-IAP on CPU with optional MPI, or on one
Kokkos CUDA GPU. Choose [`--backend pjrt`](#standalone-cuda-with-pjrt)
for standalone C++ execution with one CUDA GPU per rank. Both support
PaiNN, MACE, NequIP, DPA4C, MTP, NEP, Allegro and eSEN. Train a single domain
with a full directed neighbor list (`data.max_neighbors=null`) and use
conservative forces. QEq, direct force heads, ensembles and uncertainty
outputs are unsupported.

With MPI, each rank counts the energies of its own atoms. PaiNN, MACE,
NequIP and eSEN refresh ghost features between layers and return gradients
to the owning ranks. The first layer can use the species already supplied
by LAMMPS. One model cutoff suffices for every network depth.

### ML-IAP with Python

First [install the current Curator patches and rebuild LAMMPS](../interface/README.md#build-lammps)
with ML-IAP and Python support, including the Cython bindings. After the
[CPU training example](#first-run-on-cpu), run these commands from
`example/train` to export the model and run three NVE steps.

```bash
export CUDA_VISIBLE_DEVICES="" JAX_PLATFORMS=cpu
curator-deploy ../../runs/jax-painn --target lammps --backend jax \
  --element-types Li O P Fe --target-path ../../runs/lammps-jax
(
  cd ../simulate/lammps
  curator-simulate cfg=simulate.yaml model_path=../../../runs/lammps-jax \
    run_path=../../../runs/lammps-jax-smoke
)
grep -F 'Curator selected backend: jax' ../../runs/lammps-jax-smoke/lammps.log
```

A run directory selects the best checkpoint by default. To choose a
specific checkpoint, pass its `.npz` path instead. Export folds LoRA
updates into the EMA weights and keeps the energy scale, shift and
element references. Keep `model.json` and its weights-only NPZ together.
For [CPU MPI](../interface/README.md#mpi-with-ml-iap), check `runtime.mpi`
in `model.json` and use a host build with `comm_style brick`. With the
[standalone input](../interface/README.md#jax-on-cpu-or-one-gpu), run
`CUDA_VISIBLE_DEVICES="" JAX_PLATFORMS=cpu mpirun -np 2 lmp -in in.lammps`.
Each rank grows its own buffers as needed, which can trigger recompilation.

To use the same package on one idle GPU, put the Kokkos CUDA build of
`lmp` on `PATH` and install GPU-enabled JAX and CuPy for its interpreter.
For JAX 0.12, use matching 0.12.1 or newer CUDA packages to avoid a
[matrix multiplication issue](https://github.com/jax-ml/jax/issues/41952).
The [LAMMPS compatibility setting](../interface/README.md#jax-on-cpu-or-one-gpu)
for 0.12.0 and 0.12.0.1 does not change how training is compiled.
From `example/train`, run

```bash
(
  cd ../simulate/lammps
  CUDA_VISIBLE_DEVICES=0 JAX_PLATFORMS=cuda JAX_DEFAULT_MATMUL_PRECISION=highest \
    XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_CLIENT_MEM_FRACTION=0.3 \
    curator-simulate cfg=simulate.yaml model_path=../../../runs/lammps-jax \
      run_path=../../../runs/lammps-jax-gpu '++simulator.engine.command="lmp -sf kk"'
)
grep -E 'Curator selected backend|kokkos_device' ../../runs/lammps-jax-gpu/lammps.log
```

The Python launcher can still report `Device: cpu`. The `-sf kk` suffix
selects the GPU pair style in the LAMMPS process. Check for both
`Curator selected backend: jax` and `kokkos_device` in that process's log.

For standard single-domain PaiNN, omitting `--backend` or using
`--backend auto` converts the model to Torch once on CPU and packages it
for ML-IAP. Use `--backend torchscript` for a scripted Torch model.

### Standalone CUDA with PJRT

From the checkout root, export the quick-start model for the 28-atom
example. The export can run on CPU. The pair style calls the CUDA plugin
directly from C++.

```bash
CUDA_VISIBLE_DEVICES="" JAX_PLATFORMS=cpu curator-deploy runs/jax-painn \
  --target lammps --backend pjrt --element-types Li O P Fe \
  --max-atoms 32 --max-edges 2048 --target-path runs/lammps-pjrt
```

Keep the manifest and both StableHLO files together. The example sizes
are for one rank. With the [MPI build](../interface/pjrt/README.md#run-with-mpi),
`--max-atoms` must cover owned and ghost atoms on the largest partition.
`--max-edges` counts directed edges from local centers within the cutoff,
including periodic images. Exceeding either limit stops the simulation.
Older single-payload packages still work on one GPU. The
[standalone guide](../interface/pjrt/README.md) covers the build,
`CURATOR_PJRT_PLUGIN`, an input file and a matched Kokkos benchmark.
A direct input uses

```lammps
pair_style curator/pjrt
pair_coeff * * runs/lammps-pjrt/model.json Li O P Fe
```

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
