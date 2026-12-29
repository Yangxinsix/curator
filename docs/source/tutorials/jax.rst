Training Curator models with JAX
================================

Set ``training_backend: jax`` in a YAML file or add ``training_backend=jax``
to the command line. The default backend remains Torch. This tutorial
covers model selection, physical targets, fine-tuning, distillation,
multiple domains, local devices, restart and evaluation.

Run the LiFePO₄ example
-----------------------

Install the JAX extra from the root of a checkout containing
``example/train/jax.yaml``. Use the same Python environment for installation
and training. CURATOR still depends on Torch, but the JAX runner uses its
own model, gradients and optimizer.

.. code-block:: bash

   python -m pip install -e '.[jax]'
   export CUDA_VISIBLE_DEVICES="" JAX_PLATFORMS=cpu
   cd example/train
   curator-train cfg=jax.yaml
   run=../../runs/jax-painn
   cat "$run/train.log"

Keep this shell in ``example/train`` for the remaining commands. Relative
paths are resolved from the working directory. Starting a fresh run in
an existing directory can replace its checkpoints and logs. Give independent
runs different ``run_path`` values.

The example uses a fixed set of 16 training structures and four validation
structures. With two structures per batch, the first epoch ends at step 8.
Look for ``"step": 8`` and ``"complete": true`` in the last log entry. The
first step includes compilation.

.. literalinclude:: ../../../example/train/jax.yaml
   :language: yaml
   :caption: example/train/jax.yaml

The output directory is ``runs/jax-painn`` under the checkout root.

.. list-table::
   :header-rows: 1
   :widths: 34 66

   * - File
     - What to check
   * - ``train.log``
     - One JSON record per validation, with the cumulative step, learning
       rate, training and validation losses, and valid label counts.
   * - ``metrics.json``
     - Latest validation metrics using exponential moving average (EMA)
       weights. Energy and force errors use eV and eV/Å. The total loss
       uses standardized units.
   * - ``manifest.json``
     - Backend, device, dtype, dataset digest, calibration and progress,
       including the actual graphs, atoms and directed edges per bucket.
   * - ``config.yaml`` and ``split.json``
     - Resolved settings and zero-based sample IDs. Keep the original input
       YAML and CLI overrides for repeating the command.
   * - ``checkpoints/last.npz``
     - Latest state for resuming, including optimizer moments, raw and EMA
       weights, learning rate schedule and batch position.
   * - ``checkpoints/best.npz``
     - Best EMA validation checkpoint across completed epochs. The file
       first appears after an eligible validation.

Use Lightning logs and TorchMetrics
-----------------------------------

Set ``training_backend: jax`` on a supported training configuration. The
preset uses the same CSV logger and output metric definitions as Torch.
Use this command to log every optimizer update and rank by force RMSE.

.. code-block:: bash

   curator-train cfg=jax.yaml run_path=../../runs/jax-logged \
       trainer.log_every_n_steps=1 monitor=val_forces_rmse_global

In a fresh run, read ``logs/curator-train/version_0/metrics.csv`` under the run
directory. Select rows with ``val_total_loss`` for validation. Step rows have
``train_total_loss_step``. Both can share the same step number.

* ``trainer.logger`` selects one Lightning logger. Set ``trainer.logger=false``
  to disable it. Native logs and checkpoints remain available.
* ``task.outputs.*.metrics`` selects scalar ``torchmetrics.regression``
  metrics on CPU per validation domain. Results appear under each output's
  ``torchmetrics`` key in ``metrics.json``. Native per-atom and per-species
  metrics stay available. Older files can still use ``jax.lightning_logger=false``
  or ``jax.torchmetrics=false`` to opt out independently.
* The JAX engine runs JIT and Optax updates. It supports the preset early
  stopping, top-one checkpoint, learning rate monitor and EMA settings.
  It checks unsupported callback options before training. Hooks that need
  a Lightning Trainer or LightningModule require the Torch backend.

Choose a monitor across domains
--------------------------------

The top-level ``monitor`` sets the default for checkpoint ranking, early
stopping and ReduceLROnPlateau. Set different values with
``trainer.callbacks.model_checkpoint.monitor``,
``trainer.callbacks.early_stopping.monitor`` or ``task.scheduler_monitor``.

.. code-block:: yaml

   training_backend: jax
   monitor: val_forces_rmse_global
   trainer:
     callbacks:
       early_stopping:
         monitor: val_energy_mae_pa_global
         patience: 50

The multi-domain example uses ``val_forces_rmse_global``. It sums squared
errors in physical units over valid Cartesian components across all domains,
divides by the component count and takes the square root. Missing labels,
padding and training weights do not enter the result. To restrict this
calculation to the domain named ``target``, use
``val_forces_rmse/domain/target``. The energy monitor above divides each
structure's absolute error by its atom count before averaging.

The historical default ``val_total_loss`` weights domain losses by structure
count on Torch and pools the objectives by target on JAX. It can give
different rankings. Check ``training.monitor`` in ``manifest.json`` for
the rule, units, current denominator, score and winning validation.
``training.progress`` separates batches, updates and eligible validations.
``training.artifacts`` identifies log files and both checkpoint paths.

Train on your own trajectory
-----------------------------

Use ``jax_custom.yaml`` with an ASE-readable file or Curator SQLite file. Replace the input path
and choose a fresh output directory.

.. code-block:: bash

   curator-train cfg=jax_custom.yaml data.datapath=/absolute/path/to/train.traj \
       run_path=../../runs/my-painn trainer.max_epochs=100

.. literalinclude:: ../../../example/train/jax_custom.yaml
   :language: yaml
   :caption: example/train/jax_custom.yaml

Supply positions in Å, energies in eV and forces in eV/Å. Both training
and validation need labeled structures. For small files, check that rounding
the split fractions down leaves at least one structure in each set. The example weights per-atom
energy MSE by 1 and force-component MSE by 100. Missing target components
and padding do not count toward the means. The training split determines
the energy shift and the scale shared by energy and forces.

- **Split.** The template draws a seeded random 90/10 split. For a small
  dataset, set integer counts such as ``data.num_train=16 data.num_val=4``.
  A supplied ``data.split_file`` overrides these counts. Use a file with
  disjoint ``train``, ``validation`` and optional ``test`` ID lists for
  reproducible comparisons. Never reuse the LiFePO₄ IDs for another file.
- **Shapes.** Start with ``buckets: []`` under ``jax``.
  The runner infers one fixed shape from the selected frames and batch size.
  A manual bucket needs one spare graph and one spare atom. For two
  28-atom structures, reserve at least three graphs, 57 atoms and enough
  directed edges for the whole batch. Reduce ``data.batch_size`` or set
  ``data.max_atoms_per_batch`` and ``data.max_edges_per_batch`` to reduce
  batch size. Changing ``data.max_neighbors`` changes the physical graph.
- **Model.** PaiNN defaults are three interactions, 128 features, 20 radial
  basis functions and a 5 Å cutoff. When changing the cutoff, set both
  ``data.cutoff`` and ``model.representation.cutoff`` to the same value.
  Use ``jax.dtype=float64`` for a precision check.
- **Memory.** Selected frames and their directed graphs remain in host
  memory. The reader indexes ``.traj`` files, while other ASE formats
  are read in full. Try a small split before scaling up.

Choose a representation
-----------------------

The same training command accepts eight native JAX representations. Set
``model/representation`` to ``painn``, ``mace``, ``nequip``, ``mtp``, ``nep``,
``dpa4c``, ``dpa4c_small``, ``allegro`` or ``esen``. For example, the following commands train MACE
and NequIP on the same 16 training structures.

.. code-block:: bash

   curator-train cfg=jax_mace.yaml
   curator-train cfg=jax.yaml model/representation=nequip run_path=../../runs/jax-nequip

.. literalinclude:: ../../../example/train/jax_mace.yaml
   :language: yaml
   :caption: example/train/jax_mace.yaml

MACE uses symmetric products with ``lmax`` up to 3 and correlation order up
to 3. NequIP uses equivariant node messages. MTP supports rank up to 2
and correlation up to 3. For NEP, make sure ``data.cutoff`` covers both
the radial and angular cutoffs. The native Allegro and eSEN implementations
use strictly local edge products and smooth edge-axis convolutions,
respectively. These selectors train JAX models with their own weights.
They cannot load external Torch backbones, hooks or FairChem weights.

Train stress, virial and charges
--------------------------------

The bundled LiFePO₄ file has no reference stress. Use labeled structures
with finite cell volumes to train stress. The expected ASE convention is
eV/Å³ in Voigt order ``xx, yy, zz, yz, xz, xy``. Virial in eV defaults
to minus volume times stress. Check ``stress_count`` or ``virial_count``
in ``train.log`` to verify that the labels contributed.

.. code-block:: bash

   curator-train cfg=jax_stress.yaml data.datapath=/path/to/stress.traj
   curator-train cfg=jax_custom.yaml data.datapath=/path/to/stress.traj \
       task/outputs=energy_force_virial_per_species run_path=../../runs/jax-virial
   curator-evaluate --training-backend jax --model ../../runs/jax-virial \
       --data /path/to/test.traj --properties energy forces stress virial \
       --save-data --out ../../runs/jax-virial/eval

.. literalinclude:: ../../../example/train/jax_stress.yaml
   :language: yaml
   :caption: example/train/jax_stress.yaml

Use ``model=qeq task/outputs=energy_force_residual`` for a PaiNN trunk with
charge equilibration and a residual force penalty. Provide the total charge
in ``atoms.info["total_charge"]`` or leave it at zero. JAX QEq solves a
constrained Gaussian-charge problem. Its weights and energy differ from
the legacy Torch point-charge model. Use isolated structures or fully
periodic 3D cells. Start with ``data.batch_size=1`` because the dense solve
scales cubically in padded atom count. Check periodic convergence with
``++model.representation.qeq_reciprocal_shell=8`` and larger values.
Use ``--properties energy forces atomic_charge`` to save predicted charges.

Fine-tune a checkpoint
----------------------

A plain ``model_path`` loads the architecture, calibration and EMA weights
and starts a fresh optimizer. The following commands use the PaiNN run
above. Choose ``full`` for all parameters, ``head_only`` for the readout or
``lora`` for low-rank adapters on declared linear maps. By default, LoRA
freezes each selected base weight and bias. Other parameters keep their
optimizer group settings. Use ``wrapper.lora_target_groups`` for a subset.

.. code-block:: bash

   curator-train cfg=jax.yaml model_path=../../runs/jax-painn \
       finetune=head_only run_path=../../runs/jax-head
   curator-train cfg=jax.yaml model_path=../../runs/jax-painn \
       finetune=lora wrapper.lora_rank=4 run_path=../../runs/jax-lora

For fresh calibration from the destination data, use a matching
architecture and species order and set the following fields in your YAML.

.. code-block:: yaml

   model_path:
     mode: weights
     path: ../../runs/jax-painn
   finetune: full

Distill a teacher
-----------------

After running ``cfg=jax.yaml``, train a smaller student with the teacher's
energy and force predictions. For a different teacher, supply
``++task.distill.teacher_model_path=/path/to/run`` with this YAML.

.. code-block:: bash

   curator-train cfg=jax_distill.yaml

.. literalinclude:: ../../../example/train/jax_distill.yaml
   :language: yaml
   :caption: example/train/jax_distill.yaml

Select ``task/distill=offline`` to materialize labels or
``task/distill=online`` to recompute them before each update. Both modes
support the following ``task/outputs`` presets.

.. list-table::
   :header-rows: 1
   :widths: 54 46

   * - Preset
     - Teacher signal
   * - ``energy_force_distill``
     - Energy and forces
   * - ``energy_force_hessian_distill`` or
       ``energy_force_teacher_hessian_distill``
     - Rows sampled with ``task.hessian_num_samples``
   * - ``energy_force_projected_hessian_distill`` or
       ``energy_force_teacher_projected_hessian_distill``
     - Fixed projections with shared probe vectors
   * - ``energy_force_teacher_dynamic_projected_hessian_distill``
     - Fresh probes keyed by frame and update

.. code-block:: bash

   curator-train cfg=jax.yaml task/outputs=energy_force_distill task/distill=offline \
       task.distill.teacher_model_path=../../runs/jax-painn \
       model.representation.num_features=32 run_path=../../runs/jax-offline

Teacher and student can have different architectures. Use a graph cutoff
large enough for both and matching neighbor limits. The JAX online path
uses Hessian-vector products for sampled and projected labels. Offline
sampling and dynamic projection require dense teacher Hessians. Start
with ``task.distill.batch_size=1``. The default offline cache stores the
requested frame IDs in ``distill_dataset/dataset.npz``. Use
``task.distill.resume=true`` to add missing rows, or specify
``task.distill.teacher_labels_path`` for existing NPZ or Curator SQLite labels.

Train multiple domains
----------------------

A mapping of dataset names to paths creates one shared trunk and a readout
and calibration per domain. The example uses disjoint slices of one
trajectory. Replace each path with a file, a list of shards or a mapping
that contains ``datapath`` and per-domain overrides. A training position
takes one batch from each domain. Shorter domains cycle until the longest
has finished. Validation visits each structure once.

.. code-block:: bash

   curator-train cfg=jax_multi_domain.yaml
   curator-evaluate --training-backend jax --domain target --model ../../runs/jax-domains \
       --data '../LiFePO4.traj@18:20' --save-data --out ../../runs/jax-domains/eval

.. literalinclude:: ../../../example/train/jax_multi_domain.yaml
   :language: yaml
   :caption: example/train/jax_multi_domain.yaml

Domain weights and per-structure weights multiply the numerator of the
loss. Multi-domain losses default to physical scaling. Use
``task.normalize_domain_loss=false`` for standardized errors. Independent
train and validation files work with ``data.datapath=null``,
``data.train_path`` and ``data.val_path``. Setting ``data.cache_dir`` enables
training statistics reuse. Add ``data.cache_topology=true`` to cache graphs.

Use local devices and gradient accumulation
-------------------------------------------

.. code-block:: bash

   JAX_NUM_CPU_DEVICES=2 curator-train cfg=jax.yaml trainer.devices=2 \
       trainer.accumulate_grad_batches=2 run_path=../../runs/jax-two-cpus

The example uses two logical CPU devices. Two structures per device and
two accumulation rounds give eight structures per full update per domain.
Uneven tails use the count of valid observations. Gradient clipping, AdamW
and EMA run once per update. Multi-host execution is unsupported.
Use ``device=gpu`` only in a JAX environment with a GPU backend and visible
devices. The CPU example above explicitly hides accelerators.

Resume from a checkpoint
------------------------

The following separate run stops at step 10, then resumes to **20 total
updates**. The sample has eight batches per epoch, so both commands allow
three epochs. Check the final ``step`` in ``train.log``.

.. code-block:: bash

   resume_run=../../runs/jax-resume
   curator-train cfg=jax.yaml "run_path=$resume_run" \
       trainer.max_epochs=3 trainer.max_steps=10
   curator-train cfg=jax.yaml "run_path=$resume_run" "jax.resume=$resume_run" \
       trainer.max_epochs=3 trainer.max_steps=20
   tail -1 "$resume_run/train.log"

A directory passed to ``jax.resume`` selects ``checkpoints/last.npz``.
You can also pass the NPZ file explicitly. Keep ``best.npz`` beside it
to preserve the previous best. Use the original input YAML and keep the
data, split, seed, model, dtype, loss, optimizer, monitored quantities and
batch settings unchanged. A mismatch identifies the changed field.

Both limits are cumulative. Set ``trainer.max_steps=-1`` to use the epoch
limit alone. A stop inside an epoch records a validation with
``complete=false`` and saves the next batch position. Plateau scheduling
and early stopping advance only on completed epochs.

Evaluate saved weights
----------------------

Pass ``--training-backend jax`` to the evaluation CLI. A run directory
selects the best checkpoint. A completed run with only a diagnostic
validation uses ``checkpoints/last.npz``. Pass the explicit path to
``checkpoints/last.npz`` for the latest weights. Both use EMA for
inference. Evaluation reads **all frames** in the supplied file. It does
not apply the training split automatically.

To repeat the first example's validation, extract the four validation
frames in their recorded order. Write results to a separate directory
to preserve the training metrics.

.. code-block:: bash

   run=../../runs/jax-painn
   python - <<'PY'
   import json
   from pathlib import Path
   from ase.io import Trajectory, write

   run = Path("../../runs/jax-painn")
   ids = json.loads((run / "split.json").read_text())["validation"]
   with Trajectory("../LiFePO4.traj") as source:
       write(run / "validation.traj", [source[i] for i in ids])
   PY
   curator-evaluate --training-backend jax --device cpu \
       --model "$run/checkpoints/last.npz" --data "$run/validation.traj" \
       --batch-size 2 --save-data --out "$run/eval-validation"

For a separate test set, use the best checkpoint and your own file.

.. code-block:: bash

   curator-evaluate --training-backend jax --device cpu \
       --model ../../runs/my-painn --data /absolute/path/to/test.traj \
       --batch-size 2 --save-data --out ../../runs/my-painn/eval-test

The evaluation directory contains ``metrics.json`` and ``evaluation.json``.
The ``--save-data`` flag adds ``results.npz`` with predictions in input
order. Use ``energy_mask`` and ``forces_component_mask`` when comparing
predictions with partially labeled data.

Evaluation infers a new bucket from the supplied frames. Different padded
shapes can lead to small FP32 rounding differences. To reuse the exact
shape from the LiFePO₄ example, use the Hydra form of the same command.

.. code-block:: bash

   curator-evaluate training_backend=jax "model_path=$run/checkpoints/last.npz" \
       "datapath=$run/validation.traj" "run_path=$run/eval-fixed" evaluator.batch_size=2 \
       evaluator.save_data=true 'jax.buckets=[{graphs:3,atoms:64,edges:2560}]'

Run JAX in LAMMPS
-----------------

For a single-domain short-range model trained with full neighbor lists,
see :doc:`the LAMMPS deployment guide </interface/lammps>`. Choose
``--backend jax`` for ML-IAP on CPU with optional MPI or on one Kokkos CUDA
GPU. Choose ``--backend pjrt`` for :ref:`standalone C++ inference <curator-pjrt>`
with one GPU per rank and fixed graph capacities. Both use the calibrated EMA
weights and merge LoRA during export.

Convert standard PaiNN weights
-------------------------------

JAX uses JIT automatically. Keep ``compile`` and ``deploy_model`` disabled
and ``wrapper.backend`` unset. JAX v2 checkpoints contain portable arrays
and model metadata. Earlier JAX PaiNN v1 checkpoints are readable.
Resume uses the same backend. For standard single-domain PaiNN with
version-1 calibration the converter supports Torch weights, TorchScript
and ML-IAP export. Choose new output paths.

.. code-block:: bash

   python -m curator.backends.jax.interop to-torch ../../runs/jax-painn painn-weights.pt
   python -m curator.backends.jax.interop from-torch painn-weights.pt converted.npz
   python -m curator.backends.jax.interop to-torch ../../runs/jax-painn deployed.pt --format torchscript

The converter defaults to EMA and merges active JAX LoRA updates. Supply
``--raw`` for raw weights. A bare Torch state dictionary requires
``--cutoff``. Only allow pickle loading with ``--trusted`` for a full Torch
model from a trusted source. Use ``--format mliap --element-types Li Fe P O``
to specify species order for ML-IAP.
