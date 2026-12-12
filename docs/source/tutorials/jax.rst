Training PaiNN with JAX
=======================

Set ``training_backend: jax`` to train PaiNN on energies and conservative
forces with JAX and Optax. The same ``curator-train`` command defaults to
Torch. The JAX backend supports one device, one domain and one energy head.
The examples below run on CPU.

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
     - Best EMA validation checkpoint across completed epochs. Before the
       first epoch finishes, this file can hold a provisional result.

Train on your own trajectory
-----------------------------

Use ``jax_custom.yaml`` with one ASE-readable file. Replace the input path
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
- **Model.** Defaults are three interactions, 128 features, 20 radial
  basis functions and a 5 Å cutoff. When changing the cutoff, set both
  ``data.cutoff`` and ``model.representation.cutoff`` to the same value.
  Use ``jax.dtype=float64`` for a precision check.
- **Memory.** Selected frames and their directed graphs remain in host
  memory. The reader indexes ``.traj`` files, while other ASE formats
  are read in full. Try a small split before scaling up.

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
data, split, seed, model, dtype, loss, optimizer and batching settings
unchanged. A mismatch identifies the changed field.

Both limits are cumulative. Set ``trainer.max_steps=-1`` to use the epoch
limit alone. A stop inside an epoch records a validation with
``complete=false`` and saves the next batch position. Plateau scheduling
and early stopping advance only on completed epochs.

Evaluate saved weights
----------------------

Always pass ``--training-backend jax`` to the evaluation CLI. A run
directory selects ``checkpoints/best.npz``. An explicit path to
``checkpoints/last.npz`` selects the latest weights. Both use EMA for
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

Backend limits
--------------

JAX uses ``jax.jit`` automatically. Leave ``compile`` and ``deploy_model``
disabled, ``wrapper.backend`` unset and ``trainer.accumulate_grad_batches``
at 1. Switch to :doc:`Torch <training>` for other representations,
stress training, distributed training, adapters, distillation and
TorchScript or ML-IAP exports. JAX NPZ and Lightning checkpoints use
different formats. Resuming across backends is unsupported.
