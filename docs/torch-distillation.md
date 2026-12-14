# Distillation with the Torch engine

The Torch engine supports online and offline teacher labels, projections between representation widths, a frozen element table, and optional supervision of the energy derivative alongside direct forces. The schedule below runs in Lightning. See [JAX training](jax.md) for the native JAX teacher formats and supported targets.

## Match final node features

Use a teacher that exposes the final scalar node representation under `_node_final_feature`. Curator PaiNN and MACE expose this tensor. Set `task.teacher_node_features` to its width. The student learns a linear projection from its own representation width. Use the same species mapping, geometry, and neighbor coverage for teacher and student.

```bash
curator-train data.datapath=frames.traj run_path=student \
  task/outputs=energy_force_node_feature_distill \
  task.teacher_node_features=128 \
  task/distill=online task.distill.teacher_model_path=teacher/model_path/last.ckpt \
  +task.loss_weights.node_feature_distill=1.0
```

The example uses a teacher with 128 scalar channels. The preset retains the original 224-channel and 1000.0 loss-weight defaults for existing projects. Inspect the feature and label losses before choosing a weight. The energy and force terms still use reference labels. The feature loss uses only real labeled atoms and ignores padded nodes. Validation omits this auxiliary objective and the projection head.

Switch to `task/distill=offline` to generate `student/distill_dataset/dataset.sqlite`. The SQLite column `teacher_node_features` holds a matrix with one row per atom in each structure. Use `task.distill.teacher_labels_path=/absolute/path/dataset.sqlite` and omit the checkpoint to reuse the file. Keep the original frame order. Regenerate the file after changing the teacher, species mapping or geometry.

## Initialize PaiNN with a teacher embedding

The following optional override works with or without a distillation task.

```bash
curator-train data.datapath=frames.traj run_path=projected \
  +model/atom_embedding@model.representation.atom_embedding=projected_teacher \
  model.representation.atom_embedding.embeddings=/absolute/path/elements.npy
```

Supply a finite two-dimensional NumPy array. Each row represents one element. The lookup index equals the atomic number minus `model.representation.atomic_number_offset` plus `model.representation.atom_embedding.index_offset`. With the default offsets, row 1 is hydrogen. Set `model.representation.atom_embedding.index_offset=-1` when row 0 is hydrogen. The table stays frozen and the projection into the PaiNN width is trainable. Keep the file available when rebuilding a model from its configuration.

## Train a direct force head with an energy derivative

```bash
curator-train data.datapath=frames.traj run_path=direct \
  task/outputs=energy_force_gradient_distill \
  task.loss_weights.energy_gradient_distill=1.0
```

This preset selects a direct force head and also differentiates the predicted energy with respect to positions during training. Both terms compare with the same reference forces. Each uses its own calibration and the same validity mask. No separate teacher checkpoint is needed. Evaluation returns the direct forces. The auxiliary loss alone does not guarantee energy conservation.

To convert a previously trained conservative checkpoint, select `model_path.mode=model` with `model_path.transform=[direct_force]` in the model source mapping. The direct head starts with new parameters. For a checkpoint with an existing direct head, the student loader adds the requested auxiliary output and preserves calibrated weights.

For Hessian targets use the existing `energy_force_hessian_distill` or `energy_force_teacher_projected_hessian_distill` task. The default force strategy remains conservative. Use `model/force_output@model.output_modules.force_output=direct` to differentiate a direct force model. This yields the negative Jacobian of the direct force, which can be nonsymmetric. The label conversion uses the scale of the force producer. Full Hessians require quadratic storage, so start offline generation with `task.distill.batch_size=1`.

## Reduce a distillation weight after validation

Append the following arguments to the feature-training command, replacing the example target MAE with a value in the dataset's force units.

```bash
+trainer/callbacks@trainer.callbacks.feature_schedule=distill_loss_weight_schedule \
trainer.callbacks.feature_schedule.output_name=node_feature_distill \
trainer.callbacks.feature_schedule.monitor=val_forces_mae \
trainer.callbacks.feature_schedule.reference_value=0.03 \
trainer.callbacks.feature_schedule.relative_tolerance=0.05 \
trainer.callbacks.feature_schedule.factor=0.5
```

The first complete fitting validation with force MAE below 0.0315 halves the weight once. The callback skips sanity checks, incomplete gradient accumulation, and missing or invalid metrics. Checkpoints retain the original weight and reduction step. A resumed run must use the same schedule. For multi-domain data, use an aggregate such as `val_forces_mae_global` or an explicitly logged domain metric.
