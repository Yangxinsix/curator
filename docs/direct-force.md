# Direct force training and PaiNN options

Curator normally computes forces as the negative gradient of energy. Keep the default
`gradient` strategy for a conservative potential. On the Torch backend, the
`direct` strategy trains an equivariant vector readout alongside the energy readout.
Pure direct inference works under `torch.inference_mode()`. Its forces need not
equal the negative energy gradient and can drift in energy-conserving dynamics.

## Train a direct model

Use an ASE trajectory containing both energy and force labels. The default
representation is PaiNN.

```bash
curator-train data.datapath=/path/to/train.traj run_path=./runs/direct \
  'model/force_output@model.output_modules.force_output=direct'
```

The equivalent user configuration below also sets the hidden width of the
PaiNN force head. Save it as `direct.yaml` and run `curator-train cfg=direct.yaml`.

```yaml
defaults:
  - model/force_output@model.output_modules.force_output: direct
data:
  datapath: /path/to/train.traj
run_path: ./runs/direct
model:
  output_modules:
    force_output:
      hidden_channels: 32
```

A model has one force producer. Legacy `gradient_output` dictionary overrides
and list-style `output_modules` still load. In a custom list, put the force
producer before the rescale and Hessian modules. For virial training, add
`task/outputs=energy_force_virial` to the command. The CLI and
`read_user_config` create a separate energy derivative output that leaves
the direct forces intact. Such a model still needs autograd at inference.

| Representation | Direct readout |
| --- | --- |
| PaiNN and DPA4C | Two gated blocks mix invariant scalar channels with polar-vector channels. `hidden_channels` defaults to half the smaller width, with a minimum of one. |
| MACE | An equivariant linear map selects a polar vector from the declared irreducible representations. The input must contain at least one `1o` channel. |

A new representation can implement `direct_force_feature_spec()` using
`ScalarVectorFeatureSpec` or `IrrepsFeatureSpec` from `curator.model.features`.
The first form takes tensors shaped `[atoms, scalars]` and `[atoms, 3, vectors]`.
The second takes a single tensor shaped `[atoms, irreps.dim]`. Scalar-only
representations cannot supply a direct force.

## Fine-tune a conservative model

Use this configuration fragment to keep the existing representation, energy
weights and calibration while replacing the gradient force producer.

```yaml
model_path:
  path: /path/to/curator-run
  mode: model
  transform: [direct_force]
finetune: head_only
```

The new force head starts with random weights. Train it before using its predictions.
`head_only` gives prediction heads the readout learning rate and freezes the backbone.
An explicit `task.optimizer_groups.output_modules.lr` takes precedence. Use
`finetune: full` to update the entire model. Applying the transform to an existing
direct model retains its trained head. If a source gradient module also produces
stress, virial or edge forces, configure a separate derivative module first.

The transform is also available as
`curator.model.conversion.transform_model_to_direct_force(model)`. It returns a
copy. Weight-only checkpoints record the direct strategy for reconstruction.
Keep the source architecture in the training config when saving only weights.

## Units and deployment

- A direct force uses the force calibration. Stress, virial and auxiliary energy
  gradients use energy calibration. The Hessian task on direct forces trains the
  negative force Jacobian, which need not be symmetric. It uses the force scale.
- Curator's regular TorchScript export preserves direct predictions. The LAMMPS
  package and ML-IAP routes require conservative edge gradients, so they reject
  direct models.
- JAX supports the standard conservative PaiNN configuration. It rejects direct
  heads and the Torch-specific numerical variants below during validation.

## Configure PaiNN

The default PaiNN retains its original embedding, SiLU activation, smooth cutoff
after the radial filter, and shared geometry for the built-in basis and cutoff.
The following options also work with the default gradient strategy.

```yaml
model:
  representation:
    num_interactions: 2
    activation:
      _target_: curator.layer.ScaledSiLU
    scalar_norm:
      _target_: torch.nn.LayerNorm
      _partial_: true
    layer_scales: [1.0, 1.25]
```

- `num_elements` sets the embedding table size. The row index is the atomic
  number minus `atomic_number_offset`. Set the offset to 1 for a table starting
  with hydrogen, or provide a custom `atom_embedding` module.
- `message_residual_scale`, `state_vector_scale`, `message_vector_scale`,
  `inner_product_scale` and `scalar_update_scale` default to 1.
  `norm_eps` defaults to `1e-8`. Fixed Cartesian vector biases break rotation
  equivariance, so `vector_bias` must stay false.
- `reuse_geometry: true` opts custom basis and cutoff modules into one geometry
  evaluation per forward pass. Use `cutoff_before_filter: true` only when
  reproducing older agent-curator weights with a pre-filter envelope.

### Calibrate hidden features

`layer_scales` accepts one entry per interaction. A positive number fixes a
multiplier. A null entry creates an unfitted `VarianceScale` that starts at one.
Calibration is explicit. With `layer_scales: [null, 1.25]`, fit the first layer
on representative training batches while retaining the second multiplier.

```python
from curator.train import fit_variance_scales, ensure_variance_scales_fitted

scales = fit_variance_scales(model, train_batches, num_batches=16, reset=False)
ensure_variance_scales_fitted(model)
```

Use batches on the model device. The fitter replays the selected batches in
layer execution order, excludes padded rows and saves each multiplier as a
buffer. The default `reset=True` refits all scales. Hidden feature calibration
is independent of energy and force units.
