# DPA4C in Torch and JAX

Curator provides two DPA4C presets. Both infer species from the training data,
use 16 Bessel basis functions and share a 6 Å cutoff with the neighbor list.
Use `data.cutoff=5.0`, for example, to change the cutoff in both places.

| `model/representation` | Channels, maximum degree, radial modes | SiLU readout | Scalar features | Vector features | Native CUDA |
|---|---|---|---|---|---|
| [dpa4c](../curator/configs/model/representation/dpa4c.yaml) (Nano) | 8, 2, 0 | 3 × 96 | 70 | 4 | FP32 |
| [dpa4c_small](../curator/configs/model/representation/dpa4c_small.yaml) (Small) | 32, 3, 4 | 3 × 128 | 155 | 8 | FP32 or FP64 |

## JAX training

Use either preset with the [JAX backend](jax.md). Run these smoke tests
from `example/train` with the JAX extra installed. Infer bucket capacities
for the chosen cutoff.

```sh
curator-train cfg=jax.yaml model/representation=dpa4c jax.buckets=[] run_path=../../runs/jax-nano
curator-train cfg=jax.yaml model/representation=dpa4c_small jax.buckets=[] run_path=../../runs/jax-small
```

The [JAX descriptor](../curator/backends/jax/models/dpa4c.py) computes
the pair network once per ordered species pair and aggregates all moment
degrees in a single reduction. Both `reference` and `auto` select JAX
operations. The native CUDA column above applies to Torch.

Use conservative energy gradients for forces and stress. Single-domain
checkpoints trained with full directed neighbor lists support the [JAX and
PJRT deployment paths](jax.md#run-a-jax-model-in-lammps). At the Python
level, `DPA4C.from_torch` reads a matching Torch representation state
dictionary and validates the species, calibration and angular tables.
The command-line weight converter remains specific to PaiNN.

## Torch training and export

Run either example from `example/train` with Curator installed. The first
uses energy gradients for forces. The second trains an equivariant direct
force head. These quick runs each use one training and one validation batch.
Remove the three `trainer.*` overrides for the full example.

```sh
curator-train cfg=config.yaml model/representation=dpa4c \
  run_path=../../runs/dpa4c trainer.limit_train_batches=1 \
  trainer.limit_val_batches=1 trainer.num_sanity_val_steps=0

curator-train cfg=config.yaml model/representation=dpa4c_small \
  model/force_output@model.output_modules.force_output=direct data.batching=auto \
  run_path=../../runs/dpa4c_small trainer.limit_train_batches=1 \
  trainer.limit_val_batches=1 trainer.num_sanity_val_steps=0
```

Either preset supports both force paths. Direct forces need not conserve
energy. Add `task/outputs=energy_force_virial` to supervise a separate
energy-derived virial when the dataset includes virial labels. Use the
default conservative forces for LAMMPS deployment.

The example writes `compiled_model.pt` under the selected run directory.
TorchScript uses the reference implementation for both presets. A native
CDESC package supports conservative FP32 Nano with the readout shown above.
Small uses the Torch path for deployment. DPA4C uses Curator checkpoints
and has no DeePMD weight importer or charge/spin conditioning.

## Select a backend

`model.representation.inference_backend` controls eager training and
inference. Its default, `reference`, runs Torch operations on CPU or CUDA.
For native execution append the following overrides on a CUDA host with
Ninja and a compatible CUDA compiler.

```sh
device=cuda trainer.accelerator=gpu model.representation.inference_backend=native
```

`native` requires a supported profile and matching parameter and edge
precision. `auto` warns and falls back to Torch if the profile, device or
extension loader is unavailable. Execution errors propagate.

- **Nano** tabulates the learned radial network every 0.002 Å. Choose a
  cutoff divisible by this step. The CUDA kernel evaluates atomic energies,
  forces and features. Backpropagation replays the differentiable Torch
  formulas. Updating weights or calibration invalidates the table.
- **Small** keeps the learned radial network and readout in Torch. CUDA
  computes sparse polynomial contractions with support for double backward
  through a force loss.

## Use the representation features

The [representation](../curator/model/dpa4c.py) maps radial functions and
[Cartesian angular moments](../curator/model/descriptor/dpa4c.py) to local
invariants. `set_calibration(mean, std)` normalizes these channels before the
atomic readout. Global energy rescaling and element shifts are separate.

For `N` local atoms, `properties.node_feat` has shape `[N, scalar_channels]`
and `properties.node_vect` holds degree-one polar vectors with shape
`[N, 3, vector_channels]`. The direct force and response heads share this
contract. Given a representation and a prepared graph, pack all channels
for a response head with their associated e3nn irreps.

```python
features = representation(graph)
spec = representation.response_feature_spec()
flat = spec.flatten(features)
assert flat.shape[-1] == spec.irreps.dim
```

See the [backend dispatch](../curator/model/dpa4c_backend.py),
[Small contraction plans](../curator/model/dpa4c_small.py) and
[CUDA kernels](../curator/native/dpa4c/) for implementation details.
[Local descriptor training](descriptor_training.md) covers edge conventions
and the common gradient output.

From the repository root, run the focused CPU checks with
`python -m pytest -q test/model/test_dpa4c*.py test/model/test_cdesc.py -k dpa4c`.
CUDA parity cases require `CURATOR_TEST_CUDA=1` and a compatible GPU.
