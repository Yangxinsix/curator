# Curator code map

Start with the [public API](../curator/api) and [direct tool examples](direct-tools.md).
[Structured CLI calls](../curator/commands/tools.py) and [MCP workers](../curator_mcp/_worker.py) use the same Python operations. For training the public path is
`curator-train` → [Hydra entry points](../curator/commands/hydra_entrypoints.py)
→ [training dispatch](../curator/commands/train.py). Configuration composition
and sequence normalization live in [config_utils.py](../curator/config_utils.py).
The default Torch path constructs a Lightning module. The JAX path validates the
resolved configuration before importing the numerical runtime.

## Where a change belongs

| Responsibility | Location | Typical change |
|---|---|---|
| Commands and defaults | [commands](../curator/commands), [configs](../curator/configs) | Add a CLI option or a Hydra preset. Keep reusable numerical work out of command handlers. |
| Shared data rules | [core](../curator/core) | Split IDs, job partitions, batch capacities, index and topology caches, statistics, artifact serialization. Keep these importable without Torch, Lightning or JAX. |
| Native kernels | [native](../curator/native) | [CPU and CUDA neighbor search](batched_neighbors.md#multiple-cutoffs-in-one-traversal), CUDA kernels for local descriptors, PaiNN messages and MACE radial projection reuse. |
| Torch input pipeline | [data](../curator/data) | Database access, readers, graph transforms, collation, sampling, padding and data modules. |
| Torch model layers | [layer](../curator/layer) | Geometry and readouts at package level, message passing in `interaction/`, electrostatics and repulsion in `physics/`, features in `feature/` and backend-specific layers in `wrappers/`. |
| Distributed messages | [graph](../curator/graph) declares Torch layer inputs and scopes exchange to one evaluation. [JAX](../curator/backends/jax/distributed.py) packs and restores node feature trees. |
| Torch potentials | [model](../curator/model) | Representations, domain mapping in `multi_domain.py`, checkpoint upgrades and historical class names in `compat.py`. |
| External models | [model/adapter](../curator/model/adapter), [model/external](../curator/model/external), [model/foundation](../curator/model/foundation), [model/conversion](../curator/model/conversion) | Select an external loader, wrap a backbone, look up a pretrained model or convert weights. |
| Torch optimization | [model/lit_module.py](../curator/model/lit_module.py), [train](../curator/train) | Lightning lifecycle, output definitions, loss reductions, callbacks, metrics and teacher labels. |
| JAX training and evaluation | [backends/jax](../curator/backends/jax) | Native JAX models, objectives and training. See the map below and the [JAX guide](jax.md). |
| Application stages | [evaluate](../curator/evaluate), [select](../curator/select), [label](../curator/label), [simulate](../curator/simulate) | Evaluation, acquisition, labeling or dynamics. Simulation already separates protocols, engines, execution, callbacks and uncertainty. |
| Integrations | [curator_mcp](../curator_mcp), [interface](../interface), [curator/interface](../curator/interface) | MCP operations, external engine integrations and Python bridges. |
| Examples and checks | [example](../example), [benchmarks](../benchmarks), [test](../test), [scripts](../scripts) | Runnable inputs, reproducible comparisons, regression tests and maintenance scripts. |

Tests follow their subsystem under `test/{commands,data,model,train,backends/jax,select,simulation,mliap}`.
Common fixtures stay in [test/conftest.py](../test/conftest.py). Run
`python -m pytest -q test/backends/jax` for the optional backend or
`python -m pytest -q test` for the whole checkout.

## How to trace an operator

`training_backend` selects Torch (default) or [JAX](jax.md). Neighbor search
chooses integer pairs and periodic images. The model recomputes the Cartesian
vector `positions[j] - positions[i] + shift @ cell` for each center `i` and
neighbor `j`. Gradients flow through geometry with the topology held fixed.
For JAX in LAMMPS, the [edge kernel](../curator/backends/jax/lammps/kernel.py)
uses the image-corrected vectors supplied by the pair style and differentiates
energy with respect to those vectors. LAMMPS scatters the forces and tallies the virial.

| Operation | Start here | Implementation and boundary |
|---|---|---|
| CPU topology | [native_edges](../curator/core/topology.py) | `curator.native.neighbor_pairs` calls [neighbors](../curator/native/neighbors/neighbors.cpp) through the installed `_neighbors` extension. Expand half pairs to directed edges, negate reverse shifts and sort by center. |
| Live topology | [Torch](../curator/simulate/_neighbors.py) and [JAX](../curator/backends/jax/data/live.py) | [ASE and TorchSim](simulation-neighbors.md) select a neighbor backend and check the capacity of device buffers. |
| ACE | [Torch formula](../curator/model/ace.py) → [adapter](../curator/model/ace_backend.py) → [CUDA](../curator/native/ace) | Species and radial channels index a neighbor density. Real spherical tensor contractions feed a linear atomic readout. |
| CACE | [Torch formula](../curator/model/cace.py) → [adapter](../curator/model/cace_backend.py) → [CUDA](../curator/native/cace) | Cartesian monomials, element embeddings and radial mixing produce scalar features. The Torch readout supplies the descriptor gradient. |
| DPA4C | [Torch formula](../curator/model/dpa4c.py) → [adapter](../curator/model/dpa4c_backend.py) → [CUDA](../curator/native/dpa4c) | [Nano and Small](dpa4c.md) share [angular functions](../curator/model/descriptor/dpa4c.py). Nano exports a compressed radial table. [Small](../curator/model/dpa4c_small.py) uses a separate differentiable CUDA extension. |
| MTP | [Torch formula](../curator/model/mtp.py) → [adapter](../curator/model/mtp_backend.py) → [CUDA](../curator/native/mtp) | [Basis enumeration](../curator/core/mtp_basis.py) defines contractions of Cartesian moments. Torch and JAX share the enumeration. |
| NEP | [Torch formula](../curator/model/nep.py) → [adapter](../curator/model/nep_backend.py) → [CUDA](../curator/native/nep) | Pair-dependent radial expansions and spherical harmonic densities feed an atomic network. |
| PaiNN message sum | [interaction](../curator/layer/interaction/painn_message.py) → [eligibility](../curator/native/painn) → [CUDA](../curator/native/painn/messages.cu) | [Optional fusion](painn-cuda.md) shares FP32 message and gradient kernels between JAX and eager Torch inference. Torch retains a Triton fallback. Higher Torch derivatives use a differentiable pullback. |
| MACE | [Torch](../curator/layer/interaction/mace_cueq.py) and [JAX](../curator/backends/jax/models/mace_cueq.py) | [Channel tiling](../curator/native/mace/tiles.py) and [optional cuEquivariance products](jax-mace.md) preserve per-edge derivatives when reusing projections. |
| JAX geometry and pooling | [geometry](../curator/backends/jax/ops/geometry.py) → [reductions](../curator/backends/jax/ops/reductions.py) | `edge_vectors` uses the current cell under strain. `edge_directions` masks padding before computing norms. Models mask messages and atomic outputs before `sum_per_graph`. `energy_and_forces` differentiates summed energies with respect to positions. [Observables](../curator/backends/jax/tasks/observables.py) also differentiate strain. |
| JAX equivariant operators | [equivariant](../curator/backends/jax/models/equivariant.py) | MACE, NequIP and Allegro use `mix_channels` to keep atoms or edges on the first axis. NequIP and Allegro also share `tensor_product`, which uses multiplication or a normalized inner product for scalar couplings and Clebsch-Gordan coefficients for other paths. |

The [shared descriptor adapter](../curator/model/descriptor/backend.py) handles
native dispatch, versioned input caches and gradient replay for ACE, CACE,
MTP and DPA4C. [Row grouping](../curator/model/descriptor/native.py) preserves
edge order and ghost neighbors. ACE, CACE and MTP share [Torch radial
terms](../curator/model/descriptor/radial.py) and [CUDA formulas](../curator/native/radial.h).
The [extension loader](../curator/native/extension.py) builds bindings and CUDA
kernels on demand. MTP and NEP use [dual.h](../curator/native/dual.h) for
directional derivatives and exercise their `_math.h` headers in C++ host tests.

Trace `evaluate` for [training and its gradient conventions](descriptor_training.md).
Trace [bind_edge_kernel](../scripts/benchmarks/descriptor_runtime.py) for
atomic energies and edge gradients in the CUDA benchmark. The [CDESC exporter](../curator/model/descriptor/cdesc.py) packages
weights and calibration for [LAMMPS](../interface/README.md), which calls the
`_cuda.h` interfaces directly and accumulates forces. The separate
[ML-IAP bridge](../curator/simulate/lammps_mliap_interface.py) calls Python models.

## LAMMPS deployment

Start with a [deployment example](../interface/README.md). Each layer owns a different part of a run.

| Concern | Entry point |
| --- | --- |
| CLI and model loading | [deploy.py](../curator/commands/deploy.py) selects the checkpoint and handles legacy formats. [JAX interop](../curator/backends/jax/interop.py) converts eligible PaiNN weights on CPU. |
| Model package | [export.py](../curator/simulate/lammps_package/export.py) checks a calibrated Torch graph or verifies JAX weights and calibration, then publishes the manifest last. [manifest.py](../curator/simulate/lammps_package/manifest.py) checks files and capabilities without loading Torch. |
| Simulation | [LammpsEngine](../curator/simulate/engines/lammps/engine.py) writes the structure, launches LAMMPS and converts the dump. [runtime.py](../curator/simulate/engines/lammps/runtime.py) checks the rendered input and launcher flags. |
| Runtime selection | [pair_curator.cpp](../interface/pair_curator.cpp) dispatches the selected model. [curator_model_manifest.cpp](../interface/curator_model_manifest.cpp) independently validates the package for direct LAMMPS runs. |
| Execution | [TorchScript](../interface/pair_curator_torch.cpp) folds periodic images, [ML-IAP](../curator/simulate/lammps_mliap_interface.py) exchanges features, and [native CUDA](../interface/native/pair_curator_desc_kokkos.cpp) dispatches the model and accumulates observables. |
| JAX execution | The [ML-IAP adapter](../curator/backends/jax/lammps/unified.py) packs [local or partitioned graphs](../curator/backends/jax/lammps/graph.py). The [kernel](../curator/backends/jax/lammps/kernel.py) computes calibrated atomic energies and edge derivatives. The [CUDA bridge](../curator/backends/jax/lammps/cuda.py) shares single-GPU arrays via DLPack. |
| MPI communication | [Host ML-IAP](../interface/ML-IAP/pair_mliap.cpp) for Torch and JAX, and [PJRT](../interface/pjrt/curator_pjrt_mpi.h) for JAX, share [LAMMPS brick communication](../interface/distributed/curator_halo.h). [Torch](../curator/graph/torch.py) and [JAX](../curator/backends/jax/lammps/halo.py) each define the reverse exchange for autodiff. |
| Native CUDA data | The [CDESC reader](../interface/native/curator_cdesc.cpp) validates model fields. The [Kokkos adapter](../interface/native/descriptor_neighbors.cpp) caches the directed neighbor graph and refreshes edge vectors. It preserves ghost indices for LAMMPS reverse communication. |
| Native CUDA inference | The [model dispatcher](../interface/native/descriptor_model.cpp) evaluates MTP, NEP, ACE, CACE or DPA4C Nano on that graph. The pair style scatters edge derivatives to forces and tallies virials. The optional [pressure compute](../interface/native/compute_curator_pressure_kokkos.cpp) reuses the global virial for each force evaluation. |

### Register an external Torch layer

[Built-in registrations](../curator/graph/builtins.py) cover PaiNN, NequIP
and MACE, including the density variants. A compatible external model can
use the same [ML-IAP MPI path](../interface/README.md#mpi-with-ml-iap).
For example, suppose `model` is a Curator `NeuralNetworkPotential` whose
`MessageBlock.forward(node_feat, node_attr, edge_idx, edge_features)`
returns updated node features and an optional node skip tensor. Register
the class in the process exporting the model.

```python
from curator.graph.torch import register_message_passing
from curator.simulate.lammps_package import export_lammps_package
from your_package.layers import MessageBlock

register_message_passing(MessageBlock, inputs=("node_feat", "node_attr"))
export_lammps_package(model, "runs/external", backend="mliap", species=["H", "O"])
```

The wrapper exchanges the named inputs in one call and trims node outputs
to owned rows. Include every required node field, even static attributes.
For a mixed result such as `(nodes, edge_features)`, specify `outputs=(0,)`.
Inputs and node outputs must have the node axis first. Use
`reverse_edges=True` for layers that receive at `edge_idx[:, 1]`, as in
MACE. All layers must agree on direction. The adapter reverses both indices
and displacement while preserving the original force slots.

Each registered call must use one neighborhood and execute on every rank,
including empty partitions. The ordinary forward pass still needs to
produce a calibrated sum of atomic energies with conservative edge
derivatives. The export stores the declarations on its copy. Make the
model's Python classes importable in LAMMPS. Training uses the original
modules. See the [folded-graph tests](../test/model/test_builtin_message_passing.py)
for checks of forces and gradients across partitions.

## Training management

The selected engine owns batches, autodiff, device communication, optimizer
updates and checkpoint serialization. A completed validation is the point
where both engines use the same code.

1. [Torch reductions](../curator/train/reduction.py) and [JAX metrics](../curator/backends/jax/tasks/metrics.py)
   accumulate physical error sums and valid counts. [core/validation.py](../curator/core/validation.py)
   combines these by output, domain and species and identifies the units.
2. [core/training.py](../curator/core/training.py) takes a `Validation` event
   and returns the next `TrainingState` and a `Decision`. It has no training
   framework imports. A validation sequence number prevents replaying a
   decision. The epoch, consumed batches, optimizer updates and framework step
   remain separate.
3. [train/management.py](../curator/train/management.py) binds the standard
   Lightning checkpoint and early stopping callbacks to these decisions.
   [train/callbacks.py](../curator/train/callbacks.py) handles EMA and plateau
   scheduling. [JAX engine](../curator/backends/jax/train/engine.py) uses the
   same policy directly after validation. [JAX callbacks](../curator/backends/jax/train/callbacks.py)
   validate supported settings and advance native learning rates. The
   temporary Torch loop uses its existing validation hook for selection.
4. [core/artifacts.py](../curator/core/artifacts.py) normalizes paths and reads
   the versioned `manifest.json` training section. [Torch artifacts](../curator/commands/training_artifacts.py)
   and the JAX engine write the record. [Training results](../curator/api/operations.py)
   include its status and selected checkpoint paths.

Add a shared decision in `core/training.py` and exercise it with
[policy tests](../test/train/test_training_policy.py). Add a cross-backend
measurement to [the validation comparison](../test/backends/jax/test_cross_backend_validation.py).
Numerical kernels and device state stay in each engine.

## JAX packages

| Package under `curator.backends.jax` | Contents |
|---|---|
| [Top level](../curator/backends/jax) | `runner.py` validates and dispatches, `registry.py` maps representation selectors, `checkpoint.py` saves and restores NPZ state, `interop.py` handles PaiNN conversion. |
| [data](../curator/backends/jax/data) | `sources` and `cache` read datasets and cached topology, `frames` and `labels` build host graphs, `datasets` creates training domains, `batching` packs static shapes. |
| [ops](../curator/backends/jax/ops) | Differentiable edge geometry, graph reductions and force evaluation shared by representations. |
| [lammps](../curator/backends/jax/lammps) | `payload` packages calibrated EMA weights. `unified` handles ML-IAP callbacks, `graph` packs neighbors, `kernel` differentiates edge vectors and `cuda` shares device buffers. `host_exchange` serves CPU MPI. `pjrt` exports the single-rank and halo programs for the [standalone C++ pair style](../interface/pjrt/README.md). |
| [models](../curator/backends/jax/models) | `factory` builds, loads and transfers models. Each representation has its own module alongside shared `equivariant` and `descriptors` functions. `finetune` handles freezing and LoRA. |
| [tasks](../curator/backends/jax/tasks) | `observables` differentiates energy, `calibration` restores units, `objectives` handles masks and reductions, `metrics` reports physical errors, `torchmetrics` adds optional CPU metrics, `distill` supplies teachers. |
| [train](../curator/backends/jax/train) | `engine` owns the loop, `pipeline` supplies batches, `step` and `updates` compute gradients, `optim` updates weights, `callbacks` validates settings and schedules the learning rate, `loggers` emits scalars. |

For a new representation, add the implementation under `models/`, register
its Curator selector in `registry.py`, then exercise initialization, gradients,
checkpoint reload and the Hydra preset in `test/backends/jax/`. For a new metric
use `tasks/metrics.py` and test masks and units before adding a logger name.
Keep optional Torch integrations on the host side of the JIT boundary.

## Import compatibility

Existing CLI commands, Hydra targets, NPZ metadata and the public
`curator.layer`, `curator.model.conversion` and `curator.model.foundation` names
are preserved. Older Torch object checkpoints can resolve the moved layer
modules. A newly pickled object may require the newer package layout.

For JAX, `runner.train`, `runner.evaluate`, `data.collate`, `models.load_model`
and `python -m curator.backends.jax.interop` keep their paths. The original
PaiNN modules `painn`, `step`, `metrics` and `engine` re-export their public
entry points. Use the following paths for new code and update direct imports of
the other development modules.

```python
from curator.backends.jax.data import Frame, collate
from curator.backends.jax.models.painn import PaiNN
from curator.backends.jax.models.mace import MACE
from curator.backends.jax.tasks.calibration import Calibration
from curator.backends.jax.tasks.metrics import evaluator
from curator.backends.jax.train.step import make_step
```
