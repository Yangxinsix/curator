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
| Native kernels | [native](../curator/native) | CPU neighbors and MTP C++/CUDA kernels. Python wrappers select the implementation. |
| Torch input pipeline | [data](../curator/data) | Database access, readers, graph transforms, collation, sampling, padding and data modules. |
| Torch model layers | [layer](../curator/layer) | Geometry and readouts at package level, message passing in `interaction/`, electrostatics and repulsion in `physics/`, features in `feature/` and backend-specific layers in `wrappers/`. |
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
