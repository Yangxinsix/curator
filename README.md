<p align="center">
  <img src="https://raw.githubusercontent.com/Yangxinsix/curator/main/assets/brand/curator-wordmark.png" alt="CURATOR" width="680">
</p>

<p align="center">
  <strong>Active learning for machine-learned interatomic potentials.</strong>
  <br>
  Train, explore, select, label, evaluate, and deploy from one modular toolkit.
</p>

<p align="center">
  <a href="https://pypi.org/project/curator-torch/"><img src="https://img.shields.io/pypi/v/curator-torch?style=flat-square&color=65a8e0" alt="PyPI version"></a>
  <a href="https://curator-gnn.readthedocs.io/en/latest/"><img src="https://img.shields.io/badge/docs-latest-65a8e0?style=flat-square" alt="Documentation"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-171b1f?style=flat-square" alt="MIT license"></a>
  <a href="https://doi.org/10.26434/chemrxiv-2024-p5t3l"><img src="https://img.shields.io/badge/DOI-10.26434%2Fchemrxiv--2024--p5t3l-65a8e0?style=flat-square" alt="Paper DOI"></a>
</p>

<p align="center">
  <a href="#why-curator">Why CURATOR</a> ·
  <a href="#installation">Installation</a> ·
  <a href="#quick-start">Quick start</a> ·
  <a href="#command-line-tools">CLI</a> ·
  <a href="#configuration-and-outputs">Configuration</a> ·
  <a href="#citation">Citation</a>
</p>

---

CURATOR is a config-driven framework for building robust machine-learned interatomic potentials (MLIPs). It brings equivariant neural networks, model fine-tuning and knowledge distillation, atomistic simulation, uncertainty-aware batch selection, first-principles labeling, evaluation, and deployment into a single workflow.

<p align="center">
  <b>Reference data</b> &nbsp;→&nbsp; <b>Train</b> &nbsp;→&nbsp; <b>Simulate</b> &nbsp;→&nbsp; <b>Select</b> &nbsp;→&nbsp; <b>Label</b> &nbsp;↺
  <br>
  <sub>Evaluate throughout the loop · Deploy when the potential is ready</sub>
</p>

Every stage can run independently, while [MyQueue](https://myqueue.readthedocs.io/) can connect the stages into autonomous, iteration-aware HPC workflows.

## Why CURATOR

| | Where CURATOR is strongest |
|---|---|
| **Models** | **PaiNN · NequIP · MACE · Allegro · eSEN · ACE · CACE · DPA4C · MTP · NEP.** Train native architectures and [local descriptor models](docs/descriptor_training.md) or adapt external backbones such as MatGL. |
| **Training** | Train with PyTorch Lightning or the [native JAX engine](docs/jax.md). Both share validation and checkpoint management. Torch supports LoRA, [direct forces](docs/direct-force.md) and [node-feature and Hessian distillation](docs/torch-distillation.md). |
| **Exploration** | Run ASE or **TorchSim** directly, or use **`pair_style curator`** and **`pair_style mliap unified`** in LAMMPS. |
| **Uncertainty** | **Uncertainty-aware simulation** Ensemble disagreement and Mahalanobis distance can be evaluated at run time, globally or per atom. |
| **Selection** | Select structures using gradient or latent features with LCMD, DIRECT/BIRCH, MaxDist, MaxDet or CUR. [KME v2](curator/select/README.md) adds pool-calibrated Q5 maps and anchored selection. |
| **Labeling** | VASP and GPAW adapters for DFT labeling. |
| **Evaluation** | Built-in energy/force metrics and diagnostic plots support. |
| **Deployment** | Run a [LAMMPS model package](interface/README.md) with ML-IAP, TorchScript, [JAX](docs/jax.md#run-a-jax-model-in-lammps), [C++/PJRT](interface/pjrt/README.md) or native CUDA kernels for ACE, CACE, DPA4C Nano, MTP and NEP. ML-IAP supports ensembles and Mahalanobis distance. |

All stages use the same YAML configuration system without requiring the full workflow to run as one monolith.

## Installation

Install PyTorch for the CPU or CUDA environment you intend to use, following the [official PyTorch instructions](https://pytorch.org/get-started/locally/), then install CURATOR.

### Stable release

```bash
python -m pip install --upgrade pip
python -m pip install curator-torch
```

The PyPI 1.1.1 release predates this quick start and the native neighbor list. Use the source installation below for the examples on this branch. Building the native neighbor list requires a C++17 compiler and Python development headers.

### Latest development version

```bash
git clone https://github.com/Yangxinsix/curator.git
cd curator
python -m pip install -e .
```

The current development branch requires Python 3.10 or newer.

### Optional extras

| Extra | Install command | Adds |
|---|---|---|
| Performance extras | `python -m pip install "curator-torch[opt]"` | `torch-scatter` plus the alternative ASAP3 and matscipy neighbor backends |
| cuEquivariance | `python -m pip install "curator-torch[cueq]"` | NVIDIA cuEquivariance acceleration |
| TorchSim | `python -m pip install "curator-torch[torchsim]"` | TorchSim simulation backend |

> [!NOTE]
> GPU packages are platform-specific. Confirm that the PyTorch, CUDA, and cuEquivariance builds are compatible before installing acceleration extras.

For the source checkout, see [training, data and deployment checks](docs/integration.md)
for shared frame IDs, checkpoint compatibility and reproducible comparisons.
Use `.[selection]` for DIRECT, `.[kme]` for the KME v2 selectors and `.[mcp]` for the [MCP servers](docs/direct-tools.md).

### Optional JAX training

Install the JAX extra and run [the CPU example](example/train/jax.yaml) from a source checkout.

```bash
python -m pip install -e '.[jax]'
(cd example/train && JAX_PLATFORMS=cpu curator-train cfg=jax.yaml)
```

The eight-step example writes NPZ checkpoints to `runs/jax-painn/checkpoints/`.
Select PaiNN, MACE, NequIP, MTP, NEP, Allegro or eSEN with
`model/representation`. Use `model=qeq` for Gaussian charge equilibration.
The [JAX guide](docs/jax.md) covers model differences, physical targets,
fine-tuning, local devices, resume and evaluation. Start with the YAML for
[custom data](example/train/jax_custom.yaml), [MACE](example/train/jax_mace.yaml),
[stress](example/train/jax_stress.yaml), [multiple domains](example/train/jax_multi_domain.yaml)
or [distillation](example/train/jax_distill.yaml).
The JAX preset uses the same Lightning CSV logger and configured validation
metrics as Torch. Use `monitor: val_forces_rmse_global` to compare force
errors across domains. Read `manifest.json` for the ranking metric, units
and checkpoint paths. See [logging and callback support](docs/jax.md#lightning-loggers-callbacks-and-metrics).
The quick start below uses the default Torch backend.

## Quick start

### 1. Train a LiFePO₄ model on CPU

Start in the repository root after installing from source. The short PaiNN example trains for one epoch on 16 structures and validates on four. It writes a checkpoint to `runs/train/model_path/` and exports `runs/train/compiled_model.pt`. To train on more structures, edit the split sizes and epoch count in [the example config](example/train/config.yaml).

```bash
(cd example/train && curator-train cfg=config.yaml)
```

### 2. Evaluate the trained checkpoint

Run from the repository root. The following command checks predictions on all 2,257 structures in the example trajectory, including those used for training.

```bash
curator-evaluate \
  --data example/LiFePO4.traj \
  --model runs/train/model_path \
  --device cpu \
  --out runs/evaluate
```

Metrics and plots are written to `runs/evaluate/LiFePO4/`:

```text
runs/evaluate/LiFePO4/
├── metrics.json
├── parity_energy.png
├── parity_forces_xyz.png
├── hist_energy_error.png
├── hist_force_error_norm.png
└── bar_force_mae_by_element.png
```

Add `--save-data` to also write `results.npz`, or `--no-plot` for metrics-only evaluation.

**Using an older checkpoint?** Energy-derived forces now share the energy scale in training and inference. Recheck force and stress errors on held-out data and re-export existing TorchScript and ML-IAP models from their original checkpoints. See [energy scaling and checkpoint migration](docs/source/tutorials/training.rst#energy-scaling-and-checkpoint-migration) for a comparison with historical predictions.

### 3. Run the active-learning stages

The following commands are templates. Supply your own YAML paths, point each stage to the preceding artifacts, and configure the electronic-structure calculator before running the labeling stage.

```bash
curator-train    cfg=train.yaml
curator-simulate cfg=simulate.yaml
curator-select   cfg=select.yaml
curator-label    cfg=label.yaml
```

```text
dataset ──▶ train ──▶ model ──▶ simulate ──▶ pool ──▶ select ──▶ indices
   ▲                                                                  │
   └──────────────────────────── label ◀──────────────────────────────┘
```

Ready-to-edit examples live in [`example/`](example/), while reusable defaults and component groups live in [`curator/configs/`](curator/configs/).

## Command-line tools

See [Direct tools](docs/direct-tools.md) for a CPU quick start using Python, CLI or the optional MCP server. Run `curator-doctor --json` to check the active installation. Add `--dry-run --json` to preview a single configured job before execution.

For variable-size structures, preview real graph costs with `curator-inspect buckets DATA --batch-size 16 --cutoff 5 --json`. Set `data.batching=auto` to use [automatic graph buckets](docs/auto-bucketing.md) in Torch or JAX training. Use `curator-train --tune-buckets --help` for optional throughput trials.

| Command | Purpose |
|---|---|
| `curator-doctor` | Show interpreter, package, revision, command paths and optional dependencies. |
| `curator-inspect` | Inspect a dataset, preview graph buckets or query a model or the offline foundation catalog. |
| `curator-predict` | Predict properties for unlabeled structures or stream results to JSONL. |
| `curator-train` | Train, resume, or fine-tune a potential; optionally deploy the best checkpoint. |
| `curator-tmptrain` | Run the lightweight training loop with the shared model and loss definitions. |
| `curator-simulate` | Run supported ASE, TorchSim and [LAMMPS](interface/README.md) tasks. See the [simulation inventory](docs/selection_and_branch_inventory.md) for engine limits. |
| `curator-mcp` | Run the full MCP service, including training, deployment, simulation and the direct tools. |
| `curator-mcp-direct` | Expose only the seven isolated direct operations over stdio. |
| `curator-select` | Compute features and select an informative batch from a structure pool. |
| `curator-label` | Label selected structures with a configured electronic-structure calculator. |
| `curator-evaluate` | Evaluate checkpoints or ensembles and export metrics, plots, and predictions. |
| `curator-deploy` | Export a versioned LAMMPS package, raw TorchScript or an ML-IAP model. |
| `curator-convert` | Upgrade checkpoints or convert model backends, formats, and domain structure. |
| `curator-workflow` | Submit the iterative pipeline through MyQueue. |

After the quick start, export a model package and run three NVE steps using
a [Curator-enabled LAMMPS build](interface/README.md#build-lammps).

```bash
curator-deploy runs/train/model_path --target lammps \
  --element-types Li O P Fe --target-path runs/lammps-painn
(cd example/simulate/lammps && CUDA_VISIBLE_DEVICES="" curator-simulate cfg=simulate.yaml)
```

The default ML-IAP export converts standard single-domain JAX PaiNN to
Torch. To run any of the seven short-range JAX families directly, use
[`--backend jax`](docs/jax.md#run-a-jax-model-in-lammps) with a JAX run
directory or NPZ checkpoint. For standalone CUDA inference, use
[`--backend pjrt`](interface/pjrt/README.md) with fixed atom and edge
capacities. This C++ path runs without Python or Kokkos. Use `--backend native_cuda`
for supported conservative FP32 ACE, CACE, DPA4C Nano, MTP and NEP models.
[DPA4C Small](docs/dpa4c.md) can use TorchScript or ML-IAP.

For [MPI with ML-IAP](interface/README.md#mpi-with-ml-iap), Torch PaiNN,
MACE and NequIP support CPU and Kokkos CUDA. JAX ML-IAP supports MPI on
CPU. For JAX on multiple GPUs, use the [PJRT halo build](interface/pjrt/README.md#run-with-mpi)
with one GPU per rank. Message passing exchanges features between layers
using a single model cutoff for the neighbor list.

Use `--help` with the stage, evaluation, conversion, and deployment commands. The MyQueue workflow entry point reads `user_cfg.yaml` from the working directory. Hydra-driven commands also accept direct overrides such as `device=cpu`, `run_path=runs/train`, or `trainer.max_epochs=10`.

For KME selection, try the [offline CPU notebook](notebooks/select_with_external_models.ipynb)
or use the [one-round checkpoint example](curator/select/README.md#kme-v2-in-one-round).

## Configuration and outputs

CURATOR composes package defaults with a user YAML supplied through `cfg=<path>`. Training saves the composed configuration beside the run artifacts. The YAML file can retain interpolation expressions.

| Stage | Main inputs | Default run artifacts |
|---|---|---|
| Train | Dataset, representation, task, trainer | `training.log`, `config.yaml`, `model_path/`, `compiled_model.pt` |
| Simulate | Model, initial structures, simulator | `simulation.log`, `config.yaml`, trajectories and warning structures |
| Select | Model, pool, optional training set | `selection.log`, `config.yaml`, `selected.json`, optional feature stores and `selected.traj` |
| Label | Pool, selected indices, annotator | `labelling.log`, `config.yaml`, `dft_structures.db`, appended dataset |
| Evaluate | Model or ensemble, labeled dataset | `predict.log`, per-dataset `metrics.json`, plots, optional `results.npz` |

The most important component groups are:

```text
curator/configs/
├── model/representation/   # PaiNN, NequIP, MACE, Allegro, eSEN
├── data/                   # single- and multi-domain datasets
├── finetune/               # full, head-only, LoRA
├── simulator/              # engines, callbacks, uncertainty
├── task/                   # objectives, distillation, optimizers, schedulers
├── trainer/                # Lightning runtime, logging, callbacks
└── annotator/              # VASP and GPAW labeling
```

## Interfaces and documentation

- [Documentation](https://curator-gnn.readthedocs.io/en/latest/)
- [Training tutorial](https://curator-gnn.readthedocs.io/en/latest/tutorials/training.html)
- [Code map and import compatibility](docs/code-layout.md)
- [Python API, CLI and MCP](docs/direct-tools.md)
- [Automatic graph buckets](docs/auto-bucketing.md)
- [Training Curator models with JAX](docs/jax.md)
- [Local descriptors and CUDA training](docs/descriptor_training.md)
- [Direct and conservative force heads](docs/direct-force.md)
- [Torch teacher labels, projections and loss schedules](docs/torch-distillation.md)
- [Charge supervision](docs/charge-supervision.md)
- [Fine-tuning and knowledge distillation](https://curator-gnn.readthedocs.io/en/latest/tutorials/fine_tuning_and_distillation.html)
- [LAMMPS interface guide](interface/README.md)
- [LAMMPS ML-IAP documentation](docs/source/interface/lammps_mliap.rst)
- [OpenMM interface notes](docs/source/interface/openmm.rst)
- [Example configurations and notebooks](example/)

Found a bug or have an idea for a new model, simulator, selector, or annotator? Please [open an issue](https://github.com/Yangxinsix/curator/issues).

## Citation

If CURATOR contributes to your research, please cite the [CURATOR preprint](https://doi.org/10.26434/chemrxiv-2024-p5t3l):

```bibtex
@article{yang2024curator,
  title   = {CURATOR: Building Robust Machine Learning Potentials for Atomistic
             Simulations Autonomously with Batch Active Learning},
  author  = {Yang, Xin and Petersen, Martin Hoffmann and Sechi, Renata and others},
  journal = {ChemRxiv},
  year    = {2024},
  doi     = {10.26434/chemrxiv-2024-p5t3l}
}
```
