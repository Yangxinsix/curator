.. _ASE: https://wiki.fysik.dtu.dk/ase/install.html
.. _VASP: https://www.vasp.at/
.. _PaiNN: https://arxiv.org/abs/2102.03150
.. _NequIP: https://www.nature.com/articles/s41467-022-29939-5
.. _MACE: https://arxiv.org/abs/2206.07697
.. _Hydra: https://hydra.cc/
.. _PyTorch Lightning: https://lightning.ai/docs/pytorch/stable/

Training Machine Learning Potentials
====================================

CURATOR trains PaiNN_ with Torch and `PyTorch Lightning`_ by default
(``training_backend=torch``). For native JAX training,
select ``training_backend=jax``. See :doc:`jax` for setup, evaluation and
checkpoint recovery with JAX. The examples below use the Torch backend.

Preparing Data
--------------

Provide structures with the reference labels required by your training task.
The default task uses energies and forces. CURATOR reads atomistic data
through ASE_, including VASP_ **OUTCAR** files and ASE trajectories.
To train PaiNN on a trajectory named ``water.traj``, run

.. code-block:: bash

    curator-train data.datapath=water.traj

CURATOR uses Hydra_ for configuration. You can override settings on the
command line or save them in a YAML file. For example, switch to NequIP_
while keeping the same dataset with

.. code-block:: bash

    curator-train data.datapath=water.traj model/representation=nequip

CURATOR keeps its configuration names for the NequIP 0.17 model layout.

- ``num_interactions`` maps to ``num_layers``.
- ``lmax`` maps to ``l_max``.
- ``num_basis`` maps to ``num_bessels``.
- ``power`` maps to ``polynomial_cutoff_p``.
- ``num_features`` accepts a single integer or a list of length ``lmax + 1``.

The NequIP defaults include ``num_interactions=4``, ``lmax=1`` and
``radial_mlp_width=128``. Set ``type_embed_num_features`` and the readout MLP
options under ``model.representation``.

Using Hydra's Defaults List
---------------------------

Save the following configuration as ``user_cfg.yaml`` to train MACE_ on the
same trajectory. The ``defaults`` list selects the representation and its
associated settings.

.. code-block:: yaml

    defaults:
      - model/representation: mace
    data:
      datapath: water.traj

Pass the file to the training command.

.. code-block:: bash

    curator-train cfg=user_cfg.yaml

The files in ``curator/configs/`` document the available options. Training
writes the effective configuration to ``config.yaml`` in the run directory.
Keep the original input YAML and overrides to reproduce a run.

The defaults list also controls outputs, losses, metrics and logging.
This example selects energy and force outputs and the Weights & Biases
logger.

.. code-block:: yaml

    defaults:
      - task/outputs: energy_force
      - trainer/logger: wandb

Instantiating Objects in Python
-------------------------------

Use Hydra's ``instantiate`` function to build objects from the same training
configuration. Set up the data module first so CURATOR can infer the
species and output heads before creating the model.

.. code-block:: python
    :linenos:

    from hydra.utils import instantiate
    from curator.config_utils import read_user_config
    from curator.utils import update_config_from_datamodule

    cfg = read_user_config("user_cfg.yaml", config_name="train")
    data = instantiate(cfg.data)
    data.setup()
    update_config_from_datamodule(cfg, data)
    model = instantiate(cfg.model)

Hydra also supports recursive instantiation and parameter overrides. To
create a data module with a different batch size, pass the new value
directly to ``instantiate``.

.. code-block:: python

    data = instantiate(cfg.data, batch_size=32)

See the `Hydra documentation on instantiation <https://hydra.cc/docs/advanced/instantiate_objects/overview/>`_
for more examples.

Saving checkpoints and resuming training
----------------------------------------

The Torch and JAX engines share checkpoint ranking and early stopping.
The default Lightning ``ModelCheckpoint`` keeps the lowest
``val_total_loss`` in ``model_path/best_model_{epoch}_{step}_{val_total_loss:.2f}.ckpt``.
It also saves ``model_path/last.ckpt`` for resuming.

For a physical comparison across domains, set the same monitor on both
backends. This example ranks checkpoints and schedules plateau reductions
by force RMSE while using energy MAE per atom for early stopping.

.. code-block:: yaml

    monitor: val_forces_rmse_global
    trainer:
      callbacks:
        early_stopping:
          monitor: val_energy_mae_pa_global
          patience: 50

Physical metrics pool valid components in physical units. Sample weights,
domain weights and padded entries do not affect them. The historical
``val_total_loss`` retains each backend's loss aggregation. Read
``training.monitor`` in ``manifest.json`` for the selection score.
The default filename continues to display ``val_total_loss`` even when the
ranking uses a different quantity.

The preset updates ReduceLROnPlateau before saving at each eligible
validation. Set ``task.scheduler_monitor`` to select its input independently.
Patience counts completed validation checks. Sanity checks and validations
inside an unfinished accumulation window do not select checkpoints or
advance the preset patience counter. Custom Lightning callback policies
keep their native behavior.

To save a checkpoint every ten epochs and keep all of them, add this
section to your training configuration.

.. code-block:: yaml

    trainer:
      callbacks:
        model_checkpoint:
          save_top_k: -1
          every_n_epochs: 10

A plain ``model_path`` string loads a model. To resume training, pass a
run directory with a recorded last checkpoint or an explicit checkpoint
file. Keep the data, split, sampling, model, objectives, optimizer and
monitor settings. Set ``trainer.max_epochs`` to the desired total.

.. code-block:: yaml

    model_path:
      path: /absolute/path/to/previous-run
      mode: resume
    trainer:
      max_epochs: 20

The run directory selects the last checkpoint for resuming and the ranked
model for evaluation. Keep the earlier best checkpoint next to the restart
file when moving a run. Check ``training.artifacts`` and ``training.resumable``
in the manifest. A snapshot taken inside an unfinished accumulation window
supports inference only. Use ``mode: weights`` to initialize a new optimizer.

Energy scaling and checkpoint migration
---------------------------------------

With the default energy head, ``data.scale_forces=true`` selects the RMS of the
training force components as the energy scale. Setting it to ``false`` selects
the energy standard deviation instead. Both choices use the same scale for
energy derivatives. Energy offsets and constant per-element reference energies
drop out of differentiation.

Training divides derivative labels by the energy scale. Evaluation returns
physical units. A gradient taken after energy rescaling already includes the
factor. A gradient taken before rescaling acquires the factor exactly once
in ``GlobalRescaleShift``. This applies to forces, edge forces, virials, stress
and Hessians. Independent prediction heads retain their own transformations.
Species-dependent multipliers must be applied to atomic energies before
differentiation. They cannot be inverted on aggregate force labels.

Earlier main checkpoints, including ``c589fa0``, could return normalized
forces alongside physical energies. Loading an unversioned full potential
selects scaling version 1 in memory and leaves the file and weights intact.
Use version 0 only to reproduce historical main predictions. For example,
compare the same input graph without reference labels in both modes.

.. code-block:: python

    from curator.utils import load_model

    model = load_model("old.ckpt", device="cpu").eval()
    model.set_energy_derivative_scaling(0)
    old = model(inputs)
    model.set_energy_derivative_scaling(1)
    corrected = model(inputs)
    for key in ("energy", "forces", "stress", "virial"):
        if key in corrected:
            delta = (corrected[key] - old[key]).abs().max().item()
            print(key, delta)

Re-evaluate against independent labels before deployment. Changing the
output units cannot undo training with inconsistent labels. Fine-tuning or
retraining may be necessary. Existing TorchScript graphs retain the original
computation. Export a fresh artifact from the checkpoint under a new name.

.. code-block:: bash

    curator-deploy old.ckpt --target_path corrected.pt

Multi-GPU Training
------------------

For Torch training on multiple GPUs, set ``trainer.devices`` to the number
of GPUs and select Distributed Data Parallel (``ddp``). Each process handles
its own batch and synchronizes gradients with the other processes.

With the standard loader, ``data.batch_size`` is the number of structures
per process. Keeping it at 32 on four GPUs gives a total of 128 structures
per full batch. To keep a global batch of 32, use 8 per process. These
examples assume one process per GPU and no gradient accumulation.

.. code-block:: yaml

    trainer:
      accelerator: gpu
      devices: 4
      strategy: ddp
      precision: 16-mixed

    data:
      batch_size: 32

The optional ``16-mixed`` precision setting enables automatic mixed precision,
which can reduce memory use.

cuEquivariance acceleration
---------------------------

The NVIDIA cuEquivariance library provides optimized GPU kernels for
equivariant graph neural networks. To use it with supported Torch layers
in MACE or NequIP, install the optional dependencies and select the
wrapper backend in your training configuration.

.. code-block:: yaml

    wrapper:
      backend: cueq

This setting controls layer implementations independently of
``training_backend``.

For Torch MACE on CUDA, compatible cuEq ``uniform_1d`` products gather
node inputs and sum messages by index. Larger channelwise products can
split the final radial projection into blocks to reduce temporary memory.
This preserves the parameter layout, including the order of filter weights.
The e3nn, scripted and empty-edge paths keep their usual tensor operations.

With ``nvcc`` available, a single call can also reuse projections for
bitwise-identical radial rows. Each edge keeps an independent derivative.
If the table fills up, the layer computes every edge separately. Force
training recomputes per-edge projections to support higher derivatives.
