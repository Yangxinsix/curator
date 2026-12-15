ML-IAP execution and uncertainty
================================

Use the :doc:`versioned Curator package <lammps>` with
``--backend mliap`` for a Python model. The interface uses the host
or GPU buffers supplied by LAMMPS. The embedded interpreter must import
Curator, PyTorch and ``lammps.mliap`` from the matching LAMMPS build.

Host and CUDA runs
------------------

Compile the Curator interface with ``PKG_ML-IAP``, ``PKG_ML-SNAP``,
``PKG_PYTHON`` and ``MLIAP_ENABLE_PYTHON`` enabled. Use compatible
Python development headers, NumPy, Cython, PyTorch and LibTorch.
The installed Python package must match the patched ML-IAP bindings.
Keep a separate build directory for each combination of Python and Torch.

.. code-block:: bash

   export PYTHONPATH="$LAMMPS_SRC/python:$PWD:$PYTHONPATH"
   CUDA_VISIBLE_DEVICES="" lmp -in in.lammps

For MPI, use one conservative model with no uncertainty or selected head.
Rebuild the updated bindings with MPI, check ``runtime.mpi`` in
``model.json`` and use ``comm_style brick``. Older single-rank packages
need a new export for MPI. The host pair supports Torch PaiNN, MACE,
NequIP, MTP, NEP, ACE, CACE and DPA4C. Local descriptors use ghost species
directly. Each rank counts the energy of its owned atoms only.

Curator registers the PaiNN, MACE and NequIP message layers automatically.
One model cutoff covers the neighbors required at each layer. The wrapper
refreshes ghost features at the layer input and trims the output to owned
rows. The backward pass returns feature gradients to the owners in reverse
order. LAMMPS communicates the ghost forces.

.. code-block:: bash

   CUDA_VISIBLE_DEVICES="" mpirun -np 2 lmp -in in.lammps

Torch message-passing models also support MPI with Kokkos Serial and CUDA.
Use the matching command for your build. For CUDA, install a compatible
array bridge and assign a distinct GPU to each rank. The example assumes
two GPUs visible to both ranks. Use ``g 1`` when the scheduler exposes one
GPU per process.

.. code-block:: bash

   CUDA_VISIBLE_DEVICES="" mpirun -np 2 lmp -k on t 1 -sf kk \
     -pk kokkos neigh half newton on comm no gpu/aware off -in in.lammps
   mpirun -np 2 lmp -k on g 2 -sf kk \
     -pk kokkos neigh half newton on comm no gpu/aware off -in in.lammps

On one rank, registered Torch models map periodic images to local owners
using atom IDs or the Kokkos owner map when available. Legacy bridges with
exchange callbacks and no rank count continue to exchange features.
``CURATOR_PAINN_SINGLE_RANK=0`` keeps self-exchange for PaiNN on Kokkos.
The host path still maps by ID. ``CURATOR_PAINN_FUSED=1`` separately
requests fused message passing on supported inputs.

External Torch layers
---------------------

For an importable message class in a Curator potential, declare the node
arguments before export. For example, the following registration expects
``forward(node_feat, node_attr, edge_idx, edge_features)`` with node outputs.

.. code-block:: python

   from curator.graph.torch import register_message_passing
   from your_package.layers import MessageBlock

   register_message_passing(MessageBlock, inputs=("node_feat", "node_attr"))

Use ``reverse_edges=True`` for layers receiving at the second endpoint,
as in MACE. All layers must agree on direction and run in the same order
on every rank, including empty partitions. Use ``outputs=(0,)`` to trim
only the first tensor in a result such as ``(nodes, edges)``. Export
preserves the declarations. LAMMPS must be able to import the model
classes. Compare the energies, forces and pressure with one rank before
timing a new workload.

Ensembles and Mahalanobis distance
----------------------------------

Pass multiple compatible Torch checkpoints for an ensemble. Use
``--uncertainty mahalanobis --dataset reference.traj`` with a single
checkpoint for Mahalanobis distance. Keep uncertainty runs on one rank.

.. code-block:: bash

   curator-deploy a.ckpt b.ckpt --target lammps --backend mliap \
     --uncertainty ensemble --element-types Li O P Fe \
     --target-path runs/lammps-ensemble

Use the packaged pair style from :doc:`lammps` and request only keys
listed in ``capabilities.scalar_uncertainty`` and
``capabilities.per_atom_uncertainty``. For example, an ensemble can
expose the global force standard deviation and its per-atom values.

.. code-block:: text

   compute fsd all uncertainty force_sd
   compute fsda all uncertainty/atom force_sd_per_atom
   thermo_style custom step pe c_fsd
   dump uq all custom 10 uq.dump id type x y z c_fsda

The local Mahalanobis kernels can supply ``maha_dist_per_atom`` in
addition to ``maha_dist``. Incompatible models and missing keys fail
explicitly. The Python uncertainty registry is responsible for fitting
and evaluating these methods.

Existing raw ML-IAP files
-------------------------

The older ``curator-deploy --mliap`` output uses the direct ML-IAP syntax.
This route bypasses the Curator manifest checks. Set ``newton on`` before
reading the data file, then specify the model and element order.

.. code-block:: text

   pair_style mliap unified raw.pt 0
   pair_coeff * * Li O P Fe

The final zero requests local centers. The Curator wrapper handles
periodic images and exchanges features for supported distributed
models. Raw TorchScript files use a separate mapping described in
:doc:`lammps`.
