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

For host MPI, use a single PaiNN, MTP or NEP with no uncertainty and no
selected head. Check ``runtime.mpi`` in the manifest. Use brick
communication. Each rank owns the energies of its local atoms, including
those with no neighbors. Message passing exchanges halo features and
returns their gradients to their owners. LAMMPS applies the reverse
force communication.

.. code-block:: bash

   CUDA_VISIBLE_DEVICES="" mpirun -np 2 lmp -in in.lammps

Use one rank on CUDA. Add Kokkos CUDA and a compatible CUDA array bridge
to the Python environment. Use the same ``model.json`` and element order.

.. code-block:: bash

   lmp -k on g 1 -sf kk -pk kokkos neigh half newton on -in in.lammps

The optional ``CURATOR_PAINN_SINGLE_RANK=1`` uses a local owner map
for eligible single-model PaiNN runs. ``CURATOR_PAINN_FUSED=1`` requests
fused message passing on supported inputs. Compare the energies, forces
and pressure of a moving structure with the reference model before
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
