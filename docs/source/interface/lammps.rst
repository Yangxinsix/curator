Run a Curator model in LAMMPS
=============================

Export a directory containing ``model.json`` and the associated model files.
The manifest records the ordered elements, units, cutoff, calibration,
available outputs, checksums and runtime requirements. Keep the directory
together and use only models from trusted sources.

Export and run a single point
-----------------------------

Start at the root of a source checkout after training the LiFePO4 example.

.. code-block:: bash

   curator-deploy runs/train/model_path --target lammps \
     --element-types Li O P Fe --target-path runs/lammps-painn

For standard single-domain JAX PaiNN, substitute ``runs/jax-painn`` for
``runs/train/model_path``. Export converts the EMA parameters and physical
calibration on CPU. Inference uses the selected Torch executor.

Use a Curator-enabled LAMMPS and a data file with types Li, O, P, Fe in
that order. Run the following input from the checkout root.

.. code-block:: text

   units metal
   atom_style atomic
   boundary p p p
   newton on
   read_data system.data
   pair_style curator
   pair_coeff * * runs/lammps-painn/model.json Li O P Fe
   neighbor 0.3 bin
   neigh_modify every 1 delay 0 check yes
   compute q all pressure NULL pair
   thermo_style custom step pe c_q[1] c_q[2] c_q[3] c_q[4] c_q[5] c_q[6] vol
   thermo_modify format float %.16g
   run 0

Alternatively, Curator can create the data file and input from an ASE
trajectory. This example uses frame 448 and writes the initial frame and
three NVE steps to ``runs/lammps-smoke/trajectory.traj``.

.. code-block:: bash

   cd example/simulate/lammps
   CUDA_VISIBLE_DEVICES="" curator-simulate cfg=simulate.yaml

Set ``simulator.run_kwargs.steps=0`` for a single point. Pass
``++simulator.engine.command=/path/to/lmp`` to change the executable.
Use ``simulator.engine.input`` for your own LAMMPS template. It controls
the integrator and the dumps. The default input uses a 1 fs time step and
preserves any initial velocities.

Select a backend
----------------

* ``--backend auto`` selects :doc:`ML-IAP <lammps_mliap>`. It supports
  Python models, selected domain heads and uncertainty.
* ``--backend torchscript`` runs a single scriptable potential on one
  rank with LibTorch. It requires the CURATOR package and atom IDs.
* ``--backend native_cuda`` selects the native FP32 executor for supported
  MTP, NEP, ACE, CACE and DPA4C Nano models.
  It reuses Curator's descriptor CUDA kernels and the Kokkos neighbor
  list. The package includes an ML-IAP fallback by default. Pass
  ``--no-reference-fallback`` to require the native executor.

Check the line containing ``Curator selected backend`` in the log.
For all versioned packages use ``newton on``, ``units metal``, a full
neighbor list without exclusions and the exact manifest species order.
Apply the pair style and coefficients again after ``read_restart``.
The bridge rejects QEq, incomplete energy derivatives and known training
graphs with a neighbor cap.

For pair pressure use ``compute pressure NULL pair`` to exclude kinetic
contributions. The component order in LAMMPS is xx, yy, zz, xy, xz, yz.
Pressure in bar times volume in cubic angstroms divided by 1,602,176.5
gives the corresponding pair virial in eV. Packages with
``atomic_virial`` support ``stress/atom NULL pair`` with equal sharing
between edge endpoints. No backend provides centroid stress.

Optional native pressure
------------------------

For a three-dimensional atomic system using the native CUDA Curator pair
alone, defer the virial transfer until pressure is requested. Use a
temperature compute for total pressure or ``NULL pair`` for pair pressure.

.. code-block:: text

   compute t all temp
   compute p all curator/pressure/kk t
   compute q all curator/pressure/kk NULL pair
   thermo_style custom step c_t c_p c_q c_q[1] c_q[2] c_q[3] vol

To pass the same pressure to a barostat with fix ID ``barostat``, use
``fix_modify barostat temp t press p``. Use standard LAMMPS pressure for
hybrid pair styles, other executors and systems with additional virial
contributions.

Native MTP and NEP on one node
------------------------------

Use a native CUDA build and MPI 3 or newer. The experimental multi-GPU
path requires a fresh export whose manifest declares both ``runtime.mpi``
and ``runtime.mpi_single_node``. An older export that declares no MPI
support remains usable on one GPU. For example, export a trained model
with the element order of your data file.

.. code-block:: bash

   curator-deploy runs/mtp/model_path --target lammps --backend native_cuda \
     --element-types Li O P Fe --no-reference-fallback --target-path runs/mtp-mpi

Point ``pair_coeff`` to the new ``runs/mtp-mpi/model.json``. On a cluster
node with two GPUs visible to both ranks, run

.. code-block:: bash

   mpirun -n 2 lmp -k on g 2 -sf kk \
     -pk kokkos neigh half newton on gpu/aware off -in in.lammps

Check the per-rank PCI identifiers in the log. Each rank needs a distinct
physical GPU. If the launcher masks each rank to its own device, use
``-k on g 1``. Keep classic host-staged communication and Newton pair
communication enabled. The ML-IAP CUDA path still requires one rank.

Build and compatibility
-----------------------

The checkout's ``interface/README.md`` contains the CMake and Spack
commands for LAMMPS ``stable_22Jul2025_update3``. Apply
``python interface/install_lammps.py /path/to/lammps`` to a clean source
copy before enabling ``PKG_CURATOR``. A TorchScript-only build needs
LibTorch, OpenSSL and C++17. Enable ML-IAP and Python for the default
executor. Add Kokkos CUDA, CUDA LibTorch and ``CURATOR_NATIVE_CUDA``
for the native GPU executor.

A raw TorchScript file from a legacy export still uses ``newton off``,
``pair_style curator`` and a numeric mapping such as
``pair_coeff * * raw.pt 3 8 15 26``. Re-export historical models if a
requested virial is missing.
