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

Alternatively, after the :doc:`JAX training example </tutorials/jax>`,
run this command from the checkout root to keep inference in JAX.
Supply a run directory or a specific ``.npz`` checkpoint. The export
merges LoRA updates into the EMA weights and preserves calibration.

.. code-block:: bash

   curator-deploy runs/jax-painn --target lammps --backend jax \
     --element-types Li O P Fe --target-path runs/lammps-jax

For this package, use ``runs/lammps-jax/model.json`` in ``pair_coeff``
below or pass ``model_path=../../../runs/lammps-jax`` to ``curator-simulate``.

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
  Python models, selected domain heads and uncertainty. For standard
  single-domain JAX PaiNN it converts the weights to Torch on CPU.
* ``--backend jax`` runs single-domain PaiNN, MACE, NequIP, DPA4C, MTP, NEP,
  Allegro or eSEN on CPU with optional MPI or on one Kokkos CUDA GPU.
  Use conservative forces without uncertainty or ensembles.
* ``--backend pjrt`` runs the same JAX families through
  :ref:`a standalone C++ pair style <curator-pjrt>` with one GPU per rank.
  Supply fixed per-rank atom and directed edge capacities.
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

JAX execution
-------------

Reapply the current Curator installer and rebuild LAMMPS with ML-IAP,
Python and the updated Cython bindings. The embedded Python interpreter
must import ``curator`` and ``jax``. JAX inference runs without importing
Torch. The CMake build still links LibTorch.

On CPU, use ``pair_style curator``. For MPI, use a host build with
``comm_style brick`` and a package declaring ``runtime.mpi``. Each rank
counts only its owned atoms' energies. Torch and JAX share LAMMPS host
communication for exchanging features and returning gradients. The
neighbor list extends to one model cutoff regardless of network depth.

.. code-block:: bash

   CUDA_VISIBLE_DEVICES="" JAX_PLATFORMS=cpu lmp -in in.lammps
   CUDA_VISIBLE_DEVICES="" JAX_PLATFORMS=cpu mpirun -np 2 lmp -in in.lammps

Keep JAX ML-IAP on one rank with Kokkos. For GPU MPI, use
:ref:`PJRT <curator-pjrt>`. For a single free GPU, use GPU-enabled JAX and
CuPy 13.6 or newer matching the CUDA version of Kokkos. This command selects
``pair_style curator/kk`` for the same input.

.. code-block:: bash

   CUDA_VISIBLE_DEVICES=0 JAX_PLATFORMS=cuda JAX_DEFAULT_MATMUL_PRECISION=highest \
     XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_CLIENT_MEM_FRACTION=0.3 \
     lmp -k on g 1 -sf kk -pk kokkos neigh half newton on -in in.lammps

Keep additional GPU memory available for CuPy and Kokkos. Curator
requests a full directed neighbor list. Atom and edge buffers grow
automatically, which can trigger recompilation when a capacity is exceeded.
CuPy assembles the graph on the device and shares arrays with JAX via
DLPack. LAMMPS reads the global energy scalar on the host when requested.

For JAX 0.12 on CUDA, prefer matching packages at 0.12.1 or newer.
With jaxlib 0.12.0 or 0.12.0.1, Curator disables GEMM Fusion V2 for the
LAMMPS kernel to avoid an `XLA layout bug <https://github.com/openxla/xla/pull/51630>`_
that can corrupt forces. Training and evaluation keep their own compiler settings.

.. _curator-pjrt:

Standalone JAX via PJRT
-----------------------

This build runs LAMMPS without Python, LibTorch, Kokkos or ML-IAP. It
uses a host neighbor list and calls the CUDA plugin directly. From the
Curator checkout root, set ``LAMMPS_SRC`` to a clean LAMMPS source tree
and ``CUDA_HOME`` to the CUDA toolkit root. The build uses C++17, CMake
3.17 or newer, OpenSSL development headers and a Python interpreter.

.. code-block:: bash

   python interface/install_lammps.py --pjrt-only "$LAMMPS_SRC"
   cmake -S "$LAMMPS_SRC/cmake" -B build/lammps-pjrt \
     -DCMAKE_BUILD_TYPE=Release -DBUILD_MPI=OFF -DPKG_CURATOR=ON \
     -DCURATOR_PJRT_ONLY=ON -DCURATOR_PJRT_CUDA=ON -DCUDAToolkit_ROOT="$CUDA_HOME"
   cmake --build build/lammps-pjrt --target lmp --parallel 4
   CUDA_VISIBLE_DEVICES="" JAX_PLATFORMS=cpu curator-deploy runs/jax-painn \
     --target lammps --backend pjrt --max-atoms 32 --max-edges 2048 \
     --element-types Li O P Fe --target-path runs/lammps-pjrt

The example capacities are for the 28-atom tutorial structure on one rank.
On one rank, ``--max-atoms`` counts owned atoms. With MPI it must cover
owned and ghost atoms together on each rank. ``--max-edges`` counts all
directed edges from local centers strictly inside the cutoff, including
periodic images. Size for the busiest rank at any step. A capacity overflow
stops the simulation. Export a larger package to increase the limits.

Keep both StableHLO files next to the manifest. In the input above, use
``atom_style atomic`` and replace the two pair commands with

.. code-block:: text

   pair_style curator/pjrt
   pair_coeff * * runs/lammps-pjrt/model.json Li O P Fe

Set ``CURATOR_PJRT_PLUGIN`` to the absolute path of a trusted CUDA PJRT
shared library. The tested plugin comes from ``jax-cuda12-pjrt`` 0.12.1
and uses PJRT C API 0.118. Omit Kokkos flags. For one free GPU, run

.. code-block:: bash

   CUDA_VISIBLE_DEVICES=0 XLA_CLIENT_MEM_FRACTION=0.10 \
     build/lammps-pjrt/lmp -in in.pjrt

The first load compiles the model. The stream build reuses device input
buffers and transfers results back to the host on every step. To build
without the CUDA toolkit, drop ``-DCUDAToolkit_ROOT`` and turn
``CURATOR_PJRT_CUDA`` off. This selects the plugin's host transfer API.
Both builds need the CUDA driver and the GPU plugin at run time.

PJRT with MPI
~~~~~~~~~~~~~

For multiple GPUs, configure a separate build with MPI 3 or newer and
the CUDA toolkit. Use the current installer, a matching GPU plugin with
stream and custom call extensions, and the JAX headers containing
``xla/ffi/api/ffi.h``.

.. code-block:: bash

   cmake -S "$LAMMPS_SRC/cmake" -B build/lammps-pjrt-mpi \
     -DCMAKE_BUILD_TYPE=Release -DBUILD_MPI=ON -DPKG_CURATOR=ON \
     -DCURATOR_PJRT_ONLY=ON -DCURATOR_PJRT_CUDA=ON -DCUDAToolkit_ROOT="$CUDA_HOME" \
     -DCURATOR_PJRT_HALO=ON \
     -DCURATOR_XLA_INCLUDE_DIR="$(python -c 'from jax import ffi; print(ffi.include_dir())')"
   cmake --build build/lammps-pjrt-mpi --target lmp --parallel 4
   mpirun -np 2 build/lammps-pjrt-mpi/lmp -in in.pjrt

Use ``comm_style brick`` and a package sized for your partitions. Multiple
ranks select ``halo_payload``, which uses XLA FFI and host staging for
communication. One rank uses ``payload`` and can still run older packages.
Each node-local rank selects its own GPU. The scheduler can also expose
one distinct physical GPU to each rank. Validate energies, forces and
pressure against one rank before measuring scaling.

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
communication enabled. See :doc:`ML-IAP <lammps_mliap>` for the separate
Torch message-passing path.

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
