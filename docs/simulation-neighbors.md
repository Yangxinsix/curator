# Live neighbor lists for ASE and TorchSim

`MLCalculator` and `CuratorTorchSimAdapter` accept `neighbor_backend`. By default
(`"auto"`), the standard builder searches on a CUDA model's device when a
Linux CUDA toolkit with `nvcc` is available. Otherwise it uses the native
CPU search. The first CUDA call compiles the kernels into a local cache.
Compilation errors and invalid periodic cells are reported to the caller.

- `"cpu"` selects CPU search even when the potential runs on CUDA.
- `"cuda"` requires a CUDA model and the standard graph builder.
- A supplied neighbor transform, including a capped or Verlet list, retains
  its own search policy. A model with its own custom search can also build
  its graph internally. Set `compute_neighbor_list=False` to turn off the
  adapter's default graph construction.

For an ASE trajectory, attach the calculator to the atoms before integration.

```python
from curator.simulate import MLCalculator

atoms.calc = MLCalculator(model, device="cuda", neighbor_backend="auto")
energy = atoms.get_potential_energy()
forces = atoms.get_forces()
```

To choose a backend through the simulation API, set `model.neighbor_backend`.
Hydra overrides for the standard recipes are
`simulator.callbacks.calc_assign.neighbor_backend=cpu` (ASE) and
`simulator.engine.model.neighbor_backend=cpu` (TorchSim).

Each call builds a fresh directed graph per frame. A default eager
`PairwiseDistance` reuses that graph during the call, even if the model can
build its own graph. The CUDA search checks capacity and expands storage on
overflow. It caches a size hint only. Integer image shifts refer to the input
coordinates. Continuous vectors are formed from the current positions and
cell so autograd can recover position and cell derivatives.

For a tensor batch, group atoms by frame, give the atom counts in `n_atoms`
and supply three `pbc` flags per frame for mixed boundaries. Within a center
row the edge order can vary across devices, so compare predictions with
floating-point tolerances.

## JAX checkpoints in ASE

Attach a JAX checkpoint or run directory to an ASE structure. Supply
`domain` for a multi-domain model. The calculator reads EMA weights unless
`raw=True` and uses the checkpoint's precision, cutoff, neighbor limit
and physical calibration.

```python
from curator.backends.jax.calculator import JaxCalculator

atoms.calc = JaxCalculator("runs/jax-painn", device="gpu", neighbor_backend="auto")
energy = atoms.get_potential_energy()
forces = atoms.get_forces()
```

Select `device="cpu"` for CPU execution. GPU neighbor search keeps padded
edge arrays on the device and checks for overflow. Only the capacity hint
persists across steps. The calculator ignores training labels in the
structure. It accepts `atoms.info["total_charge"]` for QEq and a
`wrapper_backend` option for [JAX MACE](jax-mace.md). Stress requires a
cell with nonzero volume. The model follows JAX's matrix multiplication
precision setting. For CPU and GPU comparisons in FP32, use
`with jax.default_matmul_precision("highest"):` around both evaluations.
