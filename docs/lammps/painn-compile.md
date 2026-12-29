# Compiling a PaiNN model for single-rank ML-IAP

The Torch ML-IAP runtime uses eager execution by default. To compile the PaiNN
message and update layers with TorchInductor, start a one-rank run with

```bash
CURATOR_PAINN_COMPILE=1 lmp -in in.lammps
```

Use a PyTorch installation with `torch.compile` and a working Inductor toolchain.
The first call compiles the blocks. Measure steady-state timing after warmup
and check the energy, forces and virial against an eager run with the same
coordinates. Use `TORCHINDUCTOR_COMPILE_THREADS` to change the default of one
compiler thread. Compiled modules stay local to the process and are omitted
from exported models.

This option requires a standalone PaiNN model and a bridge that confirms
one MPI rank. Periodic ghosts must map back to local atoms through an owner
map or host atom IDs. Keep single-rank folding enabled. A request that needs
halo exchange, uncertainty, an ensemble or Hessians raises an error. Unset
`CURATOR_PAINN_COMPILE` to use the usual paths for these cases.

The compiled blocks use traceable tensor operations. `CURATOR_PAINN_FUSED`
continues to control eager message fusion. A layer with forward hooks uses
the original pair of message and update modules. Training also uses the
original modules so force-loss derivatives remain available.
