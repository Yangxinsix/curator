# Optional cuEquivariance operators for JAX MACE

The default implementation uses e3nn-jax. To enable cuEquivariance (cuEq)
on CUDA 12, install the optional bindings from the repository root.

```sh
python -m pip install -e '.[jax-cueq-cu12]'
```

Set `wrapper.backend=cueq` in a JAX MACE training configuration to require
cuEq. Use `wrapper.backend=auto` to try cuEq on CUDA and use e3nn if its
bindings are unavailable. On CPU, `auto` selects e3nn. Explicit `cueq`
allows the CPU reference implementation for numerical checks.

For example, from `example/train`, select cuEq for the bundled example.

```sh
curator-train cfg=jax_mace.yaml device=gpu wrapper.backend=cueq
curator-evaluate --training-backend jax --device gpu --wrapper-backend cueq \
    ../LiFePO4.traj ../../runs/jax-mace
```

The edge tensor product groups outputs by angular degree and combines
indexed reads and accumulation. The symmetric product uses the original
reduced-basis coefficients. The species-conditioned skip projects atoms
in temporary species groups and restores atom order.

This choice applies to one run. Parameter names and shapes, optimizer
slots and EMA weights stay in their original layout. A run can resume with
a different operator choice. Loading a checkpoint defaults to e3nn.
To request cuEq explicitly, pass `backend="cueq"` to
`curator.backends.jax.models.load_model` or `wrapper_backend="cueq"` to
`curator.api.evaluation.evaluate` with `training_backend="jax"`.

Expect some floating-point variation from parallel reductions. CUDA
bindings can allocate additional workspace outside the XLA memory pool.
Measure device memory as well as JAX allocation statistics when selecting a
batch size.

## Large edge lists

The cuEq path projects wide radial filters one channel tile at a time.
The backward pass can recompute the projection to reduce retained data.
A workspace target of 512 MiB guides tile selection. This target applies
to filter workspace and does not limit total GPU memory.

On CUDA with `nvcc`, the implementation can reuse exactly equal radial
feature rows within one invocation. The cache stores projection values.
Each edge retains its own derivative, even when another edge has the
same value. Higher derivatives use the per-edge computation. If the
number of unique rows exceeds the allocated table, the contraction
runs in smaller tiles with all original rows.
