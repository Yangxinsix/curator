# Local descriptor training

Run either Torch preset from `example/train` with Curator installed. The example
uses one CPU epoch and two graphs per batch. Both presets infer species and
mean neighbor count from the training data.

```sh
curator-train cfg=config.yaml model/representation=mtp data.split_file=../../benchmarks/lifepo4_split.json run_path=../../runs/mtp
curator-train cfg=config.yaml model/representation=nep data.split_file=../../benchmarks/lifepo4_split.json run_path=../../runs/nep
```

| Representation | Atomic energy and `node_feat` | Native CUDA limits |
|---|---|---|
| [MTP](../curator/model/mtp.py) | Group neighbors by species, form Cartesian moments of rank 0–2 and contract up to three moments into scalars. A species-specific linear readout maps these features to energy. | Bessel basis, 1–32 radial channels per element, cosine or polynomial cutoff. Torch reference also supports sine and Gaussian bases. |
| [NEP](../curator/model/nep.py) | Learned pair coefficients weight Chebyshev expansions. Combine radial terms with angular density invariants, optionally `q_222` and `q_1111`. A shared or typewise network exposes its single tanh hidden layer as features. | `l_max` 1–4 (≥ 2 for `q_222`), both `basis_size_*` values 0–15, up to 128 hidden neurons. Neighbor normalization and `q_222` coefficients must be fixed. The descriptor must fit device shared memory. |

## Select an implementation

`model.representation.inference_backend` controls **both training and inference**
in eager Torch. Keep the checkpoint with its representation and configuration.
Changing only the backend preserves the state dictionary.

| Setting | Behavior |
|---|---|
| `reference` (default) | Torch operations and autograd on CPU or GPU. Skips CUDA extension loading. TorchScript always exports this path. |
| `native` | Requires CUDA FP32 parameters and geometry, int64 atom types and indices, and the limits above. Fails explicitly if unavailable. |
| `auto` | Tries native execution. Reports unsupported configurations or extension load failures and uses the reference. Kernel errors propagate. |

On a suitable CUDA host append `device=cuda trainer.accelerator=gpu model.representation.inference_backend=native`.
The [loader](../curator/native/extension.py) needs a compatible CUDA compiler
and Ninja. It caches builds and failures per process and ABI version.
[The JAX backend](jax.md) uses pure JAX for `reference` and `auto` and rejects `native`.

## Follow an edge through training

1. Each row of `_edge_index` (shape `[E, 2]`) gives a directed pair `(i, j)`.
   Its vector `r = positions[j] - positions[i] + shift @ cell` is in Å. Native adapters
   [group rows by center](../curator/model/descriptor/native.py), validate any
   supplied CSR pointer and restore gradients to input order. Ghost neighbors
   supply species. Only local centers contribute to the graph energy.
   [Masks](../curator/model/descriptor/outputs.py) exclude padded edges and zero dummy atomic energies and features.
2. The native forward pass supplies `g = dE/dr` when geometry derivatives are
   needed. Energy-only models can skip the force calculation.
   [GradientOutput](../curator/layer/_grad_output.py) uses the convention
   `F[i] += g`, `F[j] -= g`, `virial -= outer(r, g)` and `stress = -virial / volume`
   for positive volumes. Apply a shared energy scale once. Species shifts are
   allowed. For species-specific scales use reference calibration before differentiation.
3. For a loss `L`, the direction on each edge is `dL/dF[i] - dL/dF[j] + dL/dg`.
   The last term accounts for direct dependence on `g`, including virial and
   stress losses. [Dual numbers](../curator/native/dual.h) carry the direction
   through MTP moments or NEP densities and readout.
   The backward pass uses this direction to contract the mixed energy
   derivative with respect to parameters and geometry. It can also compute
   a geometry Hessian-vector product without forming a dense Hessian.
   Energy and feature gradients enter separately. A force-only loss leaves
   additive offsets unused.
4. When the backward pass itself must be differentiable (`create_graph=True`),
   [MTP](../curator/model/mtp_backend.py) and [NEP](../curator/model/nep_backend.py)
   replay their Torch formulas with the original inputs, even in `native` mode.

## How the CUDA kernels share work

[MTP](../curator/native/mtp/mtp_cuda.cu) can assign one 128-thread block
to a center. Threads share moments, evaluate invariants and, when needed,
form edge gradients. The energy-only path retains the features required by
the linear readout. The block path requires at least 128 invariants and at
most 128 channels. Mixed derivatives and deterministic-algorithm mode use
the original kernels. Set `CURATOR_MTP_SERIAL=1` to compare paths. Floating
point sums can differ slightly with thread order.

[NEP](../curator/native/nep/nep_cuda.cu) reuses basis values for matching
radial and angular cutoffs. The explicit-row CDESC path uses a warp per
center for readout. Native LAMMPS passes the active edge count at the end
of its device-side row pointers. A compacted graph may therefore use a
larger allocation than its active edge count. Ordinary Python training
still passes a validated, unpadded graph to the extension.

## Check correctness and measure training

From the repository root, run the tests and CPU benchmarks separately. C++17
host probes exercise the same per-center headers as CUDA. To check device
execution, opt in with `CURATOR_TEST_CUDA=1` on an idle, resource-limited GPU host.

```sh
python -m pytest -q test/model/test_mtp*.py test/model/test_nep*.py test/model/test_descriptor_padding.py test/model/test_native_precomputed_scaling.py test/model/test_descriptor_runtime.py test/mliap/test_descriptor_mliap.py
python -m benchmarks.descriptor_training mtp --output mtp-streamed.json
python -m benchmarks.descriptor_training mtp --fixed --output mtp-fixed.json
python -m benchmarks.descriptor_training nep --output nep-streamed.json
python -m benchmarks.descriptor_training nep --fixed --output nep-fixed.json
```

The [CPU benchmark](../benchmarks/descriptor_training.py) uses a 16/4 LiFePO₄
split, two graphs per batch, a 5 Å cutoff and one Torch thread. Streamed mode
reads and builds graphs each step. `--fixed` reuses training batches. Both reuse
validation batches. The warmup epoch updates weights. AdamW uses learning rate
0.0005, zero weight decay and gradient clipping at 10. The loss combines
normalized energy-per-atom MSE with 100 times force-component MSE. JSON includes
stage medians, step P95, throughput, parameter change, data hash and validation
errors in physical units.

## Replay CUDA inference

Use a trusted FP32 `NeuralNetworkPotential` and fixed-cell ASE frames, or an
atomic LAMMPS `.data` file in metal units with `--specorder` in type-ID order.

```sh
python -m scripts.benchmarks.descriptor_runtime model.pth frames.traj --frames 4 --warmup 10 --steps 100 --output replay.json
```

[Replay](../scripts/benchmarks/descriptor_runtime.py) compares the [LAMMPS CDESC](../interface/README.md)
edge kernels with Torch reference serially on one GPU. It updates geometry
on a fixed neighbor list and reduces in FP64 after FP32 calibration.
Use `--neighbors exact` to compact active edges or `--neighbors full` to
retain candidates. Pass the same `--skin` to compare them. `ef` computes energy and forces, `virial` adds
the device virial, and `pressure` reads configurational pressure every step.
CUDA event medians and P95 include launch gaps. The run excludes neighbor rebuilds, integration
and MPI. See the [code map](code-layout.md#how-to-trace-an-operator) for implementation paths.
