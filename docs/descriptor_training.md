# Local descriptor training

From `example/train`, choose a Torch preset and run one CPU epoch on the
included LiFePO₄ split. The example trains on 16 structures in batches of
two and validates on four. The checkpoint and the compiled TorchScript
model go under the selected run directory.

```sh
preset=ace
curator-train cfg=config.yaml model/representation="$preset" \
  data.split_file=../../benchmarks/lifepo4_split.json run_path="../../runs/$preset"
```

The six choices are `ace`, `cace`, `dpa4c` (Nano), `dpa4c_small`, `mtp`
and `nep`. The training presets infer species from the data. The default
cutoff is 5 Å for ACE, CACE, MTP and NEP, and 6 Å for DPA4C. If you
change a cutoff, keep `data.cutoff` large enough for every radial and
angular interaction.

| Representation | Atomic energy and `node_feat` | Native CUDA limits |
|---|---|---|
| [ACE](../curator/model/ace.py) | Sum spherical harmonic densities by neighbor species and radial channel. Contract products into scalar invariants and apply a linear readout for each center species. | Fixed Bessel basis, `n_max` 1–32. Maximum `l_max` is 4 for correlation 1–2, 3 for correlation 3 and 2 for correlation 4. Density must fit device shared memory. |
| [CACE](../curator/model/cace.py) | Pair learned element embeddings, mix radial channels by Cartesian degree and contract monomials. An atomic network maps local features to energy. | PyTorch 2+, fixed Bessel frequencies, both radial dimensions 1–32, `embedding_dim` 1–4, `l_max` 0–4 and correlation 1–4. Density must fit device shared memory. |
| [DPA4C Nano](dpa4c.md) | Compress the radial network into a table for native evaluation. The Torch reference evaluates it directly. | `channels=8`, `l_max=2`, `radial_modes=0`, three 96-wide SiLU hidden layers. The cutoff must be a multiple of 0.002 Å. |
| [DPA4C Small](dpa4c.md) | Differentiate the native message and invariant contractions through Torch. | `channels=32`, `l_max=3`, `radial_modes=4`, CUDA FP32 or FP64 in eager Torch. Use ML-IAP or TorchScript for LAMMPS. |
| [MTP](../curator/model/mtp.py) | Group neighbors by species, form Cartesian moments of rank 0–2 and contract up to three moments into scalars. A species-specific linear readout maps these features to energy. | Bessel basis, 1–32 radial channels per element, cosine or polynomial cutoff. Torch reference also supports sine and Gaussian bases. |
| [NEP](../curator/model/nep.py) | Learned pair coefficients weight Chebyshev expansions. Combine radial terms with angular density invariants, optionally `q_222` and `q_1111`. A shared or typewise network exposes its single tanh hidden layer as features. | `l_max` 1–4 (≥ 2 for `q_222`), both `basis_size_*` values 0–15, up to 128 hidden neurons. Neighbor normalization and `q_222` coefficients must be fixed. The descriptor must fit device shared memory. |

## Select an implementation

`model.representation.inference_backend` controls **both training and inference**
in eager Torch. Keep the checkpoint with its representation and configuration.
Changing only the backend preserves the state dictionary.

| Setting | Behavior |
|---|---|
| `reference` (default) | Torch operations and autograd on CPU or GPU. Skips CUDA extension loading. TorchScript always exports this path. |
| `native` | Requires CUDA FP32 parameters and geometry (Small also accepts FP64), int64 atom types and indices, and the limits above. Fails explicitly if unavailable. |
| `auto` | Tries native execution. Reports unsupported configurations or extension load failures and uses the reference. Kernel errors propagate. |

On a suitable CUDA host append `device=cuda trainer.accelerator=gpu model.representation.inference_backend=native`.
The [loader](../curator/native/extension.py) needs a compatible CUDA compiler
and Ninja. It caches builds and failures per process and ABI version.
Of these families, [JAX](jax.md) currently implements MTP and NEP. Their JAX
presets use pure JAX for `reference` and `auto` and reject `native`.

## Follow an edge through training

1. Each row of `_edge_index` (shape `[E, 2]`) gives a directed pair `(i, j)`.
   Its vector `r = positions[j] - positions[i] + shift @ cell` is in Å. Native adapters
   [group rows by center](../curator/model/descriptor/native.py), validate any
   supplied CSR pointer and restore gradients to input order. Ghost neighbors
   supply species. Only local centers contribute to the graph energy.
   [Masks](../curator/model/descriptor/outputs.py) exclude padded edges and zero dummy atomic energies and features.
2. The native forward pass supplies `g = dE/dr` when geometry derivatives are
   needed. MTP and NEP can skip force work in energy-only models.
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

[ACE](../curator/model/ace_backend.py) computes energy-loss parameter gradients
directly in CUDA. Its mixed derivatives, [CACE](../curator/model/cace_backend.py)
parameter gradients and [DPA4C Nano](../curator/model/dpa4c_backend.py)
gradients use the [shared Torch replay](../curator/model/descriptor/backend.py).
Nano replays the learned radial network, so interpolation error can affect
comparisons with the native forward. [Small](../curator/model/dpa4c_small.py)
supports a native double backward for force training.

## How the CUDA kernels share work

[ACE](../curator/native/ace/ace_cuda.cu), [CACE](../curator/native/cace/cace_cuda.cu)
and MTP share [radial kernels](../curator/native/radial.h) and matching
[Torch formulas](../curator/model/descriptor/radial.py). The Bessel series
near zero and factored polynomial near the cutoff keep force derivatives
stable. CACE computes the descriptor and geometry derivative in CUDA. In
eager Torch its readout uses autograd for the derivative with respect to
the descriptor.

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
python -m pytest -q test/model/test_ace.py test/model/test_cace.py test/model/test_cluster_backends.py test/model/test_dpa4c*.py test/model/test_descriptor_training.py test/model/test_cdesc.py
preset=cace
python -m benchmarks.descriptor_training "$preset" --output "$preset-streamed.json"
python -m benchmarks.descriptor_training "$preset" --fixed --output "$preset-fixed.json"
```

The [CPU benchmark](../benchmarks/descriptor_training.py) uses the six training
presets above with a common 5 Å cutoff, a 16/4 LiFePO₄ split, two graphs per
batch and one Torch thread. Streamed mode
reads and builds graphs each step. `--fixed` reuses training batches. Both reuse
validation batches. The warmup epoch updates weights. AdamW uses learning rate
0.0005, zero weight decay and gradient clipping at 10. The loss combines
normalized energy-per-atom MSE with 100 times force-component MSE. JSON includes
stage medians, step P95, throughput, parameter change, data hash and validation
errors in physical units.

## Export a descriptor to LAMMPS

Use a trained Curator checkpoint with a single energy head and conservative
edge gradients. For a LiFePO₄ system, replace the path and list the species
in your LAMMPS atom-type order.

```sh
curator-deploy model.ckpt --device cpu --target lammps --backend native_cuda \
  --element-types Li O P Fe --target-path package
```

The [CDESC exporter](../curator/model/descriptor/cdesc.py) supports FP32 MTP,
NEP, ACE, CACE and DPA4C Nano. It checks the model before writing its
parameters, energy scale and per-species shifts. Use a standard CACE
readout with uniform SiLU, tanh or identity hidden activations and a
scalar linear output. The package includes an ML-IAP reference by default.
For other models and DPA4C Small, use `--backend mliap` or `--backend torchscript`
as described in the [LAMMPS guide](../interface/README.md).

## Replay CUDA inference

Use a trusted FP32 `NeuralNetworkPotential` and fixed-cell ASE frames, or an
atomic LAMMPS `.data` file in metal units with `--specorder` in type-ID order.

```sh
python -m scripts.benchmarks.descriptor_runtime model.pth frames.traj --frames 4 --warmup 10 --steps 100 --output replay.json
```

[Replay](../scripts/benchmarks/descriptor_runtime.py) compares native edge
kernels with Torch reference serially on one GPU for the five CDESC profiles.
CACE keeps its Torch readout in this benchmark. Replay updates geometry
on a fixed neighbor list and reduces in FP64 after FP32 calibration.
Use `--neighbors exact` to compact active edges or `--neighbors full` to
retain candidates. Pass the same `--skin` to compare them. `ef` computes energy and forces, `virial` adds
the device virial, and `pressure` reads configurational pressure every step.
CUDA event medians and P95 include launch gaps. The run excludes neighbor rebuilds, integration
and MPI. See the [code map](code-layout.md#how-to-trace-an-operator) for implementation paths.
