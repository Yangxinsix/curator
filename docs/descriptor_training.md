# Local descriptor training

Choose `model/representation=mtp` or `model/representation=nep` with the Torch training command. Both presets infer species and the mean number of neighbors from training data. The default device-independent implementation is `model.representation.inference_backend=reference`. This setting affects training and inference. It leaves the state dictionary unchanged.

Run from `example/train` with the package installed.

```sh
curator-train cfg=config.yaml model/representation=mtp data.split_file=../../benchmarks/lifepo4_split.json run_path=../../runs/mtp
curator-train cfg=config.yaml model/representation=nep data.split_file=../../benchmarks/lifepo4_split.json run_path=../../runs/nep
```

The two models use a single energy readout. MTP has a linear, species-dependent readout of scalar contractions with rank at most two and correlation order at most three. NEP uses radial and angular Chebyshev descriptors with a shared or species-specific nonlinear network. Their `node_feat` values contain MTP invariants and NEP hidden activations, respectively.

## Support and fallback

| Path | Inputs | Derivatives and deployment |
| --- | --- | --- |
| MTP reference | Torch floating-point tensors, Bessel, sine or Gaussian radial basis | Autograd, energy and force learning, TorchScript |
| MTP native | CUDA FP32, Bessel, 1 to 32 radial channels per element, cosine or polynomial cutoff, int64 topology | Analytic energy and mixed force, virial and feature losses. Differentiable backward requests replay the Torch formula. TorchScript exports the reference implementation. |
| NEP reference | Torch floating-point tensors and integer species | Autograd, energy and force learning, TorchScript. The legacy CUDA variant is excluded pending a verified mixed backward. |

The native MTP extension builds lazily with the PyTorch extension loader, a compatible CUDA compiler and Ninja. `auto` logs why the reference is selected if a device, dtype, basis or compiler is unsupported. `native` fails explicitly when unavailable. Execution errors propagate. NEP warns on `auto` and rejects `native`. Set `reference` to disable extension loading. Use a shared global energy scale with precomputed derivatives. Per-species energy scales require reference evaluation and calibration before differentiation.

MTP and NEP were extracted from `4d7e364`. The CUDA MTP training derivative and host probe are new. The interface takes directed center-neighbor indices of shape `[E, 2]`, Cartesian edge differences `[E, 3]` in Å, atom types or atomic numbers `[N]`, counts `[G]`, and a graph index per atom for batches. A supplied center CSR pointer is checked before reuse. Unsorted input gradients return in the caller’s order. ML-IAP uses local centers and species for all local and ghost neighbors. Output energies refer to local centers only. Padded nodes, edges and their feature rows contribute zero.

The force-loss direction on a directed edge is the upstream force gradient on its center minus the one on its neighbor, plus any upstream edge-gradient term. The CUDA evaluator propagates one directional derivative through moments and their scalar contractions. It accumulates energy and force terms by species into the coefficient gradients. The atomic bias depends only on the energy term. Geometry derivatives retain the edge Hessian-vector product when required. A pure energy call with no geometry gradients skips the force kernel and adjoint allocations.

## Reproduce the checks

Run from the repository root. The host test builds `test/model/mtp_math_probe.cpp` with an ordinary C++17 compiler and checks the same `mtp_math.h` used by the CUDA kernels. It covers both cutoffs, ghost neighbors, shuffled edges, force-only updates, joint gradients and higher-order fallback. Device execution still needs the optional CUDA tests. Run those on an idle CUDA test host with `CURATOR_TEST_CUDA=1` after checking its resource limits.

```sh
python -m pytest -q test/model/test_mtp*.py test/model/test_nep.py test/model/test_descriptor_padding.py test/mliap/test_descriptor_mliap.py test/model/test_native_precomputed_scaling.py
python -m benchmarks.descriptor_training mtp --output mtp-streamed.json
python -m benchmarks.descriptor_training mtp --fixed --output mtp-fixed.json
python -m benchmarks.descriptor_training nep --output nep-streamed.json
python -m benchmarks.descriptor_training nep --fixed --output nep-fixed.json
```

The CPU benchmark uses the 16/4 LiFePO₄ split with complete labels, two graphs per batch, cutoff 5 Å and one Torch thread. Both modes use the same fixed validation batches. The streamed training mode reads, builds and collates every step. The fixed mode reuses the training batches. Measurements start after one warmup epoch, which also updates weights. The benchmark fixes AdamW at 0.0005 with zero weight decay, clips global gradients to 10, and uses normalized energy-per-atom MSE plus 100 times force-component MSE. Validation errors are restored to physical units. The JSON records stage medians, step P95, epoch throughput, parameter change, data hash and validation history. Use separate invocations to isolate startup costs. Comparisons measure this small CPU workload and do not establish a GPU speedup.

To back out, choose the original representation preset and train with its matching checkpoint. Keep MTP and NEP checkpoints with their own configuration. The two descriptor models do not share weights.
