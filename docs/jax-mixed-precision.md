# Mixed precision for JAX training

Keep `jax.dtype=float32`. From `example/train`, select one of the following
modes for dense products during training.

```bash
curator-train cfg=jax.yaml trainer.precision=bf16-mixed run_path=../../runs/jax-bf16
curator-train cfg=jax.yaml trainer.precision=16-mixed run_path=../../runs/jax-fp16
```

The first command uses BF16 inputs and weights in eligible matrix products.
The second uses FP16. Both request FP32 accumulation and outputs. Model
parameters, gradients supplied to AdamW, optimizer moments and EMA remain
FP32. Geometry, graph reductions, physical calibration and validation keep
their usual precision. The model weights also load normally for evaluation
and export.

| Family | Eligible dense products |
|---|---|
| PaiNN | Message filters and MLPs, update layers and energy readout |
| MACE | Radial network and energy readout |
| DPA4C | Pair network, radial modes and readout |
| NequIP and Allegro | Scalar MLPs, including radial or pair features and readout |
| eSEN | Message and feed-forward projections, energy readout |
| MTP and NEP | Linear or hidden readout |
| QEq | PaiNN trunk only. The charge solve stays in model precision. |

## Overflow and restart

FP16 starts at a loss scale of 32,768. Each microbatch unscales its
gradients before reduction across devices and before clipping. If the
forward loss is finite but the trainable gradient norm overflows, the
whole optimizer window is skipped. Curator halves the scale and resets
the growth counter. The skipped window contributes its forward loss to
training metrics and advances the data cursor. It leaves the parameters,
EMA, AdamW slots, optimizer step and step scheduler unchanged. Windows with
no active labels leave the scale unchanged. The scale doubles after 2,000
successful updates. BF16 uses no loss scaling.

`train.log` reports the FP16 scale and cumulative skipped overflow windows.
The checkpoint saves the scale and growth counter in `progress.loss_scale`.
Resume with the same precision setting. To change precision, start a new
run from the model weights. Existing full-precision checkpoints retain
their settings and optimizer layout.

Low-precision operands can change forces and convergence. Compare against
a full-precision run on the same data and device before adopting a mode.
