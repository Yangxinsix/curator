# PaiNN CUDA message fusion

Set `CURATOR_PAINN_FUSED=1` before starting a JAX or Torch process to
combine the scalar and vector message sums into a single pass over directed
edges. The CUDA kernels accept unsorted edges, repeated endpoints and
32- or 64-bit indices. Atomic additions can change floating-point roundoff.
Leave the variable unset or set it to `0` to use the original framework
operations. Both paths use the same model weights and checkpoints.

The shared kernels need Linux, a matching CUDA toolkit with `nvcc` and
FP32 tensors with 1 to 256 features. Set `CUDA_HOME` to the toolkit root
if necessary. The first eligible call compiles the module into the Curator
cache. Benchmark after warmup.

* JAX selects the implementation during tracing. To change the setting,
  start a fresh process. CUDA execution uses JAX FFI for forward and
  transposed messages, including the mixed derivatives used in force
  training. CPU traces, portable exports, unsupported shapes and backends
  without FFI use the JAX implementation.
* Torch uses the optimized sum and first derivatives in eager inference
  on GPUs with compute capability 8.0 or newer. Without `nvcc` it can
  use the existing Triton kernels. Training, scripting, compilation,
  deterministic algorithms and autocast use regular Torch operations.
  Higher derivatives use a differentiable Torch pullback.
