# curator/select overview

This folder contains the feature extraction, kernel construction, and selection
utilities used for active learning and uncertainty workflows.

## KME v2 in one round

Install the selection dependencies from the repository root with
`python -m pip install -e '.[kme]'`. The first four code cells in the
[selection notebook](../../notebooks/select_with_external_models.ipynb)
run offline on CPU with synthetic data. They compare five selectors on one map.

### Start from an existing checkpoint

Save the following as `select_q5.yaml`. Use an ordered trajectory containing
every candidate, including previously selected frames, exactly once. Set
`anchors: []` for a first round. All frame indices start at zero.

```yaml
model_path: model.ckpt
pool_set: pool.traj
train_set: null
device: cpu
run_path: selection_q5
feature_specs: [{preset: fg-q5-nystrom, num_features: 2048, seed: 2026092901}]
method: op_maxdet
selection_kwargs: {anchors: [2, 9], seed: 3407}
data_batch_size: 8
select_batch_size: 4
save_images: true
```

Run `curator-select cfg=select_q5.yaml`. The `selected` array in
`selection_q5/selected.json` holds **four new original frame indices**.
The file also records calibration, numerical rank and method diagnostics.
`selected.traj` contains the new frames in that order. Use a fresh output
directory for each run. To continue, append the new indices to the anchors.
Keep the pool in the same order or remap the indices first.

The CLI converts one loaded model to FP64 evaluation mode. The selected
readout must act independently on each atom and produce a scalar. For a
multi-domain model, specify a single `target_domain`. The raw derivatives
are evaluated before output rescaling. In Curator's `ScalarLinearLayer`,
the weight multiplier and divisor affect the weight derivative only. The
output multiplier also affects the bias derivative. The Q5 preset does not
use labels, a separate training trajectory, variance normalization or the
legacy H5 feature cache.

Adapters can expose a scalar tensor head through `target_layer` if they can
run in FP64 evaluation mode with gradient tracking off for the backbone.
Q5 uses the last scalar head for a list of layerwise readouts. Edge readouts,
force-only models and ASE calculators without an accessible atomic tensor
head cannot provide the required per-atom parameter gradients.

### Run the same round in Python

```python
from curator.api import select

result = select(
    "model.ckpt", "pool.traj", budget=4, method="op_maxdet",
    device="cpu", out="selection_q5_api",
    cfg={
        "feature_specs": [{"preset": "fg-q5-nystrom", "seed": 2026092901}],
        "selection_kwargs": {"anchors": [2, 9], "seed": 3407},
        "save_images": True,
    },
)
print(result["selected"], result["artifacts"]["selection"])
```

`curator.api.select` requires a positive budget and a fresh output path.
If you pass a Torch module, the Q5 path uses a private copy for FP64 evaluation
and preserves the caller's precision, training mode and hooks. For large
models, supplying a checkpoint path avoids copying a live module.

### Reuse a map from Python

```python
from curator.layer.feature import Q5NystromMap
from curator.select import select_kme

# raw has one FP64 row per atom. For frame sizes [3, 2, 4], offsets = [0, 3, 5, 9].
mapping = Q5NystromMap.fit(raw)
psi = mapping.transform(raw)
indices, info = select_kme(psi, offsets, method="fps", anchors=[0], batch_size=2)
print(indices.tolist(), mapping.diagnostics()["sigmas"])
```

`raw` can also be a sequence of FP64 factor pairs from
`curator.layer.feature.atomic_readout.atomic_readout_factors(model, graph)`.
Use a collated FP64 graph and a model in `double().eval()` mode on the same
device. Concatenate corresponding factors along the atom axis across batches.
Use `GeneralActiveLearning` with the same `feature_specs` as the CLI to handle
batching and filtering automatically. Pass the method as `selection` and the
inference batch size as `batch_size` there. In `select_kme`, `batch_size`
always counts additional frames.

Recompute the raw gradients and refit after a model or ordered pool change.
Global Q5 samples up to 4,096 atoms uniformly without replacement. It uses
P10, P25, P50, P75 and P90 of strictly positive Euclidean gradient distances.
All five Gaussian scales contribute equally to every pair across all elements.
A second draw with the same seed selects up to 2,048 uniform atomic landmarks.
The map retains the numerical rank without structure-diagonal normalization.

| Method | Selection rule |
| --- | --- |
| `op_maxdet` | Greedy log-determinant gain of the summed atomic second moments, with absolute ridge 0.01. |
| `kernel_maxdet` | Frame-kernel MaxDet with ridge 0.01 times the full pool's median diagonal, including anchors. |
| `fps`, `lcmd` | Farthest point or largest-cluster maximum distance on the same frame kernel. |
| `direct` | Up to 512 uniformly sampled frame landmarks, symmetric Nyström projection, then standardization, PCA and BIRCH on the remaining frames. |
| `k1_mean_maxdet`, `k1_mean_lcmd` | First-order frame means with absolute ridge 0.01 for MaxDet. |
| `op_mean_maxdet` | Each frame contributes its mean second moment with absolute ridge 0.01. |

For the four frame-kernel methods, sum the squared inner products of the
atomic embeddings over all atom pairs. The original `max_det_greedy`
retains its relative mean-diagonal default. DIRECT uses the selection seed
independently of the atomic mapping seed. For equal distances to a cluster
center, KME prefers the earlier frame, including the exact midpoint of a
two-member cluster. This can change a historical pick that depended on
roundoff. If BIRCH returns too few representatives, selection reports the
shortfall instead of silently returning a smaller batch.

## Core classes

### [FeatureExtractor](../layer/feature/extractor.py)
- Purpose: attach hooks to a target layer and collect per-layer features/gradients.
- Input/Output: consumes a batch dict and writes `properties.feature` and
  `properties.gradient` into it.
- Notes: can be attached to a model via `register_repr_callback`.

### [KME aggregators](../layer/feature/kme.py)
The standard selection path combines atom features into structure features.
Use [Gaussian projections](../layer/feature/gaussian.py) for joint readout
gradients and [Nyström maps](../layer/feature/nystrom.py) for frozen atomic
landmarks. [Q5](../layer/feature/q5.py) calibrates its map on the ordered pool.

### [FeatureKernel](../layer/feature/kernel.py)
- Purpose: compute a single kernel feature from `(image_idx, feats, grads)`.
- Supports global and local variants (e.g. `full-gradient` vs `local_full-gradient`).

### [FeatureCalculator](../layer/feature/calculator.py)
- Purpose: orchestrate extraction and kernel computation.
- Two modes:
  - Attached to a model via `output_modules`: forward uses already-captured hooks.
  - Standalone: `compute(..., predict=True)` triggers model forward.
- Output control: `output_features=False` suppresses `properties.feature` to reduce memory.
- Can emit `properties.maha_dist` when distance buffers are registered.
- `distance_kernel` chooses which kernel to use for distance (default: first kernel).

### [H5Feature](../layer/feature/store.py)
- Purpose: append-only HDF5 cache for features, counts, and `image_idx`.
- Shape: per kernel datasets stored as `(num_models, n, n_features)`.
- Used for checkpoint/resume and large datasets.

### [FeatureStatistics](../layer/feature/statistics.py)
- Purpose: compute features for a dataset using one or more FeatureCalculators.
- Supports:
  - Multiple kernels per forward.
  - Multiple models (features shape `m x n x p`).
  - HDF5 checkpointing via H5Feature.
  - Optional normalization.
- Uses `FeatureCalculator.compute(...)` directly, so it still returns features even if
  a calculator has `output_features=False` for inference.

### [DistanceMetrics](../layer/feature/distance.py)
- Purpose: compute distance statistics from feature tensors (mean/std/precision).
- Fit/score works on feature arrays only; this class has no kernel awareness.
- Provides Mahalanobis plus Euclidean/Cosine helpers for quick scoring.

### GeneralActiveLearning (`curator/select/active_learning.py`)
- Purpose: end-to-end flow: compute features -> build kernel matrix -> select indices.
- Accepts pool/train sets and optional filtering.

## Kernel and selection utilities

### KernelMatrix hierarchy (kernel.py)
- `KernelMatrix`: interface for kernel matrix access.
- `FeatureKernelMatrix`: dense kernel from feature tensor (`m x n x p`).
- `DiagonalKernelMatrix`: diagonal-only kernel (e.g. uncertainty scores).
- `FeatureCovKernelMatrix`: kernel with covariance weighting.

### Selection algorithms (select.py)
- `max_diag`, `max_dist_greedy`, `max_det_greedy`, `lcmd_greedy`, etc.
- Each consumes a KernelMatrix and returns selected indices.

## Filters (filter.py)
- `Filter` base class with `filter_dataset`.
- `ElementFilter`, `ForceFilter` implement dataset subsetting.
- Used in GeneralActiveLearning to filter pool data before selection.

## How classes interact

### Relationship diagram (Mermaid)

```mermaid
graph TD
  Datasets["Datasets<br/>raw inputs"]
  FE["FeatureExtractor<br/>hook feats/grads"]
  FK["FeatureKernel<br/>kernel compute"]
  KME["KME aggregator"]
  Q5["Atomic readout gradients<br/>Q5 Nyström map"]
  QSEL["select_kme<br/>ordered anchors"]
  FC["FeatureCalculator<br/>orchestrate compute"]
  FS["FeatureStatistics<br/>dataset features"]
  H5["H5Feature optional<br/>checkpoint cache"]
  F["features m x n x p<br/>model features"]
  OUT["outputs<br/>feature (opt) + maha"]
  KM["KernelMatrix<br/>selection kernel"]
  SEL["selection<br/>choose indices"]
  DM["DistanceMetrics<br/>fit + score"]
  STATS["mean / std / precision<br/>distance stats"]

  Datasets --> FS
  FE --> FC
  KME --> FK
  Datasets --> Q5 --> QSEL
  FK --> FC
  FC --> FS
  FS --> H5
  FS --> F
  FC --> OUT
  F --> KM
  KM --> SEL
  FS --> DM
  DM --> STATS
  STATS --> DM
  F --> DM
  STATS --> FC
```

### Feature flow
1. `FeatureExtractor` hooks the target layer and collects `(feats, grads)`.
2. `FeatureKernel` converts those into a single kernel feature.
3. `FeatureCalculator` runs extract + kernel compute for one or more kernels.
4. `FeatureStatistics` runs FeatureCalculator over datasets and models.
5. `H5Feature` stores features and `image_idx` if checkpointing is enabled.

### Active learning flow
1. `GeneralActiveLearning.select(...)` prepares the ordered pool and applies filters.
2. For `fg-q5-nystrom`, [q5_pool.py](q5_pool.py) extracts the atomic gradients,
   fits Q5 and sends the result to [select_kme](kme.py). Earlier selections
   are supplied as anchors in the same pool.
3. Other presets use FeatureStatistics for the pool and optional train set.
   The resulting KernelMatrix is passed to a selector in [select.py](select.py).
4. The returned IDs refer to the original frames. HDF5 subsets index the
   filtered feature store.

### Distance flow (Mahalanobis)
1. `FeatureStatistics` computes features on the training set.
2. `DistanceMetrics` computes mean/std/precision from those features.
3. `FeatureCalculator` can use these buffers to output `properties.maha_dist`
   during forward (when configured). Feature output is optional via `output_features`.

## Recommended usage patterns

### Compute features for a dataset
- Use `FeatureStatistics` with a list of models and desired kernels.
- Enable H5Feature if the dataset is large or you need resume.

### Active learning selection
- Use `GeneralActiveLearning` with pool/train sets.
- Choose a kernel and selection method; optionally filter the pool set.

### Add distance outputs to a model
- Attach a configured `FeatureCalculator` to `model.output_modules`.
- Compute distance statistics once (via `DistanceMetrics`) and register buffers.
- Subsequent forwards can emit `properties.maha_dist`.
