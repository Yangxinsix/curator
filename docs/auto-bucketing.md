# Automatic graph buckets for training

Use `data.batching=auto` to train on a small set of graph shapes. Curator counts atoms and directed edges, packs complete structures, pads batches and masks inactive entries. The same planner drives Torch and JAX. Existing configurations keep their defaults. Torch normally uses ragged batches and JAX infers one capacity from the selected training and validation frames.

## Start with a CPU preview

Run from a checkout with the native neighbor extension installed. The preview reads **every selected frame** without loading a model, needing labels, or importing a training backend.

```sh
curator-inspect buckets example/LiFePO4.traj --batch-size 16 --cutoff 5 --json
curator-inspect buckets example/dataset_1593.traj@0:200 --batch-size 8 \
  --max-buckets 4 --target-utilization 0.9 --max-atoms-per-batch 1536 --json
```

```python
from curator import api

preview = api.plan_buckets("example/LiFePO4.traj", batch_size=16, cutoff=5.0)
print(preview["per_frame"], preview["buckets"])
print(preview["utilization"], preview["target_met"])
print(preview["single_bucket_reference"]["saved_fraction"])
```

The API accepts ASE structures, ASE-readable files, Curator SQLite files and iterables of those inputs. The preview covers the selected frames as one population. Use the same cutoff, neighbor cap and budgets as training. Custom data transforms or a different coordinate precision can change edge counts. The training manifest is authoritative for each actual split.

`single_bucket_reference` applies the default JAX capacity formula to this selection and the same number of batches. `saved_fraction` reports the fraction of allocated slots avoided by the automatic shapes. It estimates storage savings only. Real training can have different splits and packing order.

## Run an example

The [small example](../example/train/auto_buckets.yaml) uses 16 training frames and four validation frames. These commands run three CPU epochs each. JAX needs the optional `.[jax]` dependencies.

```sh
curator-train cfg=example/train/auto_buckets.yaml run_path=runs/auto-jax --json
curator-train cfg=example/train/auto_buckets.yaml training_backend=torch run_path=runs/auto-torch --json
```

For a new dataset start from your training configuration. Remove explicit `jax.buckets` on JAX or `data.micro_padding` on Torch before enabling the planner. The example's split IDs and hard budgets belong to its example data.

```yaml
data:
  batching: auto
  batch_size: 16
  val_batch_size: 8
  bucketing:
    max_buckets: 6
    target_utilization: 0.85
```

`data.bucketing.mode=auto` is an equivalent opt-in. Set both switches to null to disable automatic planning. The default validation size follows the training size on JAX and half the training size, rounded down to at least one, on Torch. Set `val_batch_size` explicitly for comparisons.

| Setting | Effect |
|---|---|
| `batch_size` | Maximum number of physical structures per training batch. |
| `max_atoms_per_batch`, `max_edges_per_batch` | Optional hard limits on **real** atoms and directed edges. A single frame over budget fails with its split-local index. No structure is cropped. |
| `max_neighbors` | Limits neighbors per atom and changes the physical graph. Leave unset when the model requires the complete cutoff graph. |
| `bucket_by_pbc` | Separate frames with different periodic axes. |
| `bucket_width` | Optional hard bins for atom counts. Width 16 groups 1–16, 17–32 and so on. |
| `bucketing.max_buckets` | Upper bound on the number of graph shapes **per domain and split**. Other static model inputs, devices or accumulation windows can produce additional compilations. |
| `bucketing.target_utilization` | Soft target for both atom and edge utilization. Spare atoms, hard boundaries, tails and the bucket limit can prevent reaching it. |
| `cache_dir`, `cache_topology` | Reuse CPU frame indices and optional neighbor graphs for immutable sources. See [the data cache guide](data-cache.md). |

Training and validation have independent plans. A large validation frame does not inflate the training shapes. Torch plans a test split only on request. Multi-domain training keeps each domain's weights and sampling behavior. A domain can override individual bucketing fields. Validation and training use the same hard budgets.

## How the planner packs frames

1. Within each compatible group, order frames by their larger relative atom or edge cost. Reserve enough space to exchange similar frames on later epochs.
2. Pack up to the frame, atom and edge limits. Split the set of batch sizes where doing so saves the most normalized atom and edge capacity. Include one spare graph and one spare atom for safe dummy endpoints.
3. Score each partition using the loader's actual choice of the fitting shape with fewest edges, then atoms, then graphs. Stop at the requested utilization, the shape limit or exhaustion of useful splits.
4. If the grouped layout misses the target, also distribute large and small frames across batches in alternating order. Use that layout only if it improves the lower utilization without adding batches.

With `shuffle=true`, compatible frames and complete batches reshuffle deterministically each epoch. Torch uses `data.bucket_seed`, JAX uses the training `seed`. Turning off shuffle freezes the planned order, which can differ from source order. A shared `data.split_file` fixes membership across backends. Changing the batching policy or batch size can change the optimization trajectory. Keep plans, batches, topology, sources and split membership fixed when resuming. To change policy, start a new run from weights.

## Read the measurements

```python
from curator import api

result = api.train("example/train/auto_buckets.yaml", overrides=["run_path=runs/auto-python"])
plan = result["bucketing"]["domains"]["default"]["train"]
print(plan["layout"], plan["buckets"], plan["target_met"])
print(result["bucket_utilization"])
print(result["epoch_seconds"])
```

- `bucketing.domains` reports one planned pass at epoch 0, before trainer limits, repeated domains or distributed sharding. `usage` keys give graph × atom × edge capacities.
- `bucket_utilization` reports observed physical counts divided by allocated slots, including spare slots in the denominator. `padding_fraction` gives the complement. An empty edge allocation has utilization 1. These are storage ratios, independent of label counts or GPU occupancy.
- Both backends count processed training batches, including batches without active labels. `training.progress.updates` tracks actual optimizer updates. Torch reports the writing rank in distributed runs with `scope=rank_zero`. Counts continue through compatible resumes. Shape-level counts are in `bucket_usage` on Torch and `progress.bucket_usage` on JAX.
- `epoch_seconds` gives elapsed times for this invocation, including validation and checkpoint work. A stop or restart inside an epoch can produce a partial interval.

## Compare policies on the actual machine

`curator-train --tune-buckets` runs real training in serial, fresh child processes. Use a representative subset first. The following sweep has six trials. Add `--dry-run` to list them without training or creating files.

```sh
curator-train --tune-buckets --out runs/bucket-test --device cpu \
  --batch-sizes 2,4 --max-buckets 1,3 --epochs 3 --include-baseline \
  cfg=example/train/auto_buckets.yaml --json
```

```python
from curator import api

sweep = api.tune_buckets(
    "example/train/auto_buckets.yaml", out="runs/bucket-test-python",
    batch_sizes=[2, 4], max_buckets=[1, 3], include_baseline=True, epochs=3,
)
print(sweep["recommended_overrides"])
```

- The default candidates use the configured batch size with one bucket and with the configured maximum. `--include-baseline` adds the ordinary batching path at each size. The result recommends overrides and leaves the input configuration untouched.
- Each trial uses a fresh single-domain run on one device, a fixed seed, full epochs and one validation per epoch. Use a fresh output directory. The sweep disables external loggers, profiling and deployment and keeps normal checkpoints inside each trial. Configured caches can be shared. Use trusted configs and callbacks. Precompute shared teacher labels before the sweep.
- Ranking uses training frames divided by the median duration of epochs after one warm-up epoch. This includes validation and checkpointing. `wall_seconds` includes process startup and compilation. Compare it for short jobs. Throughput alone cannot predict convergence or validation accuracy.
- `--device cuda` opts in to GPU trials. `--max-peak-mib` filters by the **measured** framework allocator peak after each run. It does not enforce a device-wide memory limit. Choose conservative batch budgets first. Torch trials cap the process allocator at 50%. JAX trials disable preallocation and request at most 50%. CPU trials report a null GPU peak. A worker failure stops the sweep. Inspect `trial.log` before retrying.
- `tuning.json` contains the measurements and suggested overrides. A recommendation may favor the original dynamic Torch path. Check the chosen batch size against the learning rate and accumulation schedule before applying it to a full run.

## JAX compilation cache

Set `jax.compilation_cache_dir` to a local directory writable only by trusted users. Use the same directory across runs to reuse compiled executables for compatible shapes and environments. `jax.compilation_cache_min_compile_time_secs` optionally changes the write threshold. Null values inherit JAX settings. The recorded `compilation_cache` describes the effective settings. It does not count hits. The CPU topology cache and compiled executables are independent.

```sh
curator-train cfg=example/train/auto_buckets.yaml run_path=runs/auto-repeat \
  jax.compilation_cache_dir=runs/jax-compile-cache --json
```

Standalone JAX evaluation accepts `--compilation-cache-dir` and `--compilation-cache-min-compile-time-secs`, or the matching Python keywords with underscores. Standalone evaluation retains its existing batch policies.

## Coverage and limits

- Padding parity tests cover energy, forces and parameter gradients for Torch PaiNN, MACE, NequIP, MTP and NEP and JAX versions of those models plus Allegro, eSEN and QEq. Torch QEq and Ewald have separate padding checks. The reciprocal grid still depends on the physical cell.
- Torch external Allegro and eSEN backbones receive physical graphs and their projected features are padded again. Their internal shapes remain dynamic. For edge outputs, return a named `edge_features` or `edge_feats` field so the wrapper still reduces edges when their count equals the number of atoms. An unnamed tensor from a feature hook is treated as node features if both counts match. Use position derivatives for backbones that rebuild distances from positions.
- The portable tests use simulated external backbones. Separate CPU checks used a small Allegro model (NequIP 0.18.0 and nequip-allegro 0.8.3) and FairChem 2.20.0's `eSCNMDBackbone` through `ESENRepresentation`. These checks cover the batch conversion and training gradients. Verify any specific pretrained backbone separately. Independent per-structure adapters reject padded input when they cannot reconstruct the output shape.
- The Torch loader needs a stable, precomputed neighbor graph. Arbitrary stochastic topology changes or custom layers that ignore masks need separate validation. Fixed input shapes alone do not guarantee full-graph compilation.
- Dense Torch Hessians scale quadratically in the padded atom count. Prefer projected labels and probes or runtime sampling for large batches. Precomputed ragged sampled columns are unsupported.
