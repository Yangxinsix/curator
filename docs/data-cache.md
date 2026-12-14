# Replaying static Torch batches

For automatic capacities use [automatic graph buckets](auto-bucketing.md) with
`data.batching=auto`. The planner can reuse the cached counts described here.
The following example instead sets a manual capacity.

The default Torch loader still reads variable-length batches. The following
overrides opt in to cached CPU graphs and a fixed shape for the PaiNN example.
Run from `example/train` with the local C++ neighbor extension installed.

```sh
curator-train cfg=config.yaml data.split_seed=3407 data.cache_dir=../../runs/data-cache \
  data.cache_topology=true data.bucket_by_pbc=true data.bucket_seed=3407 \
  data.max_atoms_per_batch=56 data.max_edges_per_batch=2560 \
  'data.micro_padding={buckets:[{graphs:3,atoms:64,edges:2560}]}'
```

## Replaying a split

Use `data.split_file=split.json` for exact sample IDs across runs and backends.
IDs are zero-based and refer to the concatenated source, after any trajectory
slicing. The lists must be disjoint and free of duplicates. A split file
takes priority over split sizes. A small example is

```json
{"train":[5,0,2,3],"validation":[1,4],"test":[]}
```

Without a file, an explicit `data.split_seed` uses a NumPy permutation.
An unset split seed retains the existing Torch RNG stream. Use `data.bucket_seed`
to control shuffling within an epoch. Sharing a split does not guarantee the
same batch order in different training backends.

## Inspecting a cache

Setting `cache_dir` enables a content-addressed index for each split.
Each directory contains `index.json` with the source SHA-256, IDs, split,
domain, unit conversions, neighbor settings, precision and per-frame counts.
The training split also stores summary statistics and a compact QR factor for
fitting per-element reference energies. Missing and non-finite target components
are excluded. The average degree uses the actual directed graph after the
configured neighbor cap.

With `cache_topology=true`, memory-mapped `pairs-*.npy` shards store two local
atom IDs and three integer image shifts per half pair. Each frame records
a shard number and a half-open row range. Loading expands both directions,
reconstructs Cartesian vectors from the current coordinates and cell, and
applies the same stable neighbor cap as the CPU transform. The stored files
contain no autograd tensors. A cache hit still hashes input files and reads
the selected frames during iteration.

Use immutable local source files. Static caching supports the standard
ASE, NumPy and SQLite readers with `UnitTransform`, `TypeMapper` and a final
`NativeNeighborList`. Place unit conversion before the neighbor list.
Topology caching needs a cutoff, `compute_neighbor_list=true` and the default
`return_distance=false`. For stochastic transformations or live sources,
unset `cache_dir` and set `cache_topology=false`. Changing a source,
split or transform creates a new directory. Old directories can be retained
for reproducibility.

## Sizing and resuming a batch

The loader applies the frame limit, atom budget and directed edge budget
together. A frame exceeding a budget raises an error. Only `max_neighbors`
changes graph connectivity. A fixed capacity must include one spare graph
and one spare atom for dummy endpoints. In the example, two 28-atom frames
fit within 64 atoms and three graphs. Set `micro_padding=null` to use the
same sampler with ragged batches.

The loader-level `data.max_neighbors` option uses the same stable NumPy
distance ordering as the JAX reader on identical input coordinates and
precision. The cache key records the ordering policy. Existing explicit
`NativeNeighborList(max_neighbors=...)` transforms retain Torch distance
ordering. The two can choose different neighbors at a nearly degenerate
shell boundary. Reuse the original transform for historical checkpoints.

The Lightning CLI sets `use_distributed_sampler=false` and
`reload_dataloaders_every_n_epochs=1` for bucketed runs. Use the same Trainer
options in Python. Each rank receives complete batches. Repeated tail batches
are marked invalid by `graph_mask`. For multidomain training, sample and
domain weights remain separate and the shorter domain cycles as before.

The bucket sampler records its seed, epoch, batch plan fingerprint and
consumed position. Keep the training split, world size, budgets and input
data unchanged on resume. Checkpoint at optimizer boundaries. In a custom
loop, call `dm.mark_consumed()` after processing a training batch and restore
`dm.state_dict()` with `dm.load_state_dict(state)` after setup and before
requesting the training loader. This avoids counting worker prefetch as
completed training.

## Measuring CPU costs

From the repository root, run

```sh
PYTHONPATH=. OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  python benchmarks/data_cache.py example/*.traj --frames 512 --workers 0 2 4
```

The benchmark compares the same seeded frames and checks frame, atom and
edge totals. It reports setup, cold cache construction, warm startup, cache
bytes, median epoch time, P95 batch latency and throughput. Timing spans
dataset reads, graph preparation and collation. Model execution and device
transfer are outside the measurement. CPU worker overhead can dominate small
batches. Choose worker counts and caching independently for each workload.
