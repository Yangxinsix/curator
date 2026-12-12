# Batched neighbor search

`BatchNeighborList` still defaults to `Native`. To select eager Torch cell
lists on the device holding the positions, pass a flat batch to the transform.

```python
from curator.data import BatchNeighborList
from curator.layer import PairwiseDistance

search = BatchNeighborList(
    cutoff=5.0, neighbor_list="Batched", max_candidates=2_000_000,
    max_edges=100_000, return_cell_displacements=True,
)
graph = search(batch.copy())
pairwise = PairwiseDistance(
    cutoff=5.0, compute_neighbor_list=True, batch_neighbor_list=search,
)
```

The input is `positions[N,3]`, `n_atoms[B]`, and, for periodic structures,
`cell[B,3,3]` or `cell[3*B,3]` and `pbc[B,3]`. Supply all three flags for each
frame in a mixed batch. Missing PBC defaults to periodic when a cell is
present. Open axes may have zero cell vectors. A partial lattice requires
independent periodic vectors. Only floating point CPU and CUDA tensors
support this implementation's FP64 candidate arithmetic. Use a build of
Torch with `scatter_reduce_` for this optional path.

* `_edge_index[E,2]` gives center and neighbor. `_cell_shift[E,3]` uses
  integer lattice units in the original coordinates. Multiply its row by
  the frame's cell and add the result to the neighbor position minus the
  center position. The Cartesian translation is also available as
  `_cell_displacements` when requested.
* `_edge_ptr[N+1]` gives offsets into the center-sorted edge list.
  `_n_pairs[B]` counts directed edges per graph. Keep both in sync when
  filtering or reordering edges elsewhere.
* `max_candidates` limits each expansion into image sites, stencil queries or
  pair candidates. `max_edges` limits directed candidates including the skin.
  With `strict=True`, overflow raises `CellListOverflow`. Otherwise the whole
  batch is rebuilt with Native and a warning records why. Inspect
  `search.neighbor_list.last_fallback_reason` and `overflow_count`. These
  limits constrain the optional path, so a fallback can return more than
  `max_edges`. Only `max_neighbors` applies physical nearest-neighbor capping.
* The model's strict cutoff remains separate from the Native candidate
  tolerance. The discrete graph is detached. The returned vectors and
  distances depend on the current position and cell tensors, so gradients
  through continuous geometry are preserved.

## MD reuse

For ASE, put the transform directly in the reader or the calculator's
`transforms`. A reader constructs CPU tensors. To search on CUDA, use the
batch transform after transfer instead.

```python
from curator.data import AseDataReader
from curator.data._neighborlist import BatchedCellList

neighbors = BatchedCellList(cutoff=5.0, skin=0.3)
reader = AseDataReader(cutoff=5.0, transforms=[neighbors])
```

Use one transform per trajectory. The optional Verlet list retains all
candidates within cutoff plus skin. Every step recomputes geometry, the
cutoff mask and the neighbor cap. A movement over half the skin relative
to the last rebuild, a changed periodic image, cell, PBC or batch partition
invalidates the snapshot. Inspect `neighbors.rebuilds` and
`neighbors.cache_hits`. Call `clear_cache()` to release it early. Set
`skin=0` to rebuild every step.

## Reproduction and rollback

Run from the repository root with the C++ extension installed.

```sh
python -m pytest -q test/data/test_batched_cell_list.py test/data/test_native_neighborlist.py
python -m benchmarks.batched_neighbors --backend Native --workload md
python -m benchmarks.batched_neighbors --backend Batched --workload md
python -m benchmarks.batched_neighbors --backend Batched --workload md --skin 0.3
```

Use `--split-file split.json` for fixed training IDs. The default example is
LiFePO4. The `md` workload replays small coordinate displacements. The
`graph` workload measures read, collate, transfer and construction only.
`train` also runs a 128-channel, three-block PaiNN energy and force update
with AdamW at 0.0005. It uses raw labels for timing, with per-atom energy
MSE and force-component MSE weighted by 100. It is not a convergence test.

The optional CUDA test and benchmark require `CURATOR_TEST_CUDA=1` and an
available GPU. Select `--device cuda` for the benchmark. Use one process at
a time and verify available memory before launch. The implementation uses
eager dynamic shapes and scalar synchronization for capacity checks.
Compare end-to-end time, including transfer, on the intended workload.
For TorchScript or to revert, use the existing precomputed Native graph
path and remove the optional transform.
