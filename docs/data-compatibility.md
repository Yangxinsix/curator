# Checkpoint and data compatibility

## Compare historical and corrected energy scaling

Use a trusted, full, single-domain Curator potential and representative structures
with the same species and units as training. From the repository root, a LiFePO₄
checkpoint can be checked on four frames with this command.

```bash
curator-convert old.ckpt --upgrade-energy-scaling \
    --comparison-data 'example/LiFePO4.traj@0:4' \
    --device cpu -o corrected.ckpt
```

The command stages a v1 checkpoint and a separate
`corrected.comparison.json`. Both destinations must be new. Use
`--comparison-report PATH` for another JSON path. The default checkpoint name
adds `_scaling_v1` to the input stem. If the representation lacks a cutoff,
pass the original training cutoff in Å with `--comparison-cutoff`.

Both passes use the same graph and weights with reference labels removed.

| Report field | Interpretation |
| --- | --- |
| `v0` | Explicit replay of the inference convention of Curator main at `c589fa0`. Some output orders could leave derivatives in normalized units. |
| `v1` | The saved convention. Energy-derived observables acquire the energy scale once. Constant energy offsets drop out. |
| `declared_checkpoint_scaling_version` | The input checkpoint dictionary's explicit version, or `null` if unavailable. Loading an unversioned potential uses v1 in memory. Its training convention remains unknown. |
| `summary` | Number of scalar components compared and maximum absolute change across the selected frames for each output. |
| `frames` | For each zero-based position in the selected input, the component with the largest absolute change and its two values. Forces use flattened xyz order and stress uses xx, yy, zz, yz, xz, xy. |
| `input_sha256`, `output_sha256` | Digests of the original and converted files. |

The reader expects Å, eV, eV/Å and eV/Å³. The report's units describe the
intended physical outputs. Treat historical derivative values as raw numbers
until validated. Stress is requested temporarily where a strain derivative
and a finite-volume cell are available. Other frames record
`stress_unavailable`. The saved potential retains its requested outputs.

Changing inference scaling cannot correct past optimization against
inconsistent targets. Evaluate on **independent labeled data** before
deploying. Fine-tuning or retraining may be necessary.

```bash
curator-evaluate --data validation.traj --model corrected.ckpt \
    --device cpu --out revalidation --no-plot
```

Keep old TorchScript and deployed files intact. After validation, export to a
new path with `curator-deploy corrected.ckpt --target_path corrected.pt`.
The comparison requires a conservative `GradientOutput`. For a multi-domain
model, first select a single domain with `curator-convert --multi-to-single`.
For weights-only or compiled artifacts, obtain the original full checkpoint.

## Convert large text trajectories once

The following helper streams ASE-readable frames into a new indexed
trajectory. A failed read leaves the destination unpublished. Existing files
are protected against replacement.

```python
from curator.data import AseDataset
from curator.data.utils import index_trajectory

count = index_trajectory("structures.extxyz", "indexed/structures.traj")
dataset = AseDataset("indexed/structures.traj", compute_neighbor_list=False)
assert len(dataset) == count
```

A list of paths reads shards in input order. The `@start:stop:step` suffix
selects frames within each shard. Negative indices on the combined dataset
count from the end of the whole selection. File-backed ASE, NPZ and SQLite
datasets reopen files or connections per loader process. Keep neighbor
transforms free of live autograd graphs when using workers. The evaluator
enables differentiation after transfer.

## Read and write SQLite frames

New Curator databases store `schema.version = 2` in the info table. Each
frame has three Boolean periodic flags in lattice-axis order. Readers expose
shape `[1, 3]` per frame and `[batch, 3]` after collation. Pass explicit
flags when writing, especially for nonperiodic structures with a box.
An explicit scalar broadcasts to all axes. If the flags are omitted, a
provided cell defaults to all axes periodic.

```python
from curator.data.sql_database import QMDatabase, Sqlite3Dataset

db = QMDatabase("training.db")
try:
    print(db.schema_version, db.pbc_source)
    rows = db[[2, 0, 2]]
finally:
    db.close()

dataset = Sqlite3Dataset(
    "training.db",
    columns=["energy", "forces"],
    compute_neighbor_list=True,
    cutoff=5.0,
)
```

Batch reads preserve order and duplicates. A missing ID raises `KeyError`.
A column projection retains atomic numbers for shape decoding. Neighbor
construction also requests positions, cell and periodic flags. The dataset
attaches the requested index and PBC provenance to sample metadata.

**Legacy scalar databases are read-only.** A warning and
`pbc_source = "legacy_scalar"` identify the fallback. Stored zero and one
map to all-off and all-on. A partial boundary cannot be recovered from one
bit. Rebuild from the original trajectory into a separate database. If an
offline teacher export was interrupted under the old format, regenerate it
under a new name.

## Use consistent units and interpret sparse labels

For Torch readers, `UnitTransform` multiplies each observed field by its
source-to-model factor. Place length conversion before neighbor construction.
A single length factor applies to both positions and cell. Supply the factors
for every independent label requiring conversion. For example, if a file
contains meV and meV/Å with positions already in Å, use the following reader.

```python
from curator.data import AseDataset, UnitTransform

convert = UnitTransform({"energy": 0.001, "forces": 0.001})
dataset = AseDataset("millielectronvolts.traj", cutoff=5.0, transforms=[convert])
```

Missing labels stay absent. ASE derives a missing virial from the negative
stress times the converted volume when the cell has full rank. Explicit
virials take their own unit factor. The ASE dataset multiplies its dataset
weight by the finite nonnegative frame weight in `atoms.info["weight"]`,
which defaults to one.

Both `curator.evaluate.Evaluator` and the historical
`curator.simulate.Evaluator` use the same evaluation code. The simulation
constructor's existing positional arguments and output names are retained.
The evaluator's `energy_unit` and `force_unit` fields describe the units in
metrics, plots and new SQLite exports. Numerical conversion belongs in the
reader. Appending with conflicting recorded units raises an error.

- `num_structures` counts real frames, including those without labels.
- `energy.count` counts finite observed energies. Per-atom metrics divide
  each structure's error by its own atom count.
- `forces.count` counts atoms with at least one observed component.
  Component MAE and RMSE use `component_count`. Norm metrics use only the
  `vector_count` complete vectors.
- Missing references are written as SQL NULL. Padded graphs and replicated
  tail batches with a false graph mask contribute no rows or observations.
- Torch `results.npz` retains the observed label and prediction arrays.
  `energy_frame_index` and `forces_frame_index` map these arrays to zero-based
  positions in evaluation order across all batches.

Run the focused CPU regressions with the native neighbor extension installed.

```bash
python -m pytest -q test/commands/test_calibration_upgrade.py test/model/test_checkpoint_rescale_upgrade.py \
    test/data/test_sqlite_io.py test/data/test_trajectory_io.py test/data/test_input_units.py \
    test/commands/test_evaluator_metrics.py
```
