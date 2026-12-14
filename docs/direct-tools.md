# Curator CLI, Python and MCP

Install Curator in the environment that will run the commands. Python and the command line work with the base package. Add `.[mcp]` for the stdio server, `.[jax]` for JAX or `.[selection]` for DIRECT. Use `curator-doctor --json` to compare the actual Python executable, package, source revision, command paths and optional modules. Availability means that Python found the module. It does not guarantee that a backend can load a particular model.

## A short CPU example

Run these commands from a checkout. Each run should use fresh output paths. The training example reads data relative to the working directory.

```bash
curator-inspect dataset example/LiFePO4.traj --limit 16 --json
curator-inspect models --elements Li Fe P O --json
(cd example/train && curator-train cfg=config.yaml --dry-run --json)
(cd example/train && curator-train cfg=config.yaml --json)
curator-inspect model runs/train --json
curator-predict -m runs/train/compiled_model.pt -d example/LiFePO4.traj@448:449 --json
curator-evaluate -m runs/train -d example/LiFePO4.traj@448:449 --device cpu --out runs/score --no-plot --json
curator-select model_path=runs/train pool_set=example/LiFePO4.traj@0:5 method=max_dist_greedy select_batch_size=2 device=cpu run_path=runs/selection --json
```

The one-epoch example checks the interfaces. Use held-out data and appropriate scientific validation to judge a model.

## Python

For an interactive session after the example training run, use the same environment and start at the repository root.

```python
from ase.io import read
from curator import api

frame = read("example/LiFePO4.traj", index=448).copy()
model = api.load_model("runs/train", device="cpu")
point = api.predict(model, frame)["predictions"][0]
print(point["energy"], point["forces"][0])

report = api.evaluate(model, "example/LiFePO4.traj@448:449")
print(report["metrics"]["forces"]["mae"], report["label_counts"])
choice = api.select(model, "example/LiFePO4.traj@0:5", budget=2,
                    method="max_dist_greedy", out="runs/python-selection")
print(choice["selected"])
```

| Task | Python entry points | Details |
|---|---|---|
| Configure | `resolve_config`, `prepare_config` | Preview as a JSON-compatible dictionary or get a composed DictConfig for execution. |
| Data | `inspect_dataset`, `index_trajectory`, `resolve_split` | Sample up to 100 frames by default. `limit=None` or CLI `--all` scans the selection. Label counts cover inspected frames. |
| Graph batches | `plan_buckets`, `tune_buckets` | Preview graph capacities on CPU or [compare training policies](auto-bucketing.md) with serial runs. Only the latter starts training. |
| Models | `list_models`, `inspect_model`, `load_model` | The offline registry retains unknown element support with a warning. Inspection reads metadata by default. Loading a trusted checkpoint can execute Python. External adapters may download weights. |
| Inference | `predict` | Torch models or ASE calculators. Returns raw forces before constraints and uses ASE units. Use `out=directory` for streaming JSONL. Frame indices are relative to the selection, and stored frame IDs are retained. |
| Evaluation | `evaluate`, `evaluate_config` | Compare predictions with valid labels. Omit `out` to keep metrics only. Use `training_backend="jax"` with a JAX checkpoint, plus `domain` or `properties` as needed. |
| Selection | `select`, `extract_features` | Use a native checkpoint or loaded model. Pass selection settings in `cfg`. The CLI accepts `compute_features_only=true save_features=true` for HDF5 export. |
| Training | `train` | Supply a YAML path or mapping and optional overrides. `temporary=True` selects the temporary training command. Results include checkpoint paths, metrics and the training record. |
| Dynamics | `simulate` | Supply a simulator configuration. Inspect the reported step count, early stop flag and paths to actual trajectories. |
| Labeling | `label` | May launch an external calculator and append to a dataset. Preview with `curator-label cfg=FILE --dry-run --json` first. Use separate directories for independent partitions. |
| Export | `convert_checkpoint`, `deploy` | Pass a new file path as `out`. Conversion requires an explicit Python `mode`. Deployment supports `torchscript`, `python-object` and `mliap`. Both accept `dry_run=True`. |

### Configuration and results

```python
from curator import api

settings = {"device": "cpu", "trainer": {"accelerator": "cpu"},
            "data": {"datapath": "example/LiFePO4.traj"}}
overrides = ["trainer.max_steps=3", "task.optimizer.lr=0.001"]
plan = api.resolve_config("train", settings, overrides)
print(plan["missing"], plan["config"]["trainer"]["max_steps"])
```

The file or mapping overlays packaged defaults. Explicit overrides apply last. For single commands pass the file as `cfg` and omit it from `overrides`. Paths inside YAML resolve from the caller's working directory. Preview reports missing standard inputs and composes options without loading model targets. File existence, device availability and full backend validation can still fail at execution.

Use `--json` for one machine-readable document on stdout. Logs go to stderr. Check the exit code and `ok`. Preview uses `status="preview"`, completed operations return `status="completed"` and failures carry `error.type` and `error.message`. Python callers receive exceptions. Use new output locations and follow returned artifact paths. For large training or selection jobs prefer a separate CLI process.

Normal Hydra commands retain Hydra help and multirun. The structured `--json` and `--dry-run` flags handle one job with key-value overrides. For checkpoint filenames containing an equals sign, prefer a run directory, Python arguments or the explicit `--model` option of `curator-evaluate` and `curator-predict`.

## Optional MCP client

Use the absolute path to the installed `curator-mcp-direct` in your client, or `python -m curator_mcp.direct` with the same environment. [mcp_config.json](../mcp_config.json) assumes the environment is already on PATH. The seven tools use the same operation names and results as the Python API.

| Tool | Minimal arguments |
|---|---|
| `resolve_config` | `{"command":"train","overrides":["trainer.max_steps=3"]}` |
| `inspect_dataset` | `{"data":"sample.traj","limit":20}` |
| `list_models` | `{"elements":["Li","O"],"limit":5}` |
| `inspect_model` | `{"model":"runs/train"}` |
| `predict` | `{"model":"runs/train","data":"sample.traj@0:1"}` |
| `evaluate` | `{"model":"runs/train","data":"test.traj"}` |
| `select` | `{"model":"runs/train","data":"pool.traj","budget":2,"out":"runs/chosen"}` |

Each call starts an isolated worker in the server's Python environment with a 600-second timeout. Use absolute paths when the client and worker have different working directories. Tool failures set `isError`. Catalog pages return `next_offset`. Supply `out` for more than eight prediction frames. This interface is intended for local, trusted inputs. Only the seven named operations are registered. To also expose the full training, simulation, runtime and deployment tools, use `curator-mcp` or `python -m curator_mcp.server`. These retain the existing job and package operations.

The [Curator skill](../.agents/skills/curator-tools/SKILL.md) provides task selection and command examples for local coding agents.

## LAMMPS packages

```sh
curator-deploy model.ckpt --target lammps --element-types Si --out potential --dry-run --json
curator-deploy model.ckpt --target lammps --element-types Si --out potential --json
```

The equivalent Python call is `curator.api.deploy("model.ckpt", format="lammps", element_types=["Si"], out="potential")`. Keep the payloads next to the returned `artifacts.model` manifest. Use a fresh manifest name for each export. See the [LAMMPS interface](../interface/README.md) for executor selection and supported models.

`curator-inspect model potential --json` verifies the manifest and the checksums
of the declared payloads, including any ML-IAP fallback. It reports the executor,
species order and cutoff without deserializing the model. If the package shares
a directory with a training run, pass the explicit path to `model.json`.

For a supported FP32 native descriptor, use the raw format to inspect or
exchange tensors independently of the deployment package.

```bash
curator-deploy descriptor.ckpt --format cdesc --out descriptor.cdesc --json
curator-inspect model descriptor.cdesc --json
```

The existing `--lammps-desc` flag is an alias for `--format cdesc`. The Python
equivalents are `curator.api.deploy("descriptor.ckpt", format="cdesc", out="descriptor.cdesc")`
and `curator.api.inspect_model("descriptor.cdesc")`. Raw files use the model's
species order and hold a single potential. Use the complete LAMMPS package
to set a different atom type order or include a reference executor.
Use the original checkpoint with `curator-predict`.

To access the tensors directly, import `read_cdesc` and `write_cdesc` from
`curator.model.descriptor.cdesc`. The writer calculates the parameter digest
from the supplied tensors. Omit the stored checksum when writing an updated
copy.

```python
from curator.model.descriptor.cdesc import read_cdesc, write_cdesc

record = read_cdesc("descriptor.cdesc")
fields = {key: value for key, value in record["fields"].items() if key != "parameter_sha256"}
digest = write_cdesc("copy.cdesc", record["model_kind"], record["species"], fields)
assert digest == record["parameter_sha256"]
```
