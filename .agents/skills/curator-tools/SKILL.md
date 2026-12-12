---
name: curator-tools
description: Use Curator CLI, Python or optional MCP tools to inspect atomistic data and models, configure and run ML potential training, predict, evaluate, select structures, extract features, simulate, convert or deploy. For using Curator on real inputs, including requests in Chinese.
---

# Working with Curator

Locate the intended environment with `curator-doctor --json`. Compare `package`, `python`, the checkout revision and the command paths before running anything expensive. When multiple checkouts exist, use the interpreter and launchers from the same environment. For a linked checkout with this skill in the repository, check the checkout's `.venv/bin` and its sibling `../venv/bin` if PATH points elsewhere. Use absolute data and model paths when the client and CLI have different working directories.

## Choose a direct operation

- Inspect a bounded sample with `curator-inspect dataset sample.traj --limit 20 --json`. Counts and label validity refer to the inspected selection. Use `--all` for complete coverage. An ASE slice such as `sample.traj@10:20` selects frames before the limit.
- Preview graph shapes with `curator-inspect buckets DATA --batch-size 16 --cutoff 5 --json` or `api.plan_buckets`. This scans every selected frame on CPU. Add `data.batching=auto` to Torch or JAX training without manual capacities. Read `bucketing`, `bucket_utilization` and `epoch_seconds` from the result. `curator-train --tune-buckets --out NEW_DIR --include-baseline --dry-run --json cfg=FILE` previews a comparison. Omitting `--dry-run` runs separate training trials.
- Discover models with `curator-inspect models --elements Li Fe P O --json`. Check one ID, file or run with `curator-inspect model RUN --json`. Catalog matches can have unknown elemental support. Load trusted weights only. External adapters can download weights.
- For unlabeled frames use `curator-predict -m MODEL -d SAMPLE --device cpu --out NEW_DIR --json`. This produces a JSONL file. Omit the output directory for small interactive results. Torch inference uses raw forces in eV/Å. Use `from curator import api` and `api.predict(model, atoms)` for ASE objects.
- For labeled frames use `curator-evaluate -m MODEL -d SAMPLE --device cpu --out NEW_DIR --no-plot --json`. Check units, label counts and coverage before interpreting errors. Use `--training-backend jax` for native JAX runs and `--domain` if needed.
- For training, selection, simulation or labeling inspect the YAML and use `curator-train cfg=FILE run_path=NEW_DIR --dry-run --json` or the matching command. Check missing inputs, device, budgets, path resolution, and the effective settings. Preview composes configuration only. For a CPU training run explicitly set both `device=cpu trainer.accelerator=cpu`. Keep Hydra overrides separate from the file. When constructing Python calls use `api.train(cfg, overrides=[...])`.
- Read training results from `best_checkpoint`, `last_checkpoint` and `artifacts`. Use the selected checkpoint with `api.select(model, pool, budget=K, out=NEW_DIR)`. For features alone call `api.extract_features(model, pool, out=NEW_DIR)`. Selection indices are relative to the supplied pool.
- Use `curator-convert --help` to choose a conversion mode. For export check `curator-deploy MODEL --out NEW_FILE --dry-run --json`. Specify a new destination for each output. Verify a saved model with a small prediction before using it for dynamics.
- `curator-label` can start external electronic-structure calculations and append to a dataset. Check the chosen calculator, selected indices and requested scope before execution.

Use the seven optional MCP tools for short structured calls when available. Use CLI or Python for long runs, advanced configuration or a client lacking the required tool. A preview, one frame or one training epoch checks the interface and does not establish model quality.
