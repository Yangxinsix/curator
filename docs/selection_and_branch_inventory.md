# Selection, simulations and branch inventory

This inventory covers the 2026-12-12 baseline `1505713` and the 2026-12-14
integration of tools, KME v2, LAMMPS and Agent features. Commit names identify the source of a change even when branches
move. The tables distinguish checks in this checkout from tests that live
only at a source revision. The latter are review targets, with no implied
test result. Test names are relative to `test/`.

## Selection and feature maps

| Source | Reusable functionality | Checks in this checkout | Limits and fallback |
| --- | --- | --- | --- |
| KME `2657102` | Parameter-gradient factors, Gaussian sketches and joint random Fourier features (RFF) | `test_readout_gradient_factors.py`, `test_readout_joint_rff.py`, `test_rff_kernels.py` | Joint gradients require a supported native weight layout. Use a supported layer or request the input feature `gnn-id`. |
| KME `2657102` | Exact Gaussian kernel mean embeddings (KME), blocked Nyström transforms and frozen map identity | `test_exact_kme_selection.py`, `test_nystrom.py` | Keep model, layer, width, bandwidth and map fixed across pool and training data. Prepare a distinct basis per ensemble member. Selection with a single shared Nyström state accepts one model. The exact kernel is a Python reference for small problems. |
| KME `2657102` | Versioned unscaled coordinates, ridge MaxDet, greedy and DIRECT selection | `test_greedy_selection.py`, `test_direct_birch_selection.py`, `test_selection_normalization.py` | Use `selection_kwargs.regularization=0` for unregularized MaxDet. DIRECT requires scikit-learn. Fixed-budget MaxDist works without it. |
| KME `f57cb2a` | Pre-calibration atomic readout gradients, FP64 five-bandwidth Nyström maps, first and second moments, anchored FPS, LCMD, MaxDet and landmark DIRECT | `test_q5_nystrom.py`, `test_op_kernel.py`, `test_op_maxdet.py`, `test_kme_selection.py`, `test_kme_cli.py` | [Q5 selection](../curator/select/README.md) calibrates on an ordered pool. Supply anchors as indices into that pool. Rebuild maps when inputs change. |
| Local KME changes on `38a2c02` | Shared streams, randomized pivoted Cholesky, block pivots, projection residuals, adaptive budgets and reusable DIRECT preprocessing | `test_selection_streams.py`, `test_projection_residual.py`, `test_adaptive_selection.py` | Python callers can use `select_until` on a nested prefix. Use `evaluate_budget_grid` for whole DIRECT subsets. Fixed-budget selectors remain available. |
| Local Agent changes on `a98b060` and native PaiNN on `1505713` | Packaged scalar hooks, domain selection, edge readout grouping, HDF5 streaming, correct frame indices and PaiNN weight multipliers | `test_selection_indices.py`, `test_readout_gradient_factors.py` | An edge readout needs supplied edges grouped by structure with at least one edge per structure. Local Mahalanobis scoring expects atoms. Use global pooling for edge features. Test doubles cover external hooks. |
| Ignored tests in local KME | Reciprocal Ewald terms, ZBL screening and atomic energy rescaling | `test_ewald.py`, `test_pair_repulsion.py`, `test_global_rescale_shift_atomic_energy.py` | Three of 28 ignored Python files were extracted. Remaining scripts include external weights, CUDA library checks, prior conversion interfaces, workflow and benchmark drivers. |
| Local KME adapter changes | External checkpoint calibration and MatGL gradient path | `test_external_checkpoint_loading.py`, `test_external_checkpoint_metadata.py`, `test_matgl_finetune_adapter.py` | Provider runtimes and real checkpoints require separate validation. Keep the native checkpoint as a comparison. |

A minimal call on a loaded, evaluation-mode PaiNN model and a trajectory uses
the same preset and batch sizes for both datasets.

```python
from curator.select import GeneralActiveLearning

selector = GeneralActiveLearning(
    [model], device="cpu", batch_size=2, selection="max_det_greedy",
    feature_specs=[{"preset": "fg-sketch", "seed": 3407}],
    save_features="pool.h5",
)
indices = selector.select("pool.traj", train_set="train.traj", select_batch_size=4)
```

Indices refer to the original pool trajectory. The training rows form an
excluded tail. Passing `compute_features_only=True` with an HDF5 destination
streams raw rows directly to disk for the pool and optional training set.
Interrupted exports resume independently per kernel. The cache checks the
feature specification, extractor settings, model count, dataset size and
Nyström map. It cannot detect a replacement checkpoint or reordered frames
with the same dimensions. Use fresh paths when the model, dataset or filter
changes. Preserve old results for comparisons.

Q5 writes selection protocol version 3. Existing selectors keep version 2.
Use a separate JSON file for each protocol. The default preserves feature distances. Historical variance normalization is explicit via
`legacy_variance_normalization=true` or the older
`export_normalized_features=true` alias. It changes selection and is
incompatible with an independent training set or a Nyström map. HDF5
coordinates remain raw. Earlier schedules, optimizer and EMA patches from
`cb007eb` through `38a2c02` require separate training regressions.

## Agent extraction

| Source | Scope | Checks | Omission and fallback |
| --- | --- | --- | --- |
| Agent `31a1eee` | Shared command configuration and backend choice | Current `test_backend_config.py`, `test_mcp_contract.py` | Use Torch and local CLI defaults to bypass optional runtimes. |
| Agent `31a1eee` | Foundation registry, adapter capability filtering and optional MCP runners | Current `test_foundation_registry.py`, `test_mcp_contract.py` | Registry checks are offline. Validate real providers in their own environments. Native models do not require MCP. |
| Agent `31a1eee` | Simulation planning, ASE and TorchSim execution, velocity initialization, summaries, physical units and validation | Current `simulation/test_simulation_contract.py` | The MCP simulation planner handles ASE and TorchSim. Use `curator-simulate` with [the LAMMPS recipe](../example/simulate/lammps/simulate.yaml) for a local LAMMPS job. |
| Agent `31a1eee` | Native readout uncertainty and scriptable node-feature Mahalanobis injection | Current `simulation/test_uncertainty_injection.py` | Use `uncertainty_method="none"` for an unscored smoke run. Such a run cannot establish uncertainty quality. |
| Agent `31a1eee` | [Direct force heads](direct-force.md), scalar/vector and irreps features, [teacher projections and loss schedules](torch-distillation.md) | Current `test_direct_force_output.py`, `test_direct_force_transform_order.py`, `test_feature_distillation.py`, `test_distill_normalization.py` | Preserve the source checkpoint and its transform order. The default reference remains a conservative energy derivative. |
| Agent `31a1eee` | QEq task growth, evaluation, dynamic loss and optional PaiNN controls | Current `test_qeq_task_growth.py`, `test_evaluator_metrics.py`, `test_dynamic_phl.py`, `test_painn_engineering.py` | Use the [charge supervision guide](charge-supervision.md) for the opt-in residual loss. Standard PaiNN keeps the original defaults. |

The [direct MCP server](direct-tools.md) exposes seven operations through isolated
workers. The default `curator-mcp` also supports workflow and training tools.
Use a new `out` directory for each training job, workflow, backend
request, deployment or uncertainty injection. A repeated request returns
`OutputDirectoryInUse` and preserves previous artifacts. To resume, supply
the prior checkpoint as input and write the new run separately. Relative
backend data and cache paths resolve in the caller's working directory.
MCP model injection and deployment use CPU by default. CLI deployment defaults to CPU
and accepts an explicit `--device`.

For `curator.simulate.simulation.run_simulation`, supply a timestep in fs,
temperature in K and pressure in GPa. NPT requires explicit stress capability.
ASE Berendsen also requires `compressibility_GPa_inv`. A direct-use
Mahalanobis check needs independent reference data with a declared role
(`training_reference`, `calibration_reference` or `dft_audit_reference`).
The guard checks the declared role and path equality. The caller must
establish sample independence across different files.

The three-way comparison used local bytes against base `a98b060` and
upstream `31a1eee`. It covered 48 tracked changes and 52 new source,
configuration, documentation and runtime files. Of those 100 paths, 60
matched upstream exactly. A file-level three-way merge of the remaining
40 produced upstream contents for 12, local contents for two, a clean
combined result for one and overlapping edits for 25. Of the 40, 30
matched an earlier Agent revision or a saved A800 workspace blob.

The ten remaining paths fall into four groups.

- `layer/feature/{calculator,statistics,extractor}.py` and
  `select/active_learning.py` supplied the hook, grouping and export cases
  above. Raw edge counts are validated before pooling.
- `commands/select.py` and `configs/select.yaml` predated the current
  selection options. Keep versioned presets and the DIRECT options.
- `layer/_mace_readout_adapter.py` differed in line wrapping.
- `model/adapter/{mattersim,orb,sevennet}.py` exposed provider-specific model
  attributes. Validate each provider against its actual package before
  relying on its internals for readout gradients.

## Native models, LAMMPS and ACVR

| Source | Scope | Checks | Omission and fallback |
| --- | --- | --- | --- |
| LAMMPS `4d7e364` | MTP and NEP references, optional CUDA derivatives and CDESC | Current `test_mtp_backend.py`, `test_nep_backend.py`, `test_cdesc.py` and [descriptor benchmarks](../scripts/benchmarks/README.md) | Keep the Torch reference and validate CUDA on each target device. |
| LAMMPS `4d7e364` | ACE, CACE, DPA4C Nano and Small, native training and inference | Current `test_cluster_backends.py`, `test_dpa4c_backend.py`, `test_descriptor_workflows.py` and `test_lammps_descriptor_cuda.py` | [DPA4C Small](dpa4c.md) supports ML-IAP and TorchScript packages. The native CDESC profile covers Nano. |
| LAMMPS `4d7e364` | Model packages, pressure, host MPI and fused PaiNN | Current `test_lammps_package.py`, `test_lammps_executable.py`, `test_lammps_mpi.py`, `test_painn_fused.py` | [Supported executors](../interface/README.md) cover local models. Single-node CUDA MPI support is restricted to the documented executors. QEq, KSpace and ACVR deployments remain separate. |
| ACVR v1 `99e1462` | Experimental conditioned datasets, joint losses, charge constraints, q-EFA, variational and phonon response | Source `test_acvr_condition_inputs.py`, `test_acvr_joint_loss.py`, `test_acvr_periodic_charge_oracle.py`, `test_efa_periodic.py`, `test_acvr_implicit_backward.py`, `test_acvr_phonon_response.py` | Keep training lifecycle, boundaries and calibration with v1. Dataset conventions and finite differences are candidates for independent reuse. |
| Directional ACVR `e9feb28` | Deployment archive and four root charge, proposal and Ewald changes | Source `experiments/dpa4c_directional_20261117/src/experiments/dpa4c_directional/check_transport.py` | Preserve its manifest and input hashes. Reproduction also needs the original data, split, checkpoint and environment. |
| Curator VELM ACVR v2 `a8de2bc` | Comparison for data, batching and native operators. Experimental Green functions, solver, response, resume and ML-IAP | Source `test_acvr_v2_data.py`, `test_acvr_v2_green.py`, `test_acvr_v2_solver.py`, `test_acvr_v2_response.py`, `test_acvr_v2_training_e2e.py`, `test_acvr_v2_mliap.py` | Keep the v2 solver, residual thresholds, boundary conditions and checkpoint format together. Avoid mixing v1 and v2 calibration. |

The [descriptor presets](descriptor_training.md) use 6 Å for DPA4C and
5 Å for the other families. Override `data.cutoff` explicitly when loading a
different setup. Check the feature layout at the output head. In particular,
scalar/vector features and flattened e3nn irreps require different readouts.
The [cluster guide](lammps/hhu-build.md) covers the CPU, SM80 and SM86
profiles and optional Kokkos NPT patch.

## Pass a simulation to the next selection round

The queued workflow uses the output paths written by each engine or callback.
For a LAMMPS job, the following fragment goes under the job name in the
`simulate` section. Set the command and resource request for the local queue.

```yaml
defaults:
  - simulator: lammps
resources:
  cores: 1
simulator:
  init_traj: seed.traj
  start_index: 0
  engine:
    command: lmp
outputs:
  pool_set: ${run_path}/trajectory.traj
  uncertain_set: ${run_path}/warning_struct.traj
  restart_source: ${run_path}/resume.traj
```

Selection and labeling read the regular trajectories first, followed by
the warning frames. Empty warning files contribute zero frames. Multiple
paths stay in that order in `selected.json` under `dataset.pool`. Q5 anchor
indices refer to this combined frame order. Both `curator.api.select` and
`curator.api.extract_features` accept this ordered list as their `data`
argument. Queued selection always uses the same paths as labeling, even
if a standalone selection config had a `data_url` value.

The next round reads the last frame from the previous job's restart source.
Set `simulator.read_traj` and `simulator.image_index` to override the source
and index for later rounds. The default LAMMPS dump transfers positions.
A new round initializes its own integrator. For callback-based runs, the
workflow uses the actual trajectory writer names. Batched jobs writing
one file per system need explicit start indices so the queue can plan
the paths before the simulation has run. File order follows the numeric
system index, including batches of ten or more.

For a combined trajectory (`per_system: false`), a restart reads the final
frame of each system in order. To read all input frames, set `batch: true`
and `start_index: null`. The queue cannot count future frames in this case.
For subsequent rounds specify `simulator.image_index` explicitly, such as
`[-2, -1]` for two systems, or set `simulator.read_traj` to a restart source.

## Historical CPU evidence and rollback

The selection, simulation and three recovered offline test groups passed
379 CPU cases with the shared CLI and artifact helpers in place. On the
fixed LiFePO4 PaiNN checkpoint, two runs over the same 16-frame pool and
four reference frames selected pool rows `[15, 7, 11, 1]`. Three-step CPU
checks exercised ASE Langevin, ASE with a separate four-frame Mahalanobis
reference and a two-structure TorchSim NVE batch in double precision.
MCP checks covered a one-epoch CPU training job with a rejected duplicate,
scriptable local GNN uncertainty exported to TorchScript and native
readout-gradient uncertainty exported to ML-IAP. These are execution
checks. They do not measure scientific accuracy,
long-time stability, CUDA, MPI or external service behavior.

To isolate a regression, use the runtime alternatives in each row, retain
output files and compare the same inputs with the pinned baseline.
For a code rollback, revert dependent integration commits in reverse order,
including command and configuration wiring when removing a feature.
Use a fresh cache and a new results path for either revision. Keep the source revision, original
checkpoints and data splits together when comparing runs.
