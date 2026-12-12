"""Physical teacher targets for JAX training, prepared outside the student tape.

Offline labels live on the input frames. Online teachers run once per batch
before the student update. Both paths use the same masks and probe vectors.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
import warnings

import numpy as np

from curator.core.index import file_fingerprint

from ..data.frames import PERIODIC_PACKING_VERSION
from ..data.labels import ATOM_SHAPES, GRAPH_SHAPES, HESSIAN, PROBES, PROJECTED, SUPPORTED

SAMPLED = HESSIAN + "_sampled"
INDICES = HESSIAN + "_sample_indices"
_SCHEMA = "curator.jax.teacher.v1"


@dataclass(frozen=True)
class _Target:
    student: str
    source: str
    only_train: bool

    @property
    def column(self):
        return "teacher_" + self.source

    @property
    def dynamic(self):
        return self.student == PROJECTED and self.source == HESSIAN


def _specs(cfg):
    task = cfg.get("task", {})
    options = task.get("distill") or {}
    outputs = task.get("outputs") or []
    pathways = set()
    targets = []
    if isinstance(outputs, dict):
        outputs = [dict(item, name=item.get("name", key)) for key, item in outputs.items() if item is not None]
    for item in outputs:
        if isinstance(item, str):
            item = {"name": item}
        if not (str(item.get("_target_", "")).endswith("DistillOutput")
                or "student_property" in item or "teacher_property" in item
                or str(item.get("name", "")).endswith("_distill")):
            continue
        name = item.get("name", "").removesuffix("_distill")
        student = item.get("prediction_property") or item.get("student_property") or name
        source = item.get("teacher_output_property") or (HESSIAN if student == SAMPLED else student)
        if item.get("teacher_projection_probe_key"):
            source = HESSIAN
        if source not in SUPPORTED:
            raise ValueError(f"Unsupported JAX teacher property {source}")
        if student != source and not (source == HESSIAN and student in (SAMPLED, PROJECTED)):
            raise ValueError(f"Incompatible teacher {source} and student {student}")
        spec = _Target(student, source, bool(item.get("only_train", True)))
        if (item.get("teacher_property") or spec.column) != spec.column:
            raise ValueError(f"Expected task.outputs teacher_property={spec.column}")
        if item.get("teacher_model_path"):
            pathways.add(str(item["teacher_model_path"]))
        if item.get("teacher_cfg"):
            raise ValueError("JAX loads teacher architecture from its checkpoint. Remove teacher_cfg.")
        targets.append(spec)
    if options.get("teacher_model_path"):
        pathways.add(str(options["teacher_model_path"]))
    if len(pathways) > 1:
        raise ValueError("JAX distillation requires one common teacher_model_path per task")
    teacher = next(iter(pathways), None)
    mode = options.get("mode") or ("online" if teacher and not options else "offline")
    return tuple(targets), teacher, mode


def validate(cfg):
    """Validate task options before loading data or importing a compute backend."""
    targets, teacher, mode = _specs(cfg)
    task = cfg.get("task", {})
    options = task.get("distill") or {}
    if not targets:
        if options:
            raise ValueError("task.distill requires distillation outputs")
        return
    if any(t.dynamic for t in targets) and any(t.source == PROJECTED for t in targets):
        raise ValueError("Fixed and dynamic projections require different teacher probes. Choose one.")
    if mode not in ("offline", "online"):
        raise ValueError("task.distill.mode must be offline or online")
    if mode == "online" and (not teacher or options.get("teacher_labels_path")):
        raise ValueError("Online task.distill needs teacher_model_path and no teacher_labels_path")
    if teacher and Path(teacher).suffix.lower() in (".pt", ".pth", ".ckpt", ".model"):
        raise ValueError("JAX teacher_model_path requires a JAX NPZ checkpoint. Export Torch teacher labels offline.")
    if options.get("teacher_cfg"):
        raise ValueError("task.distill.teacher_cfg is unnecessary for self-describing JAX checkpoints")
    if options.get("label_scope", "dataset") not in ("dataset", "split"):
        raise ValueError("task.distill.label_scope must be dataset or split")
    if options.get("overwrite") and options.get("resume"):
        raise ValueError("Choose either task.distill.overwrite or task.distill.resume")
    if options.get("batch_size") is not None and (type(options["batch_size"]) is not int or options["batch_size"] < 1):
        raise ValueError("task.distill.batch_size must be positive")
    probes = task.get("projected_hessian") or {}
    if probes.get("distribution", "rademacher") not in ("gaussian", "rademacher", "sign"):
        raise ValueError("task.projected_hessian.distribution must be gaussian or rademacher")
    for name, value in (("hessian_num_samples", task.get("hessian_num_samples", 4)),
                        ("projected_hessian.num_probes", probes.get("num_probes", 4))):
        if not isinstance(value, int) or value < 1:
            raise ValueError(f"task.{name} must be a positive integer")


def _blocks(batch):
    start = 0
    for i, n in enumerate(batch["n_atoms"]):
        stop = start + int(n)
        if batch["graph_mask"][i]:
            yield i, slice(start, stop)
        start = stop


def _rng(batch, i, seed, step, stream):
    index = int(batch["frame_index"][i]) if "frame_index" in batch else -1
    domain = int(batch["_domain"][i]) if "_domain" in batch else 0
    return np.random.default_rng([seed, step, stream, domain, index if index >= 0 else i])


def _probes(batch, settings, seed, step):
    count = settings.get("num_probes", 4)
    probes = np.zeros((count, *batch["positions"].shape), batch["positions"].dtype)
    for i, nodes in _blocks(batch):
        rng = _rng(batch, i, seed, step, 0)
        vectors = probes[:, nodes]
        if settings.get("distribution", "rademacher") == "gaussian":
            vectors[:] = rng.standard_normal(vectors.shape)
        else:
            vectors[:] = 2 * rng.integers(2, size=vectors.shape) - 1
        if settings.get("normalize", True):
            vectors /= np.maximum(np.linalg.norm(vectors, axis=(1, 2), keepdims=True), 1e-12)
    return probes


def sample_rows(batch, count, mask_key, seed, step):
    indices = np.full((len(batch["n_atoms"]), count, 2), -1, dtype=np.int32)
    mask = batch["node_mask"]
    if mask_key:
        if mask_key not in batch:
            raise ValueError(f"Missing task.hessian_mask_key field {mask_key!r}")
        mask = mask & np.asarray(batch[mask_key], dtype=bool).reshape(mask.shape)
    for i, nodes in _blocks(batch):
        rows = np.flatnonzero(np.repeat(mask[nodes], 3))
        selected = _rng(batch, i, seed, step, 1).permutation(rows)[:count]
        indices[i, :len(selected)] = np.stack(divmod(selected, 3), axis=-1)
    return indices


def _project(batch, hessian):
    """Use diagonal blocks only. Absent labels must not contaminate other frames."""
    probes = batch[PROBES]
    values = np.zeros_like(probes)
    for _, nodes in _blocks(batch):
        values[:, nodes] = np.einsum("aibj,kbj->kai", hessian[nodes, :, nodes, :], probes[:, nodes])
    return values


def _predictor(load_teacher, path, cfg, domain):
    import jax
    from .observables import physical, predict
    from ..models import enable_x64

    if load_teacher is None:
        from ..models import load_model as load_teacher
    model, params, calibration, metadata = load_teacher(path)
    topology = metadata.get("topology", {})
    spec = metadata.get("model", {})
    domains = spec.get("domains") or []
    teacher_id = 0
    if len(domains) > 1:
        if domain not in domains:
            raise ValueError(f"No matching domain {domain!r} in JAX teacher {domains}")
        teacher_id = domains.index(domain)
    if isinstance(topology.get(domain), dict):
        topology = topology[domain]
    representation = spec.get("representation", spec)
    data = cfg.get("data", {})
    cutoff = max(representation.get("cutoff") or getattr(model, "cutoff", 0),
                 representation.get("angular_cutoff") or 0) or topology.get("cutoff")
    if cutoff is not None and cutoff > data.get("cutoff", cutoff):
        raise ValueError("data.cutoff must cover the JAX teacher cutoff")
    if topology.get("max_neighbors") != data.get("max_neighbors"):
        raise ValueError("Teacher and student must share max_neighbors for online graph reuse")

    @partial(jax.jit, static_argnames=("outputs",))
    def infer(parameters, graph, outputs):
        return physical(predict(model, parameters, graph, outputs), graph, calibration)

    def labels(batch, outputs):
        graph = {k: v for k, v in batch.items() if k not in ("targets", "masks")}
        if spec.get("name") == "qeq" and graph["pbc"].any():
            raise ValueError("JAX QEq teacher requires nonperiodic frames")
        if spec.get("species") and spec.get("name") not in ("painn", "qeq"):
            unseen = set(graph["atomic_numbers"][graph["node_mask"]]) - set(spec["species"])
            if unseen:
                raise ValueError(f"Unknown JAX teacher species {sorted(unseen)}")
        graph["_domain"] = np.full_like(graph["_domain"], teacher_id)
        dtype = metadata.get("dtype", batch["positions"].dtype)
        for key in ("positions", "cell", "total_charge", PROBES):
            if key in graph:
                graph[key] = graph[key].astype(dtype, copy=False)
        with enable_x64(np.dtype(dtype) == np.dtype("float64")):
            result = jax.device_get(infer(params, graph, outputs))
        arrays = {}
        for key, value in result.items():
            values = np.asarray(value, dtype=batch["positions"].dtype)
            if not np.isfinite(values).all():
                raise FloatingPointError(f"Non-finite JAX teacher output {key}")
            arrays[key] = values
        return arrays

    return labels


@dataclass
class Distillation:
    targets: tuple
    identity: dict
    teacher: object = None

    def apply(self, batch, step, training=True):
        """Return a fresh host batch. Random choices replay by source ID and update."""
        active = [target for target in self.targets if training or not target.only_train]
        if not active:
            return batch
        batch = dict(batch, targets=dict(batch["targets"]), masks=dict(batch["masks"]))
        seed = self.identity["seed"]
        sequence = int(step) if training else 0
        if any(t.student == SAMPLED for t in active):
            batch[INDICES] = sample_rows(batch, self.identity["samples"], self.identity["mask_key"], seed, sequence)
        dynamic = any(t.dynamic for t in active)
        if dynamic or (self.teacher and any(t.source == PROJECTED for t in active)):
            batch[PROBES] = _probes(batch, self.identity["probes"], seed, sequence if dynamic else 0)
        if self.teacher:
            # Apply the same tangent vectors to both models. Sampled rows cost
            # O(samples * atoms) storage unless a full matrix is explicitly used.
            keys = {t.student for t in active}
            if HESSIAN in keys:
                keys.discard(SAMPLED)  # objectives.reference selects from the full matrix
            for key, values in self.teacher(batch, tuple(sorted(keys))).items():
                column = "teacher_" + (HESSIAN if key == SAMPLED else key)
                batch["targets"][column] = values
                batch["masks"][column] = batch["graph_mask"].copy()
        elif dynamic:
            source = "teacher_" + HESSIAN
            key = "teacher_" + PROJECTED
            if source in batch["targets"]:
                batch["targets"][key] = _project(batch, batch["targets"][source])
                batch["masks"][key] = batch["masks"][source].copy()
            else:
                batch["targets"][key] = np.zeros_like(batch[PROBES])
                batch["masks"][key] = np.zeros_like(batch["graph_mask"])
        return batch


def _generate(frames, plan, predict, batch_size, dtype):
    from dataclasses import replace
    from ..data import capacities, collate

    # Avoid carrying observed or cached (potentially dense Hessian) labels
    # through teacher inference, even if the source dataset contains them.
    buckets = capacities(frames, batch_size, [])
    keys = tuple(sorted({t.source for t in plan.targets}))
    for start in range(0, len(frames), batch_size):
        group = frames[start:start + batch_size]
        batch = collate([replace(f, targets={}, probes=None) for f in group], buckets, dtype)
        if PROJECTED in keys:
            batch[PROBES] = _probes(batch, plan.identity["probes"], plan.identity["seed"], 0)
        predictions = predict(batch, keys)
        for i, nodes in _blocks(batch):
            frame = group[i]
            for key, values in predictions.items():
                if key == HESSIAN:
                    value = values[nodes, :, nodes, :]
                elif key == PROJECTED:
                    value = values[:, nodes]
                    frame.probes = batch[PROBES][:, nodes].copy()
                elif key in ATOM_SHAPES:
                    value = values[nodes]
                else:
                    value = values[i]
                frame.targets["teacher_" + key] = value.copy()


def _geometry(frame):
    """Bind each label to the exact atomic ordering and coordinates of its source."""
    import hashlib

    digest = hashlib.sha256()
    for value, dtype in ((frame.numbers, "<i4"), (frame.positions, "<f8"),
                         (frame.cell, "<f8"), (frame.pbc, "?"), (frame.total_charge, "<f8")):
        digest.update(np.asarray(value, dtype=dtype).tobytes())
    return digest.hexdigest()


def _read_sqlite(path, frames, columns, split):
    from ..data.datasets import sqlite_frames

    ids = range(len(frames)) if split else [f.index for f in frames]
    rows = sqlite_frames(path, list(ids))
    for frame, row in zip(frames, rows, strict=True):
        if not (np.array_equal(frame.numbers, row.numbers) and np.array_equal(frame.pbc, row.pbc)
                and np.allclose(frame.positions, row.positions, atol=1e-6, rtol=1e-6)
                and np.allclose(frame.cell, row.cell, atol=1e-6, rtol=1e-6)):
            raise ValueError(f"Teacher SQLite geometry mismatch at frame {frame.index} in {path}")
        for column in columns:
            if column in row.targets:
                frame.targets[column] = row.targets[column]
            else:
                frame.targets.pop(column, None)
        if "teacher_" + PROJECTED in columns:
            frame.probes = row.probes


def _read_npz(path, columns, expected):
    """Read indexed teacher labels and their numerical generation settings.

    Flat atom axes allow ragged structures without pickled object arrays.
    A full Hessian stores only its per-frame blocks, concatenated in C order.
    """
    policy = {}
    with np.load(path, allow_pickle=False) as archive:
        if expected is not None:
            saved = json.loads(str(archive["metadata"])) if "metadata" in archive else None
            if isinstance(saved, dict):
                for key in ("periodic_packing", "jax_default_matmul_precision"):
                    if key in saved:
                        policy[key] = saved.pop(key)
            if saved != expected:
                raise ValueError(f"Stale teacher metadata in {path}. Use task.distill.overwrite=true to regenerate.")
        counts = np.asarray(archive["n_atoms"])
        ids = archive.get("frame_index", np.arange(len(counts)))
        if (counts.ndim != 1 or counts.size == 0 or counts.dtype.kind not in "iu" or np.any(counts <= 0)
                or ids.shape != counts.shape or ids.dtype.kind not in "iu"
                or np.any(ids < 0) or len(np.unique(ids)) != len(ids)):
            raise ValueError(f"Invalid n_atoms or frame_index in {path}")
        geometry = archive.get("geometry", np.full(len(ids), ""))
        if geometry.shape != counts.shape:
            raise ValueError(f"Invalid geometry digest in {path}")
        records = [(int(n), str(g), {}) for n, g in zip(counts, geometry)]
        atoms = np.cumsum(counts, dtype=np.int64)
        sizes = np.cumsum((3 * counts.astype(np.int64))**2)
        for column in columns:
            key = column.removeprefix("teacher_")
            if column not in archive:
                raise ValueError(f"Missing {column} in {path}")
            array = archive[column]
            if key == HESSIAN:
                blocks = np.split(array.reshape(int(sizes[-1])), sizes[:-1])
                values = [block.reshape(n, 3, n, 3) for block, n in zip(blocks, counts)]
            elif key in (PROJECTED, PROBES):
                values = np.split(array.reshape(-1, int(atoms[-1]), 3), atoms[:-1], axis=1)
            elif key in ATOM_SHAPES:
                tail = ATOM_SHAPES[key]
                values = np.split(array.reshape(int(atoms[-1]), *tail), atoms[:-1])
            else:
                tail = GRAPH_SHAPES[key]
                values = array.reshape(len(ids), *tail)
            for (_, _, labels), value in zip(records, values, strict=True):
                labels[column] = value
    return dict(zip(map(int, ids), records)), policy


def _write_npz(path, rows, columns, metadata, *, replace):
    ids = sorted(rows)
    records = [rows[i] for i in ids]
    arrays = dict(metadata=json.dumps(metadata, sort_keys=True), frame_index=ids,
                  n_atoms=[n for n, _, _ in records], geometry=[g for _, g, _ in records])
    for column in columns:
        values = [labels[column] for _, _, labels in records]
        key = column.removeprefix("teacher_")
        if key == HESSIAN:
            arrays[column] = np.concatenate([a.reshape(-1) for a in values])
        elif key in (PROJECTED, PROBES):
            arrays[column] = np.concatenate(values, axis=1)
        elif key in ATOM_SHAPES:
            arrays[column] = np.concatenate(values)
        else:
            arrays[column] = np.stack(values)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temp = Path(stream.name)
        try:
            np.savez(stream, **arrays)
            stream.flush()
            if replace:
                os.replace(temp, path)
            else:
                os.link(temp, path)
        finally:
            temp.unlink(missing_ok=True)


def _offline(path, frames, plan, generate, options, *, split, resuming=False):
    columns = sorted({target.column for target in plan.targets})
    if path.suffix == ".sqlite":
        if generate:
            raise ValueError("JAX teacher generation requires an .npz destination. SQLite labels are read-only.")
        _read_sqlite(path, frames, columns, split)
        return
    if path.suffix != ".npz":
        raise ValueError("task.distill.teacher_labels_path must use .npz or .sqlite")
    if "teacher_" + PROJECTED in columns:
        columns.append(PROBES)
    metadata = {key: plan.identity[key] for key in ("teacher_sha256", "dtype", "domain", "topology")
                if key in plan.identity}
    metadata.update(format=_SCHEMA, columns=columns)
    if PROBES in columns:
        metadata.update(seed=plan.identity["seed"], probes=plan.identity["probes"])
    replace = bool(generate and options.get("overwrite"))
    rows = {}
    policy = {}
    if generate:
        import jax

        # Inference uses the teacher's dtype, which may differ from the student's.
        policy["jax_default_matmul_precision"] = jax.config.jax_default_matmul_precision
        if metadata["dtype"] == "float32":
            policy["periodic_packing"] = PERIODIC_PACKING_VERSION
    if path.exists() and not replace:
        rows, previous = _read_npz(path, columns, metadata if generate else None)
        packing_changed = previous.get("periodic_packing") != policy.get("periodic_packing")
        periodic = packing_changed and any(f.pbc.any() for f in frames)
        changes = ["FP32 periodic packing"] if periodic else []
        if previous.get("jax_default_matmul_precision") != policy.get("jax_default_matmul_precision"):
            changes.append("jax_default_matmul_precision")
        # A resumed checkpoint pins a complete teacher file by hash. Never
        # append new rows across policies. Training reports matmul changes once.
        if changes and (not resuming or any(f.index not in rows for f in frames)):
            raise ValueError(
                f"Stale teacher metadata in {path} because {' and '.join(changes)} changed. "
                "Use task.distill.overwrite=true to regenerate."
            )
        if periodic:
            warnings.warn("Resuming with cached teacher labels from a different FP32 periodic "
                          f"packing policy in {path}.", RuntimeWarning, stacklevel=2)
        # Appending isolated frames must preserve the policy of existing rows.
        if packing_changed:
            policy = previous
    elif not generate:
        raise FileNotFoundError(path)
    metadata.update(policy)

    missing = {}
    for frame in frames:
        if frame.index in rows:
            count, digest, labels = rows[frame.index]
            if count != len(frame.numbers) or (digest and digest != _geometry(frame)):
                raise ValueError(f"Teacher NPZ geometry mismatch at frame {frame.index} in {path}")
            for key, value in labels.items():
                if key == PROBES:
                    frame.probes = value
                else:
                    frame.targets[key] = value
        else:
            missing.setdefault(frame.index, []).append(frame)
    if missing:
        if not generate or (rows and not options.get("resume")):
            raise ValueError(f"Missing teacher frame {next(iter(missing))} in {path}. "
                             "Generate with task.distill.resume=true to append missing frames.")
        generate([group[0] for group in missing.values()])
        for frame_id, group in missing.items():
            first = group[0]
            labels = {k: first.probes if k == PROBES else first.targets[k] for k in columns}
            digest = _geometry(first)
            for frame in group[1:]:
                if _geometry(frame) != digest:
                    raise ValueError(f"Conflicting geometry for repeated teacher frame {frame_id}")
                frame.targets.update({k: v for k, v in labels.items() if k != PROBES})
                if PROBES in labels:
                    frame.probes = labels[PROBES]
            rows[frame_id] = len(first.numbers), digest, labels
        _write_npz(path, rows, columns, metadata, replace=replace or bool(options.get("resume")))


def _paths(cfg, frames, options, domain):
    path = Path(options.get("teacher_labels_path") or "distill_dataset").expanduser()
    if not path.is_absolute():
        path = Path(cfg.get("run_path") or ".") / path
    split = options.get("label_scope") == "split" or bool(cfg.get("data", {}).get("train_path"))
    if domain is not None:
        if path.suffix in (".npz", ".sqlite") or Path(domain).name != domain or domain in (".", ".."):
            raise ValueError("Multidomain teacher labels require a directory and safe domain names")
        path /= domain
    if split:
        if path.suffix in (".npz", ".sqlite"):
            raise ValueError("Split teacher_labels_path must be a directory")
        for subset, group in frames.items():
            if group:
                name = "val" if subset == "validation" else subset
                yield path / f"{name}.npz", group, True
    else:
        if path.suffix not in (".npz", ".sqlite"):
            path /= "dataset.npz"
        yield path, [frame for group in frames.values() for frame in group], False


def prepare(cfg, frames, *, load_teacher=None, domain=None):
    """Prepare per-domain labels and a batch hook before student initialization."""
    validate(cfg)
    targets, teacher, mode = _specs(cfg)
    if not targets:
        return None
    task = cfg["task"]
    options = task.get("distill") or {}
    identity = dict(mode=mode, targets=[vars(t) for t in targets], seed=int(cfg.get("seed", 3407)),
                    probes=dict(task.get("projected_hessian") or {}),
                    samples=task.get("hessian_num_samples", 4), mask_key=task.get("hessian_mask_key"))
    plan = Distillation(targets, identity)
    if domain is not None:
        identity["domain"] = domain
    if teacher:
        from ..checkpoint import resolve
        identity["teacher_sha256"] = file_fingerprint(resolve(teacher))[0]["sha256"]
        identity["dtype"] = cfg.get("jax", {}).get("dtype", "float32")
        identity["topology"] = {key: cfg.get("data", {}).get(key) for key in ("cutoff", "max_neighbors")}
    if mode == "online":
        plan.teacher = _predictor(load_teacher, teacher, cfg, domain)
        return plan

    active = {k: v for k, v in frames.items() if k == "train" or any(not t.only_train for t in targets)}
    if teacher or options.get("teacher_labels_path"):
        predictor = None

        def generate(group):
            nonlocal predictor
            if predictor is None:
                predictor = _predictor(load_teacher, teacher, cfg, domain)
            _generate(group, plan, predictor, options.get("batch_size") or 1, identity["dtype"])

        identity["files"] = []
        for path, group, split in _paths(cfg, active, options, domain):
            if not group:
                continue
            if not teacher and path.suffix == ".npz" and not path.exists() and path.with_suffix(".sqlite").exists():
                path = path.with_suffix(".sqlite")
            if teacher and path.resolve() == resolve(teacher).resolve():
                raise ValueError("Teacher labels must not overwrite the teacher checkpoint")
            if any(frame.index < 0 for frame in group):
                raise ValueError("Offline JAX label files require nonnegative source frame indices")
            _offline(path, group, plan, generate if teacher else None, options, split=split,
                     resuming=bool(cfg.get("jax", {}).get("resume")))
            identity["files"].append(file_fingerprint(path)[0]["sha256"])

    for target in targets:
        if not any(target.column in frame.targets for frame in frames["train"]):
            raise ValueError(f"Missing {target.column} in training data. Provide labels or teacher_model_path.")
        if target.source == PROJECTED:
            for group in active.values():
                for frame in group:
                    if target.column in frame.targets:
                        count = identity["probes"].get("num_probes", 4)
                        if (frame.probes is None or frame.probes.shape != (count, len(frame.numbers), 3)
                                or not np.isfinite(frame.probes).all()
                                or frame.probes.shape != frame.targets[target.column].shape):
                            raise ValueError(f"{target.column} requires {count} matching {PROBES}")
    return plan
