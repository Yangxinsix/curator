"""Physical distillation labels and deterministic Hessian probes on real host batches."""

from types import SimpleNamespace

import numpy as np
import pytest

jax = pytest.importorskip("jax")
pytest.importorskip("optax")

from ase import Atoms
from curator.backends.jax.tasks import distill
from curator.backends.jax.data import Frame, capacities, collate
from curator.backends.jax.tasks.distill import HESSIAN, INDICES, PROBES, PROJECTED, SAMPLED


class _Harmonic:
    cutoff = 2.

    @staticmethod
    def energy(k, batch, positions):
        atomic = (k / 2) * (positions ** 2).sum(axis=1) * batch["node_mask"]
        return jax.ops.segment_sum(atomic, batch["_image_index"], num_segments=len(batch["graph_mask"]))


def _teacher(_path):
    return _Harmonic(), 2., SimpleNamespace(shift=.25, scale=1.5), {}


def _frames():
    frames = []
    for i, n in enumerate((2, 1)):
        atoms = Atoms("H" * n, positions=np.arange(n * 3).reshape(n, 3) / 5 + .1, cell=[5] * 3)
        frames.append(Frame.from_atoms(atoms, cutoff=2., index=10 - i))
    return {"train": frames}


def _batch(frames):
    train = frames["train"]
    return collate(train, capacities(train, len(train), []), "float32")


def _config(tmp_path, mode="offline", *properties):
    path = tmp_path / "teacher.npz"
    if not path.exists():
        path.write_bytes(b"synthetic")
    outputs = {}
    for name in properties or ("energy", "forces"):
        student = PROJECTED if name == "dynamic" else name
        source = HESSIAN if name in ("dynamic", SAMPLED) else name
        outputs[student + "_distill"] = dict(student_property=student, teacher_property="teacher_" + source,
                                              teacher_output_property=source)
    settings = dict(mode=mode, teacher_model_path=str(path), batch_size=2)
    return dict(run_path=str(tmp_path), data=dict(cutoff=2.), seed=17,
                task=dict(outputs=outputs, distill=settings, projected_hessian=dict(num_probes=2)))


def test_calibrated_offline_online_and_cache(tmp_path):
    frames = _frames()
    original = _batch(frames)
    online = distill.prepare(_config(tmp_path, "online"), frames, load_teacher=_teacher)
    predicted = online.apply(original, step=0)
    assert online.apply(original, step=1, training=False) is original
    assert "teacher_energy" not in original["targets"]
    cfg = _config(tmp_path)
    offline = distill.prepare(cfg, frames, load_teacher=_teacher)
    labeled = offline.apply(_batch(frames), step=1)
    for key in ("teacher_energy", "teacher_forces"):
        np.testing.assert_array_equal(predicted["targets"][key], labeled["targets"][key])
        np.testing.assert_array_equal(predicted["masks"][key], [True, True, False])
    xyz = original["positions"]
    np.testing.assert_allclose(labeled["targets"]["teacher_forces"], -3 * xyz, atol=1e-6)
    energies = [1.5 * np.sum(f.positions ** 2) + .25 * len(f.numbers) for f in frames["train"]]
    np.testing.assert_allclose(labeled["targets"]["teacher_energy"], energies + [0.], atol=1e-6)

    restored = _frames()
    restored["train"].reverse()
    reused = distill.prepare(cfg, restored, load_teacher=lambda _: pytest.fail("unexpected teacher call"))
    assert reused.identity == offline.identity
    np.testing.assert_allclose(restored["train"][0].targets["teacher_energy"], energies[1])
    restored["train"][0].positions += .1
    with pytest.raises(ValueError, match="geometry mismatch"):
        distill.prepare(cfg, restored)
    (tmp_path / "teacher.npz").write_bytes(b"different teacher")
    with pytest.raises(ValueError, match="Stale teacher metadata"):
        distill.prepare(cfg, _frames())


@pytest.mark.parametrize("mode", ["online", "offline"])
@pytest.mark.parametrize("kind", [PROJECTED, "dynamic"])
def test_projected_products_match_harmonic_hessian(tmp_path, mode, kind):
    frames = _frames()
    cfg = _config(tmp_path, mode, kind)
    plan = distill.prepare(cfg, frames, load_teacher=_teacher)
    batch = _batch(frames)
    first = plan.apply(batch, step=7)
    again = plan.apply(batch, step=7)
    second = plan.apply(batch, step=8)
    assert first[PROBES].shape == (2, 5, 3)
    assert not first[PROBES][:, 3:].any()
    np.testing.assert_array_equal(first[PROBES], again[PROBES])
    assert np.array_equal(first[PROBES], second[PROBES]) == (kind == PROJECTED)
    for nodes in [slice(0, 2), slice(2, 3)]:
        np.testing.assert_allclose(np.linalg.norm(first[PROBES][:, nodes], axis=(1, 2)), 1., atol=1e-6)
    np.testing.assert_allclose(first["targets"]["teacher_" + PROJECTED], 3 * first[PROBES], atol=1e-6)
    if mode == "offline":
        restored = _frames()
        cfg["task"]["distill"] = {"teacher_labels_path": "distill_dataset/dataset.npz"}
        plan = distill.prepare(cfg, restored)
        np.testing.assert_array_equal(first[PROBES], plan.apply(_batch(restored), step=7)[PROBES])


def test_embedded_sampled_hessian_and_dynamic_partial_labels(tmp_path):
    frames = _frames()
    frames["train"][0].targets["teacher_" + HESSIAN] = np.eye(6).reshape(2, 3, 2, 3)
    cfg = _config(tmp_path, "offline", SAMPLED, "dynamic")
    del cfg["task"]["distill"]
    plan = distill.prepare(cfg, frames)
    batch = plan.apply(_batch(frames), step=6)
    indices = batch[INDICES]
    assert indices.shape == (3, 4, 2)
    assert len(np.unique(indices[0], axis=0)) == 4
    np.testing.assert_array_equal(indices[1, -1], [-1, -1])
    assert (indices[2] == -1).all()
    key = "teacher_" + PROJECTED
    np.testing.assert_array_equal(batch["masks"][key], [True, False, False])
    np.testing.assert_allclose(batch["targets"][key][:, :2], batch[PROBES][:, :2])
    assert not batch["targets"][key][:, 2:].any()


def test_resume_missing_rows_and_validate_provenance(tmp_path):
    cfg = _config(tmp_path)
    frames = _frames()
    distill.prepare(cfg, {"train": frames["train"][:1]}, load_teacher=_teacher)
    with pytest.raises(ValueError, match="Missing teacher frame"):
        distill.prepare(cfg, frames, load_teacher=_teacher)
    cfg["task"]["distill"]["resume"] = True
    distill.prepare(cfg, frames, load_teacher=_teacher)
    distill.prepare(cfg, _frames(), load_teacher=lambda _: pytest.fail("unexpected teacher call"))
    cfg["data"]["cutoff"] = 1.
    cfg["task"]["distill"]["mode"] = "online"
    with pytest.raises(ValueError, match="cutoff"):
        distill.prepare(cfg, frames, load_teacher=_teacher)
    cfg["task"]["distill"]["teacher_model_path"] = "torch.ckpt"
    with pytest.raises(ValueError, match="Torch"):
        distill.prepare(cfg, frames)
    del cfg["task"]["distill"]
    with pytest.raises(ValueError, match="Missing teacher_energy"):
        distill.prepare(cfg, _frames())


def test_real_painn_checkpoint_no_external_loader(tmp_path):
    from curator.backends.jax.models import save_weights
    from curator.backends.jax.models.painn import PaiNN
    from curator.backends.jax.tasks.calibration import Calibration

    model = PaiNN(num_features=4, num_interactions=1, num_basis=3, cutoff=2.)
    params = model.initialize(23, "float32")
    calibration = Calibration(shift=1., scale=2.)
    save_weights(tmp_path / "teacher.npz", model, params, calibration, "float32")
    frames = _frames()
    plan = distill.prepare(_config(tmp_path, "online"), frames)
    batch = _batch(frames)
    result = plan.apply(batch, 0)
    e, f = model.predict(params, jax.device_put(batch))
    np.testing.assert_allclose(result["targets"]["teacher_energy"], 2 * e + batch["n_atoms"], atol=1e-5)
    np.testing.assert_allclose(result["targets"]["teacher_forces"], 2 * f, atol=1e-5)


def test_online_sampled_products_match_dense_on_shared_graph(tmp_path):
    from curator.backends.jax.tasks.objectives import Target, reference

    frames = _frames()
    cfg = _config(tmp_path, "online", SAMPLED, "dynamic", "energy")
    cfg["task"]["outputs"]["energy_distill"]["only_train"] = False
    online = distill.prepare(cfg, frames, load_teacher=_teacher)
    batch = _batch(frames)
    train = online.apply(batch, step=5)
    key = "teacher_" + HESSIAN
    assert train["targets"][key].shape == (4, 5, 3)
    val = online.apply(batch, step=5, training=False)
    assert "teacher_energy" in val["targets"]
    assert key not in val["targets"]

    cfg["task"]["distill"]["mode"] = "offline"
    dense = distill.prepare(cfg, frames, load_teacher=_teacher).apply(_batch(frames), step=5)
    assert dense["targets"][key].shape == (5, 3, 5, 3)
    target = Target("samples", prediction=SAMPLED, label=key)
    expected = reference(jax.device_put(dense), target)
    np.testing.assert_allclose(train["targets"][key], expected)
    np.testing.assert_allclose(train["targets"]["teacher_" + PROJECTED],
                               dense["targets"]["teacher_" + PROJECTED], atol=1e-6)


def test_sqlite_source_geometry_and_id_alignment(tmp_path):
    import sqlite3

    frames = _frames()
    path = tmp_path / "old_teacher.sqlite"
    with sqlite3.connect(path) as conn:
        conn.execute("CREATE TABLE info(key TEXT, value TEXT)")
        conn.execute("INSERT INTO info VALUES ('schema.version', '2')")
        conn.execute("CREATE TABLE data(id INTEGER PRIMARY KEY, atomic_numbers BLOB, positions BLOB, "
                     "cell BLOB, pbc BLOB, teacher_energy REAL, teacher_forces BLOB)")
        for i, frame in enumerate(frames["train"]):
            frame.index = i
            conn.execute("INSERT INTO data VALUES (?,?,?,?,?,?,?)", (
                i, frame.numbers.astype("<i4").tobytes(), frame.positions.astype("<f4").tobytes(),
                frame.cell.astype("<f4").tobytes(), frame.pbc.tobytes(), 7 + i,
                (-frame.positions).astype("<f4").tobytes(),
            ))
    cfg = _config(tmp_path)
    cfg["task"]["distill"] = {"teacher_labels_path": str(path)}
    frames["train"].reverse()
    distill.prepare(cfg, frames)
    for frame in frames["train"]:
        assert frame.targets["teacher_energy"] == 7 + frame.index
        np.testing.assert_allclose(frame.targets["teacher_forces"], -frame.positions)
    frames["train"][1].positions[0, 0] += .1
    with pytest.raises(ValueError, match="geometry mismatch"):
        distill.prepare(cfg, frames)


def test_separate_domain_splits_and_checkpoint_protection(tmp_path):
    frames = _frames()
    frames["validation"] = _frames()["train"]
    cfg = _config(tmp_path)
    cfg["task"]["outputs"]["energy_distill"]["only_train"] = False
    settings = cfg["task"]["distill"]
    settings["label_scope"] = "split"
    distill.prepare(cfg, frames, load_teacher=_teacher, domain="replay")
    for name in ("train", "val"):
        assert (tmp_path / "distill_dataset" / "replay" / f"{name}.npz").is_file()
    settings.update(label_scope="dataset", teacher_labels_path=settings["teacher_model_path"], overwrite=True)
    with pytest.raises(ValueError, match="must not overwrite"):
        distill.prepare(cfg, _frames(), load_teacher=_teacher)
    assert (tmp_path / "teacher.npz").read_bytes() == b"synthetic"


def test_fp32_periodic_cache_versions_and_fixed_labels(tmp_path):
    import json

    def periodic():
        frames = _frames()
        frames["train"][0].pbc[0] = True
        return frames

    cfg = _config(tmp_path)
    path = tmp_path / "distill_dataset" / "dataset.npz"
    distill.prepare(cfg, periodic(), load_teacher=_teacher)
    with np.load(path, allow_pickle=False) as archive:
        saved = dict(archive)
    metadata = json.loads(str(saved["metadata"]))
    assert metadata.pop("periodic_packing") == 2
    # Legacy archives already contained the same exact source geometry digest.
    saved["metadata"] = json.dumps(metadata)
    np.savez(path, **saved)
    original = path.read_bytes()

    def no_teacher(_):
        pytest.fail("unexpected regeneration")

    with pytest.raises(ValueError, match="FP32 periodic packing changed.*overwrite"):
        distill.prepare(cfg, periodic(), load_teacher=no_teacher)

    fixed = _config(tmp_path)
    fixed["task"]["distill"] = {"teacher_labels_path": str(path)}
    frames = periodic()
    distill.prepare(fixed, frames, load_teacher=no_teacher)
    first = frames["train"][0]
    assert first.targets["teacher_energy"] == saved["teacher_energy"][saved["frame_index"] == first.index].item()

    cfg["jax"] = {"resume": "last.npz"}
    with pytest.warns(RuntimeWarning, match="cached teacher labels"):
        distill.prepare(cfg, periodic(), load_teacher=no_teacher)
    # An old run can keep its hash-pinned file, but cannot generate mixed rows.
    cfg["task"]["distill"]["resume"] = True
    missing = periodic()
    missing["train"][0].index = 25
    with pytest.raises(ValueError, match="FP32 periodic packing changed"):
        distill.prepare(cfg, missing, load_teacher=no_teacher)
    assert path.read_bytes() == original

    fresh = _config(tmp_path)
    fresh["task"]["distill"]["overwrite"] = True
    distill.prepare(fresh, periodic(), load_teacher=_teacher)
    distill.prepare(_config(tmp_path), periodic(), load_teacher=no_teacher)


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_isolated_legacy_teacher_cache_remains_usable(tmp_path, dtype):
    import json

    cfg = dict(_config(tmp_path), jax={"dtype": dtype})
    distill.prepare(cfg, _frames(), load_teacher=_teacher)
    path = tmp_path / "distill_dataset" / "dataset.npz"
    with np.load(path, allow_pickle=False) as archive:
        saved = dict(archive)
    metadata = json.loads(str(saved["metadata"]))
    assert metadata.pop("periodic_packing", None) == (2 if dtype == "float32" else None)
    saved["metadata"] = json.dumps(metadata)
    np.savez(path, **saved)
    distill.prepare(cfg, _frames(), load_teacher=lambda _: pytest.fail("unexpected teacher call"))


def test_teacher_matmul_precision_reuses_complete_resume_but_prevents_mixed_rows(tmp_path):
    import json
    import warnings

    key = "jax_default_matmul_precision"
    cfg = _config(tmp_path)
    path = tmp_path / "distill_dataset" / "dataset.npz"

    def no_teacher(_):
        pytest.fail("unexpected regeneration")

    with jax.default_matmul_precision(None):
        distill.prepare(cfg, _frames(), load_teacher=_teacher)
        with np.load(path, allow_pickle=False) as archive:
            saved = dict(archive)
        metadata = json.loads(str(saved["metadata"]))
        assert metadata.pop(key) is None
        saved["metadata"] = json.dumps(metadata)
        np.savez(path, **saved)
        distill.prepare(cfg, _frames(), load_teacher=no_teacher)

    original = path.read_bytes()
    with jax.default_matmul_precision("highest"):
        with pytest.raises(ValueError, match=f"{key} changed.*overwrite"):
            distill.prepare(cfg, _frames(), load_teacher=no_teacher)
        fixed = _config(tmp_path)
        fixed["task"]["distill"] = {"teacher_labels_path": str(path)}
        distill.prepare(fixed, _frames(), load_teacher=no_teacher)

        resume = dict(cfg, jax={"resume": "last.npz"})
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            distill.prepare(resume, _frames(), load_teacher=no_teacher)
        extra = _frames()
        extra["train"][0].index = 25
        resume["task"]["distill"]["resume"] = True
        with pytest.raises(ValueError, match=f"{key} changed"):
            distill.prepare(resume, extra, load_teacher=no_teacher)
        assert path.read_bytes() == original

        fresh = _config(tmp_path)
        fresh["task"]["distill"]["overwrite"] = True
        distill.prepare(fresh, _frames(), load_teacher=_teacher)
        with np.load(path, allow_pickle=False) as archive:
            assert json.loads(str(archive["metadata"]))[key] == "highest"
    with jax.default_matmul_precision(None), pytest.raises(ValueError, match=f"{key} changed"):
        distill.prepare(_config(tmp_path), _frames(), load_teacher=no_teacher)


class _Bond:
    cutoff = 2.

    @staticmethod
    def energy(params, batch, positions):
        from curator.backends.jax.ops import edge_vectors

        i, _, vectors = edge_vectors(batch, positions)
        # Around equilibrium even casting an already wrapped FP32 position
        # back to FP64 changes a small but representable force.
        residual = abs(vectors[:, 0]) - .81
        edges = .25 * residual ** 2 * batch["edge_mask"]
        return jax.ops.segment_sum(edges, batch["_image_index"][i], len(batch["n_atoms"]))


def _periodic_pairs():
    frames = []
    for index, distance in enumerate((.810000017, .95)):
        x = [.42 + 10000 * 3.7, .42 + distance - 9999 * 3.7]
        atoms = Atoms("HH", positions=[[r, 0., 0.] for r in x], cell=[3.7, 10., 10.], pbc=True)
        frames.append(Frame.from_atoms(atoms, 2., index=index))
    return frames


def _bond_teacher(dtype):
    from curator.backends.jax.tasks.calibration import Calibration

    return lambda _: (_Bond(), {}, Calibration(), {"dtype": dtype})


@pytest.mark.parametrize("student, teacher", [("float32", "float64"), ("float64", "float32")])
def test_mixed_teacher_geometry_preserves_order_padding_and_probe_dtype(tmp_path, monkeypatch, student, teacher):
    import json
    import curator.native
    from curator.backends.jax.train.pipeline import Stream
    from curator.backends.jax.tasks.objectives import from_config
    from curator.core.batching import Bucket

    def config(mode):
        cfg = _config(tmp_path, mode, "energy", "forces", PROJECTED)
        cfg["jax"] = {"dtype": student}
        return cfg

    online, offline = _periodic_pairs(), _periodic_pairs()
    monkeypatch.setattr(curator.native, "neighbor_pairs", lambda *a, **kw: pytest.fail("rebuilt topology"))
    buckets = [Bucket(4, 8, 12)]
    group = online[::-1]
    original = collate(group, buckets, student)
    cfg = config("online")
    plan = distill.prepare(cfg, {"train": online}, load_teacher=_bond_teacher(teacher))
    graph = plan._teacher_batch(original, group, True)
    expected = collate(group, buckets, teacher)
    for key in ("positions", "cell", "_cell_shift", "total_charge"):
        np.testing.assert_array_equal(graph[key], expected[key])
        assert graph[key].dtype == expected[key].dtype
    for key in ("_edge_index", "_image_index", "frame_index", "graph_mask", "node_mask", "edge_mask"):
        assert graph[key] is original[key]

    stream = Stream(SimpleNamespace(train=online), buckets, student, 2, None, {}, plan, 2, None)
    targets, _ = from_config(cfg)
    actual = stream.batch([1, 0], targets, 3)
    direct = plan.apply(original, 3)
    distill.prepare(config("offline"), {"train": offline}, load_teacher=_bond_teacher(teacher))
    cached = collate(offline[::-1], buckets, student)
    for key in ("positions", "cell", "_cell_shift", "total_charge"):
        np.testing.assert_array_equal(actual[key], original[key])
    for key in ("teacher_energy", "teacher_forces", "teacher_" + PROJECTED):
        assert actual["targets"][key].dtype == np.dtype(student)
        np.testing.assert_array_equal(actual["masks"][key], [True, True, False, False])
        for other in (direct, cached):
            np.testing.assert_allclose(actual["targets"][key], other["targets"][key], atol=0., rtol=1.e-6)
            np.testing.assert_array_equal(actual[PROBES], other[PROBES])
    assert actual[PROBES].dtype == np.dtype(student)
    force = actual["targets"]["teacher_forces"][2, 0]
    if teacher == "float32":
        assert force == 0.
    else:
        assert force == pytest.approx(1.7e-8, abs=2.e-11)

    path = tmp_path / "distill_dataset" / "dataset.npz"
    with np.load(path, allow_pickle=False) as archive:
        metadata = json.loads(str(archive["metadata"]))
    assert metadata["dtype"] == student and metadata["teacher_dtype"] == teacher
    assert metadata.get("periodic_packing") == (2 if teacher == "float32" else None)
    distill.prepare(config("offline"), {"train": offline}, load_teacher=lambda _: pytest.fail("cache miss"))


def test_legacy_mixed_teacher_geometry_is_not_silently_reused(tmp_path):
    import json
    from curator.backends.jax import checkpoint

    cfg = dict(_config(tmp_path), jax={"dtype": "float64"})
    path = tmp_path / "distill_dataset" / "dataset.npz"
    # The real teacher's metadata suffices for an old cache hit. No parameters
    # are needed to reject stale labels or retain a hash-pinned resumed file.
    header = dict(format=checkpoint.FORMAT, dtype="float32", calibration={"version": 1})
    np.savez(tmp_path / "teacher.npz", metadata=json.dumps(header))
    distill.prepare(cfg, {"train": _periodic_pairs()}, load_teacher=_bond_teacher("float32"))
    with np.load(path, allow_pickle=False) as archive:
        saved = dict(archive)
    metadata = json.loads(str(saved["metadata"]))
    metadata.pop("teacher_dtype")
    metadata.pop("periodic_packing")
    saved["metadata"] = json.dumps(metadata)
    saved["teacher_energy"][:] = [2., 3.]
    np.savez(path, **saved)
    original = path.read_bytes()
    with pytest.raises(ValueError, match="teacher geometry precision.*overwrite"):
        distill.prepare(cfg, {"train": _periodic_pairs()})
    cfg["jax"]["resume"] = "last.npz"
    frames = _periodic_pairs()
    with pytest.warns(RuntimeWarning, match="cached teacher labels"):
        distill.prepare(cfg, {"train": frames})
    assert frames[0].targets["teacher_energy"] == 2.
    frames[0].index = 25
    cfg["task"]["distill"]["resume"] = True
    with pytest.raises(ValueError, match="teacher geometry precision"):
        distill.prepare(cfg, {"train": frames})

    cfg["task"]["distill"] = {"teacher_labels_path": str(path)}
    fixed = _periodic_pairs()
    distill.prepare(cfg, {"train": fixed})
    assert fixed[1].targets["teacher_energy"] == 3.
    assert path.read_bytes() == original


def test_teacher_reuses_equal_precision_batch_and_checks_fp32_edges(tmp_path):
    frames = _periodic_pairs()
    online = _config(tmp_path, "online")
    teacher = _bond_teacher("float32")
    plan = distill.prepare(online, {"train": frames}, load_teacher=teacher)
    original = collate(frames, capacities(frames, 2, []), "float32")
    assert plan._teacher_batch(original, frames, True) is original

    atoms = Atoms("HH", positions=[[1.e8, 0., 0.], [1.e8 + .8, 0., 0.]])
    frames = [Frame.from_atoms(atoms, 2., index=0)]
    batch = collate(frames, capacities(frames, 1, []), "float64")
    for mode in ("offline", "online"):
        cfg = dict(_config(tmp_path, mode), jax={"dtype": "float64"})
        with pytest.raises(ValueError, match="Cannot resolve edge vectors in FP32"):
            plan = distill.prepare(cfg, {"train": frames}, load_teacher=teacher)
            plan.apply(batch, step=0)


def test_mixed_online_resume_reports_teacher_geometry_once(tmp_path):
    import warnings
    from curator.backends.jax.train.engine import _record_precision

    frames = _periodic_pairs()
    cfg = dict(_config(tmp_path, "online"), jax={"dtype": "float64"})
    teacher = distill.prepare(cfg, {"train": frames}, load_teacher=_bond_teacher("float32"))
    streams = {"replay": SimpleNamespace(teacher=teacher)}
    domains = {"replay": SimpleNamespace(train=frames, validation=[])}
    progress = {}
    with pytest.warns(RuntimeWarning, match="mixed-precision geometry") as notices:
        _record_precision(progress, domains, "float64", resuming=True, streams=streams)
    assert len(notices) == 1
    assert progress["teacher_geometry"] == {"replay": "float32"}
    assert progress["periodic_packing"] == 2
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _record_precision(progress, domains, "float64", resuming=True, streams=streams)


@pytest.mark.parametrize("replace", [False, True])
def test_teacher_cache_closes_writer_before_publication(tmp_path, monkeypatch, replace):
    path = tmp_path / "cache.npz"
    rows = {2: (1, "frame", {"teacher_energy": np.array(3.)})}
    action = "replace" if replace else "link"
    publish = getattr(distill.os, action)
    save = np.savez
    streams = []

    def record(stream, **arrays):
        streams.append(stream)
        save(stream, **arrays)

    def check_closed(source, target):
        assert streams[-1].closed
        publish(source, target)

    monkeypatch.setattr(np, "savez", record)
    monkeypatch.setattr(distill.os, action, check_closed)
    if replace:
        path.write_bytes(b"previous")
    distill._write_npz(path, rows, ["teacher_energy"], {}, replace=replace)
    with np.load(path) as cache:
        np.testing.assert_array_equal(cache["teacher_energy"], [3.])
    if not replace:
        original = path.read_bytes()
        with pytest.raises(FileExistsError):
            distill._write_npz(path, rows, ["teacher_energy"], {}, replace=False)
        assert path.read_bytes() == original
    assert list(tmp_path.iterdir()) == [path]
