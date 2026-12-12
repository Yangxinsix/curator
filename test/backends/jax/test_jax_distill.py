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
