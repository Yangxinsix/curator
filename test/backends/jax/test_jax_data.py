"""Host-side regression tests. These tests require neither JAX nor Torch."""

import hashlib
import json
import sqlite3
import subprocess
import sys

import numpy as np
import pytest
from ase import Atoms
from ase.calculators.singlepoint import SinglePointCalculator
from ase.io import write

from curator.backends.jax.data import Frame, collate, read_frames, statistics
from curator.backends.jax.data.datasets import dataset_sha256, domain_configs, sqlite_frames, training_domains
from curator.core.batching import Bucket


def structure(energy, symbols="HH"):
    atoms = Atoms(symbols, positions=[[0., 0., 0.], [0., 0., .75]], cell=[4., 4., 5.], pbc=[1, 0, 0])
    atoms.calc = SinglePointCalculator(atoms, energy=energy, forces=np.full((2, 3), float(energy)))
    return atoms


def shards(tmp_path):
    a, b = tmp_path / "a.traj", tmp_path / "b.traj"
    first = structure(2.)
    first.info["weight"] = .4
    write(a, [first, structure(4., "OO"), structure(9.)])
    write(b, [structure(20.), structure(30.), structure(40.)])
    return a, b


def test_no_training_framework_in_data_import():
    subprocess.run([sys.executable, "-c", """
from curator.backends.jax.data.datasets import training_domains
from curator.backends.jax.train import pipeline
from curator.backends.jax.tasks.calibration import Calibration
assert Calibration(scale=2).scale == 2
import sys
assert not {'jax', 'torch', 'lightning', 'pytorch_lightning'} & set(sys.modules)
"""], check=True)


def test_read_order_across_shards_slices_and_split_ids(tmp_path):
    a, b = shards(tmp_path)
    split = tmp_path / "split.json"
    split.write_text(json.dumps({"train": [4, 2, 0], "validation": [3, 1]}))
    source = [str(a) + "@::-1", b]
    frames, ids = read_frames(source, 3., split_options={"split_file": split})
    assert [f.index for f in frames["train"]] == ids["train"] == [4, 2, 0]
    assert [f.targets["energy"] for f in frames["train"]] == [30., 2., 9.]
    assert [f.targets["energy"] for f in frames["validation"]] == [20., 4.]
    all_frames, _ = read_frames([a, str(b) + "@1"], 3.)
    assert [f.targets["energy"] for f in all_frames["evaluation"]] == [2., 4., 9., 30.]
    assert dataset_sha256(a) == dataset_sha256([a]) == hashlib.sha256(a.read_bytes()).hexdigest()
    assert dataset_sha256([a, b]) != dataset_sha256([b, a])
    assert dataset_sha256([a, b]) != dataset_sha256(source)
    previous = dataset_sha256(source)
    write(b, [structure(55.)])
    assert dataset_sha256(source) != previous


def test_domain_weight_split_reference_and_evaluation_order(tmp_path):
    a, b = shards(tmp_path)
    data = dict(datapath={
        "fresh": dict(train_path=a, val_path=b, atomic_energies={"H": 2., "8": 3.}),
        "replay1": dict(datapath=[a, b], num_train=2, num_val=4, weight=.25),
    }, cutoff=3., train_val_split="sequential", atomic_energies="auto",
        domain_weights={"fresh": .5, "replay1": .9}, scale_forces=False)
    domains = training_domains(data)
    assert list(domains) == ["replay1", "fresh"]
    replay, fresh = domains.values()
    assert replay.index == 0 and replay.weight == .25
    assert fresh.index == 1 and fresh.weight == .5
    assert replay.species == fresh.species == [1, 8]
    assert replay.avg_num_neighbors == 1.
    assert len(replay.calibration["atomic_energies"]) == 119
    np.testing.assert_allclose(np.array(replay.calibration["atomic_energies"])[[1, 8]], [1., 2.])
    assert replay.calibration["shift"] == pytest.approx(0., abs=1.e-14)
    assert fresh.calibration["shift"] == pytest.approx((-2 - 2 + 5) / 6)
    assert [f.targets["energy"] for f in replay.validation] == [9., 20., 30., 40.]
    assert [f.index for f in fresh.validation] == [0, 1, 2]
    assert [f.index for f in replay.validation] == [2, 3, 4, 5]
    assert fresh.statistics["n_atoms"] == 6 and replay.statistics["n_atoms"] == 4
    assert fresh.dataset_sha256 != replay.dataset_sha256
    batch = collate([replay.train[0], fresh.train[1]], [Bucket(4, 5, 8)], "float32")
    np.testing.assert_allclose(batch["weight"], [.4, 1., 0., 0.])
    np.testing.assert_allclose(batch["domain_weight"], [.25, .5, 0., 0.])
    assert batch["_domain"][:2].tolist() == [0, 1]
    assert batch["frame_index"].tolist() == [0, 1, -1, -1]
    plain, _ = statistics(replay.train, normalize=True, scale_forces=True)
    assert set(plain) == {"scale", "shift", "version"}
    assert plain["scale"] == pytest.approx(np.sqrt(10.))


@pytest.mark.parametrize("data", [
    {"datapath": {}}, {"datapath": "fake", "train_path": "train"},
    {"train_path": "training.traj"}, {"datapath": {"a": "fake"}, "domain_weights": {"b": 1}},
    {"datapath": {"a": {"weight": -.5, "datapath": "fake"}}},
])
def test_bad_sources_fail_before_read(data):
    with pytest.raises(ValueError):
        domain_configs(data)


def test_stress_virial_missing_hessian_and_probes(tmp_path):
    atoms = structure(-2.)
    atoms.calc.results["stress"] = np.arange(6.)
    atoms.info.update(
        teacher_stress=np.diag([8., 1., 2.]), atomic_energy=[-1., -1.],
        teacher_forces=[[1., np.nan, 3.], [0., 1., 0.]],
        teacher_energy_hessian=np.eye(6), energy_hessian=np.ones((2, 3, 2, 3)),
        energy_hessian_projected=np.ones((3, 2, 3)) * 2,
        teacher_energy_hessian_probe_vectors=np.ones((3, 2, 3)),
    )
    path = tmp_path / "example.traj"
    write(path, [atoms, Atoms("H")])
    frames = read_frames(path, 3.)[0]["evaluation"]
    batch = collate(frames, [Bucket(4, 6, 4)], "float64", target_keys=["teacher_energy"])
    targets, masks = batch["targets"], batch["masks"]
    assert masks["teacher_energy"].tolist() == [False] * 4
    assert masks["teacher_forces"].tolist() == [True, False, False, False]
    assert np.isnan(targets["teacher_forces"][0, 1])
    np.testing.assert_allclose(targets["stress"][0], np.arange(6.))
    np.testing.assert_allclose(targets["teacher_stress"][0], [8, 1, 2, 0, 0, 0])
    np.testing.assert_allclose(targets["virial"][0], -atoms.get_volume() * np.arange(6.))
    np.testing.assert_equal(targets["atomic_energy"], [-1, -1, 0, 0, 0, 0])
    assert targets["energy_hessian"].shape == (6, 3, 6, 3)
    actual = targets["teacher_energy_hessian"].reshape(18, 18)
    np.testing.assert_equal(actual, np.pad(np.eye(6), (0, 12)))
    assert targets["energy_hessian_projected"].shape == (3, 6, 3)
    np.testing.assert_equal(batch["energy_hessian_probe_vectors"][:, 2:], 0.)
    with pytest.raises(ValueError, match="probe count"):
        collate(frames, [Bucket(4, 6, 4)], "float32", num_probes=4)
    with pytest.raises(ValueError, match="volume"):
        Frame.from_atoms(Atoms("H", info={"stress": np.ones(6)}), 4.)


def test_sqlite_labels_and_pbc_in_requested_order(tmp_path):
    path = tmp_path / "teacher.sqlite"
    conn = sqlite3.connect(path)
    try:
        conn.execute("CREATE TABLE info (key TEXT PRIMARY KEY, value TEXT)")
        conn.execute("INSERT INTO info VALUES ('schema.version', '2')")
        spec = {"teacher_energy_hessian_projected": {"dtype": "float64"}}
        conn.execute("INSERT INTO info VALUES ('schema.extra_columns', ?)", (json.dumps(spec),))
        conn.execute("CREATE TABLE data (id INTEGER, atomic_numbers BLOB, positions BLOB, cell BLOB, "
                     "pbc BLOB, teacher_energy REAL, teacher_energy_hessian_projected BLOB, "
                     "energy_hessian_probe_vectors BLOB)")
        for i in range(3):
            atoms = structure(float(i))
            conn.execute("INSERT INTO data VALUES (?,?,?,?,?,?,?,?)",
                         (i, atoms.numbers.astype("<i4").tobytes(), atoms.positions.astype("<f4").tobytes(),
                          atoms.cell.array.astype("<f4").tobytes(), atoms.pbc.tobytes(), 10. * i,
                          (np.ones((4, 2, 3), "<f8") * i).tobytes(), np.ones((4, 2, 3), "<f4").tobytes()))
        conn.commit()
    finally:
        conn.close()
    values = sqlite_frames(path, [2, 0, 2])
    assert [f.index for f in values] == [2, 0, 2]
    assert [f.targets["teacher_energy"] for f in values] == [20., 0., 20.]
    assert values[0].pbc.tolist() == [True, False, False]
    assert values[0].probes.shape == (4, 2, 3)
    np.testing.assert_equal(values[0].targets["teacher_energy_hessian_projected"], 2.)


def test_charge_and_seeded_size_boundary_buckets():
    from curator.backends.jax.data import plan

    atoms = structure(3.)
    atoms.info["total_charge"] = -1.
    charged = Frame.from_atoms(atoms, 3.)
    lone = Frame.from_atoms(Atoms("He"), 3.)
    other = Frame.from_atoms(Atoms("HH", positions=[[0., 0., 0.], [1., 0., 0.]]), 3.)
    frames = [charged, lone, other] * 4
    buckets = [Bucket(5, 9, 10)]
    batch = collate(frames[:2], buckets, "float32")
    np.testing.assert_array_equal(batch["total_charge"], [-1, 0, 0, 0, 0])
    options = dict(seed=2, epoch=4, bucket_width=1, bucket_by_pbc=True, max_edges_per_batch=4)
    batches = plan(frames, 4, buckets, **options)
    assert batches == plan(frames, 4, buckets, **options)
    assert sorted(sum(batches, [])) == list(range(len(frames)))
    assert all(len({i % 3 for i in ids}) == 1 for ids in batches)
    assert all(sum(len(frames[i].edges) for i in ids) <= 4 for ids in batches)
    assert sum(plan(frames, 4, buckets), []) == list(range(len(frames)))


def test_atomic_charge_with_unlabeled_graph():
    atoms = structure(-1.)
    atoms.calc.results["charges"] = np.array([.1, -.1])
    atoms.info["teacher_atomic_charge"] = [.3, -.3]
    frames = [Frame.from_atoms(x, 3.) for x in (atoms, Atoms("He"))]
    batch = collate(frames, [Bucket(3, 4, 4)], "float32")
    assert batch["masks"]["atomic_charge"].tolist() == [True, False, False]
    np.testing.assert_allclose(batch["targets"]["atomic_charge"], [.1, -.1, 0., 0.])
    np.testing.assert_allclose(batch["targets"]["teacher_atomic_charge"], [.3, -.3, 0., 0.])


@pytest.mark.parametrize("separate", [True, False])
def test_cached_half_pairs_and_statistics_are_replayed(tmp_path, monkeypatch, separate):
    a, b = shards(tmp_path)
    data = dict(train_path=a, val_path=b) if separate else dict(datapath=[a, b], num_train=3, num_val=3)
    data.update(cutoff=4.5, train_val_split="sequential", max_neighbors=3)
    expected = training_domains(data)["default"]
    cache = tmp_path / "cache"
    data.update(cache_dir=cache, cache_topology=True)
    cold = training_domains(data)["default"]
    assert len(list(cache.glob("*/index.json"))) == 2
    assert len(list(cache.glob("statistics-*.json"))) == 1

    def unexpected(*args, **kwargs):
        pytest.fail("A cache hit must reuse topology and training-only statistics")

    with monkeypatch.context() as patch:
        patch.setattr("curator.native.neighbor_pairs", unexpected)
        patch.setattr("curator.core.statistics.TrainingStatistics.update", unexpected)
        warm = training_domains(data)["default"]
        for loaded in (cold, warm):
            assert expected.dataset_sha256 == loaded.dataset_sha256
            assert expected.statistics == loaded.statistics
            assert expected.calibration == loaded.calibration
            for frame, ref in zip(loaded.train + loaded.validation, expected.train + expected.validation):
                assert frame.index == ref.index
                np.testing.assert_array_equal(frame.edges, ref.edges)
                np.testing.assert_array_equal(frame.shifts, ref.shifts)
        # Calibration options may change without rebuilding the raw statistics.
        calibrated = training_domains(dict(**data, atomic_energies="auto"))["default"]
        assert "atomic_energies" in calibrated.calibration

    training_domains({**data, "max_neighbors": 1})
    assert len(list(cache.glob("*/index.json"))) == 4
    write(a, [structure(99.), structure(99.), structure(99.)])
    new = training_domains(data)["default"]
    assert new.dataset_sha256 != expected.dataset_sha256
    assert new.calibration["shift"] == pytest.approx(49.5)


def test_collate_only_selected_labels_for_evaluation():
    atoms = structure(1.)
    atoms.info.update(teacher_energy_hessian=np.eye(6), teacher_energy_hessian_projected=np.ones((3, 2, 3)),
                      energy_hessian_probe_vectors=np.ones((3, 2, 3)))
    frames = [Frame.from_atoms(atoms, 3.), Frame.from_atoms(Atoms("He"), 3.)]
    buckets = [Bucket(3, 4, 4)]
    for keys in ([], ["energy"], ["forces", "stress"], ["teacher_energy_hessian"]):
        batch = collate(frames, buckets, "float32", target_keys=keys, num_probes=4, include_extra_labels=False)
        assert set(batch["targets"]) == set(batch["masks"]) == set(keys)
        assert "energy_hessian_probe_vectors" not in batch
    keys = ["teacher_energy_hessian_projected"]
    for sample in frames:
        batch = collate([sample], buckets, "float32", target_keys=keys, num_probes=3, include_extra_labels=False)
        assert list(batch["targets"]) == keys
        assert batch["energy_hessian_probe_vectors"].shape == (3, 4, 3)
        assert batch["targets"][keys[0]].shape == (3, 4, 3)
        assert batch["masks"][keys[0]].tolist() == [len(sample.numbers) == 2, False, False]


def test_observation_metadata_and_strict_indices(tmp_path):
    atoms = structure(-1.)
    atoms.info.update(weight=np.array([.2]), total_charge=np.array([-2.]))
    path = tmp_path / "metadata.traj"
    write(path, atoms)
    frames, _ = read_frames(path, 3., indices=np.array([0], dtype=np.int32))
    assert frames["evaluation"][0].weight == .2
    assert frames["evaluation"][0].total_charge == -2.
    for invalid_id in (False, .5, "0"):
        with pytest.raises(ValueError, match="frame ids"):
            read_frames(path, 3., indices=[invalid_id])
    with pytest.raises(ValueError, match="max_neighbors"):
        read_frames(path, 3., max_neighbors=1.5)


@pytest.mark.parametrize("cached", [False, True])
def test_nonfinite_geometry_rejected_before_neighbor_search(tmp_path, monkeypatch, cached):
    atoms = structure(-1.)
    atoms.positions[0, 1] = np.nan
    source = tmp_path / "broken.traj"
    write(source, atoms)
    monkeypatch.setattr("curator.native.neighbor_pairs", lambda *a, **kw: pytest.fail("invalid geometry"))
    with pytest.raises(ValueError, match="finite positions"):
        read_frames(source, 4., cache_topology=cached, cache_dir=tmp_path)
