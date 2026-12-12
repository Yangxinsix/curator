"""Exercise automatic capacity selection on real training and validation graphs."""

import json

import numpy as np
import pytest
from ase import Atoms
from ase.calculators.singlepoint import SinglePointCalculator
from ase.io import read, write

from curator.backends.jax import checkpoint, runner
from curator.backends.jax.tasks.objectives import from_config
from curator.backends.jax.train import pipeline
from curator.core.batching import Bucket, smallest_bucket


@pytest.fixture
def data(tmp_path):
    frames = []
    # All atoms in each frame are neighbors. The largest graph only occurs
    # in validation and should never determine a training capacity.
    for i, n in enumerate((2, 6, 2, 6, 3, 8, 3, 8)):
        x = np.arange(n) * (.5 + .01 * i)
        atoms = Atoms("H" * n, cell=[20.] * 3, pbc=(i % 4 >= 2, False, False))
        atoms.positions[:, 0] = x
        atoms.calc = SinglePointCalculator(atoms, energy=float(x.sum()), forces=np.zeros((n, 3)))
        frames.append(atoms)
    path = tmp_path / "mixed.traj"
    write(path, frames)
    return dict(datapath=str(path), num_train=4, num_val=4, train_val_split="sequential",
                batch_size=2, normalization=False, batching="auto", bucketing={"max_buckets": 2})


def _streams(data, buckets=None):
    cfg = {"data": data, "jax": {"dtype": "float32", "buckets": buckets or []}, "task": {}}
    targets, _ = from_config(cfg)
    _, streams = pipeline.prepare(cfg, 3407, targets)
    return streams, targets


def _sizes(batch):
    masks = [batch[key] for key in ("graph_mask", "node_mask", "edge_mask")]
    return Bucket(*map(len, masks)), [int(mask.sum()) for mask in masks]


def test_split_plans_use_directed_edges_and_real_frame_ids(data, monkeypatch):
    planned = []
    planner = pipeline.plan_buckets

    def record(*args, **kwargs):
        result = planner(*args, **kwargs)
        planned.append(result)
        return result

    monkeypatch.setattr(pipeline, "plan_buckets", record)
    streams, targets = _streams(dict(data, val_batch_size=1))
    stream = streams["default"]
    train, val = (stream.bucket_plans[name] for name in ("train", "validation"))
    assert train.n_atoms == (2, 6, 2, 6) and train.n_edges == (2, 30, 2, 30)
    assert val.n_atoms == (3, 8, 3, 8) and val.n_edges == (6, 56, 6, 56)
    assert stream.plan(3) == train.batches(seed=3407, epoch=3)
    assert stream.identity()["bucketing"] == {"train": train.identity(), "validation": val.identity()}

    batches = [stream.batch(ids, targets, 0) for ids in stream.plan(3)]
    validation = list(stream.validation(targets, 0))
    assert len(validation) == 4
    assert [b["frame_index"][0] for b in validation] == [4 + ids[0] for ids in val.batches()]
    for subset, plan, expected in ((batches, train, range(4)), (validation, val, range(4, 8))):
        ids = []
        for batch in subset:
            shape, counts = _sizes(batch)
            assert shape == smallest_bucket(plan.buckets, *counts)
            ids.extend(batch["frame_index"][batch["graph_mask"]])
            assert np.all(batch["frame_index"][~batch["graph_mask"]] == -1)
        assert sorted(ids) == list(expected)
    assert len({_sizes(b)[0] for b in batches}) == 2
    assert pipeline.legacy_batch_count(streams, {"epoch": 1, "batch": 0}) is None
    assert planned == [train, val]


def test_domains_keep_independent_shapes_and_epoch_cursors(data):
    paths = {"target": data["datapath"], "replay": {
        "datapath": data["datapath"], "batch_size": 1, "bucket_by_pbc": True,
        "max_atoms_per_batch": 8, "max_edges_per_batch": 56,
        "bucketing": {"max_buckets": 3},
    }}
    streams, targets = _streams(dict(data, datapath=paths, shuffle=False, batching=None,
                                     bucketing={"mode": "auto", "target_utilization": .79}))
    assert streams["replay"].bucket_plans["train"].options.target_utilization == .79
    assert streams["replay"].bucket_plans["train"].options.max_buckets == 3
    assert list(streams) == ["replay", "target"]
    assert len(list(streams["replay"].validation(targets, 0))) == 4
    assert len(list(streams["target"].validation(targets, 0))) == 2
    plans = {name: stream.plan(0) for name, stream in streams.items()}
    assert all(stream.plan(7) == plans[name] for name, stream in streams.items())
    progress = {"epoch": 0, "batch": 1, "step": 1}
    windows = list(pipeline.epoch_windows(streams, progress, width=1, targets=targets))
    assert [stop for stop, _, _ in windows] == [2, 3, 4]
    for stop, complete, batches in windows:
        assert complete == (stop == 4)
        for domain_id, (batch, plan) in enumerate(zip(batches, plans.values(), strict=True)):
            assert np.all(batch["_domain"] == domain_id)
            assert batch["frame_index"][batch["graph_mask"]].tolist() == plan[(stop - 1) % len(plan)]


def test_automatic_buckets_preserve_pbc_groups_and_validation_budgets(data):
    config = dict(data, batching=None, bucketing={"mode": "auto"}, bucket_by_pbc=True, bucket_width=2)
    streams, targets = _streams(config)
    stream = streams["default"]
    # Each (size class, periodicity) group occurs exactly once per split.
    assert sorted(stream.plan(0)) == [[0], [1], [2], [3]]
    assert len(list(stream.validation(targets, 0))) == 4
    for limit in ({"max_atoms_per_batch": 7}, {"max_edges_per_batch": 55}, {"val_batch_size": 0}):
        with pytest.raises(ValueError):
            _streams({**config, **limit})


def test_explicit_and_automatic_shapes_conflict_before_reading_frames():
    with pytest.raises(ValueError, match="jax.buckets"):
        runner.validate_config({
            "data": {"datapath": "missing.traj", "batching": "auto"},
            "jax": {"buckets": [{"graphs": 3, "atoms": 20, "edges": 120}]},
        })


@pytest.mark.parametrize("manual", [False, True])
def test_default_and_manual_streams_keep_legacy_sampler_metadata(data, manual):
    buckets = [{"graphs": 3, "atoms": 20, "edges": 120}] if manual else []
    streams, targets = _streams(dict(data, batching=None, bucketing=None), buckets)
    stream = streams["default"]
    assert not stream.bucket_plans
    assert stream.identity() == dict(
        shuffle_seed=3407, batch_size=2, sampling=None,
        buckets=buckets or [{"graphs": 3, "atoms": 17, "edges": 112}],
        max_atoms_per_batch=None, max_edges_per_batch=None, bucket_width=None,
        bucket_by_pbc=False, weight=1., distillation=None,
    )
    assert len(list(stream.validation(targets, 0))) == 2
    assert pipeline.legacy_batch_count(streams, {"epoch": 2, "batch": 1}) == 5


def test_usage_counts_unlabeled_windows_without_optimizer_steps(tmp_path, data):
    pytest.importorskip("jax")
    pytest.importorskip("optax")
    frames = read(data["datapath"], index=":")
    # Both small frames get their own shape and have no active target.
    for i in (0, 2):
        frames[i].calc = None
    write(data["datapath"], frames)
    run = tmp_path / "missing"
    result = runner.train({
        "run_path": str(run), "device": "cpu", "data": {**data, "shuffle": False},
        "trainer": {"max_epochs": 1},
        "model": {"representation": {"num_features": 4, "num_interactions": 1, "num_basis": 3}},
    })
    manifest = json.loads((run / "manifest.json").read_text())
    assert result["step"] == 1 and result["batches"] == 2
    assert manifest["bucket_utilization"]["frames"] == 4
    assert manifest["bucket_utilization"]["batches"] == 2
    assert len(manifest["epoch_seconds"]) == 1


def test_auto_resume_preserves_weights_and_rejects_changed_plans(tmp_path, data):
    pytest.importorskip("jax")
    pytest.importorskip("optax")

    def train(name, steps, resume=None, **options):
        return runner.train({
            "run_path": str(tmp_path / name), "device": "cpu", "data": {**data, **options},
            "jax": {"resume": resume}, "trainer": {"max_epochs": 2, "max_steps": steps},
            "model": {"representation": {"num_features": 4, "num_interactions": 1, "num_basis": 3}},
        })

    continuous = train("continuous", 4)
    # Stop halfway through the second epoch, after a previous best was saved.
    first = train("first", 3)
    assert first["epoch"] == 1 and first["batch"] == 1
    path = first["last_model_path"]
    metadata = checkpoint.metadata(path)
    assert set(metadata["sampler"]["bucketing"]) == {"train", "validation"}
    partial = json.loads((tmp_path / "first" / "manifest.json").read_text())
    assert partial["bucket_utilization"]["frames"] == 6
    assert metadata["bucket_utilization"] == partial["bucket_utilization"]
    resumed = train("resumed", 4, path)
    assert continuous["metrics"] == resumed["metrics"]
    assert continuous["bucket_usage"] == resumed["bucket_usage"]
    assert resumed["metrics"]["num_structures"] == 4
    assert sum(v["graphs"] for v in resumed["bucket_usage"].values()) == 8
    manifest = json.loads((tmp_path / "resumed" / "manifest.json").read_text())
    plans = manifest["bucketing"]["domains"]["default"]
    assert plans == partial["bucketing"]["domains"]["default"]
    for split, atoms, edges in (("train", 16, 64), ("validation", 22, 124)):
        plan = plans[split]
        assert plan["real"] == {"graphs": 4, "atoms": atoms, "edges": edges}
        assert plan["allocated"] == {"graphs": 6, "atoms": atoms + 2, "edges": edges}
        assert plan["utilization"]["atoms"] == pytest.approx(atoms / (atoms + 2))
        assert plan["utilization"]["edges"] == 1.
    observed = manifest["bucket_utilization"]
    assert observed == checkpoint.metadata(resumed["last_model_path"])["bucket_utilization"]
    assert observed["utilization"] == plans["train"]["utilization"]
    for key in ("real", "allocated"):
        assert observed[key] == {k: 2 * v for k, v in plans["train"][key].items()}
    with np.load(continuous["last_model_path"]) as a, np.load(resumed["last_model_path"]) as b:
        assert set(a.files) == set(b.files)
        for key in a.files:
            if key != "metadata":
                np.testing.assert_array_equal(a[key], b[key])
    with pytest.raises(ValueError, match="sampler changed"):
        train("changed-validation", 4, path, val_batch_size=1)
    with pytest.raises(ValueError, match="sampler changed"):
        train("changed-policy", 4, path, bucketing={"max_buckets": 2, "target_utilization": .9})
