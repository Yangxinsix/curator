"""Automatic Torch shapes, split isolation and distributed replay."""
from hashlib import sha256

import pytest
import torch
from ase import Atoms
from ase.calculators.singlepoint import SinglePointCalculator
from ase.io import write
from torch.utils.data import DataLoader

from curator.core.batching import smallest_bucket
from curator.core.bucketing import auto_options, plan_buckets
from curator.data import datamodule, properties as p
from curator.data.datamodule import AtomsDataModule, build_datamodule
from curator.data.padding import PaddedCollate
from curator.data.sampler import BucketBatchSampler, ReplicaAwareDataset, ReplicaBatch


def _source(tmp_path, sizes):
    path = tmp_path / "frames.traj"
    frames = []
    for i, n in enumerate(sizes):
        atoms = Atoms("H" * n, positions=[[.2 * j, 0, 0] for j in range(n)],
                      pbc=[i % 2, False, False], cell=[10., 10., 10.])
        atoms.calc = SinglePointCalculator(atoms, energy=float(i))
        frames.append(atoms)
    write(path, frames)
    return str(path)


@pytest.mark.parametrize("cache", [False, True])
def test_plans_each_split_once_and_pads_real_graphs(tmp_path, monkeypatch, cache):
    sizes = [2, 5, 1, 4, 7, 3, 2, 4, 3, 2, 1, 5]
    calls = []
    original = datamodule.structure_sizes

    def count(dataset, *args, **kwargs):
        calls.append(len(dataset))
        return original(dataset, *args, **kwargs)

    monkeypatch.setattr(datamodule, "structure_sizes", count)
    dm = AtomsDataModule(
        datapath=_source(tmp_path, sizes), batch_size=3, val_batch_size=2, test_batch_size=1,
        train_val_split="sequential", num_train=7, num_val=2, num_test=3, cutoff=3.,
        max_neighbors=2, shuffle=False, num_workers=0, bucket_by_pbc=True, bucket_width=3,
        cache_dir=tmp_path / "cache" if cache else None, cache_topology=cache,
        max_atoms_per_batch=9, max_edges_per_batch=16, batching="auto",
    )
    dm.setup()
    dm.setup()
    assert dm.uses_bucket_sampler and set(dm.bucket_plans) == {"train", "validation"}
    assert calls == [7, 2]
    for name, factory, start, end, batch_size in (
        ("train", dm.train_dataloader, 0, 7, 3),
        ("validation", dm.val_dataloader, 7, 9, 2),
        ("test", dm.test_dataloader, 9, 12, 1),
    ):
        loader = factory()
        plan = dm.bucket_plans[name]
        assert plan.batch_size == batch_size
        assert plan.n_atoms == tuple(sizes[start:end])
        assert plan.n_edges == tuple(n * min(n - 1, 2) for n in sizes[start:end])
        assert isinstance(loader.collate_fn, PaddedCollate)
        assert loader.collate_fn.buckets == plan.buckets
        assert loader.batch_sampler.auto_plan is plan
        assert list(loader.batch_sampler) == plan.batches()
        seen = []
        for batch, ids in zip(loader, plan.batches(), strict=True):
            atoms, edges = sum(plan.n_atoms[i] for i in ids), sum(plan.n_edges[i] for i in ids)
            assert len(ids) <= batch_size and atoms <= 9 and edges <= 16
            assert len({((start + i) % 2, (plan.n_atoms[i] - 1) // 3) for i in ids}) == 1
            capacity = smallest_bucket(plan.buckets, len(ids), atoms, edges)
            masks = [batch[key] for key in ("graph_mask", "node_mask", "edge_mask")]
            assert [len(mask) for mask in masks] == [capacity.graphs, capacity.atoms, capacity.edges]
            assert [int(mask.sum()) for mask in masks] == [len(ids), atoms, edges]
            assert batch[p.energy] is batch["targets"][p.energy]
            assert torch.equal(batch["masks"][p.energy], batch["graph_mask"])
            seen.extend(batch[p.energy][batch["graph_mask"]].tolist())
        assert sorted(seen) == list(range(start, end))
        assert factory() is loader
        loader.batch_sampler.set_epoch(2)
        assert list(loader.batch_sampler) == plan.batches()
    assert calls == [7, 2, 3]


@pytest.mark.parametrize("budget", [{"max_atoms_per_batch": 4}, {"max_edges_per_batch": 10}])
def test_oversized_test_frame_only_rejected_when_requested(tmp_path, budget):
    dm = AtomsDataModule(
        datapath=_source(tmp_path, [2, 3, 2, 5]), batch_size=2, num_train=2, num_val=1,
        num_test=1, train_val_split="sequential", num_workers=0, cutoff=3.,
        bucketing={"mode": "auto"}, **budget,
    )
    dm.setup()
    assert len(dm.train_dataloader()) > 0
    with pytest.raises(ValueError, match="exceeds"):
        dm.test_dataloader()


def test_training_limits_and_manual_settings_are_checked_before_loading(tmp_path):
    with pytest.raises(ValueError, match="micro_padding"):
        AtomsDataModule(batch_size=2, batching="auto", micro_padding={"atom_multiple": 8})
    with pytest.raises(ValueError, match="val_batch_size"):
        AtomsDataModule(batch_size=2, batching="auto", val_batch_size=0)
    dm = AtomsDataModule(
        datapath=_source(tmp_path, [2, 4]), num_train=2, num_val=0, batch_size=2,
        cutoff=3., num_workers=0, batching="auto", max_edges_per_batch=10,
    )
    with pytest.raises(ValueError, match="12 directed edges"):
        dm.setup()


def test_replay_after_prefetch_and_new_epoch(tmp_path):
    kwargs = dict(datapath=_source(tmp_path, [2, 3, 4] * 6), batch_size=2, cutoff=3.,
                  bucket_seed=13, num_train=16, num_val=2, train_val_split="sequential",
                  shuffle=True, num_workers=0, batching="auto")
    dm = AtomsDataModule(**kwargs)
    dm.setup()
    sampler = dm.train_dataloader().batch_sampler
    sampler.set_epoch(7)
    expected = list(sampler)
    assert expected == dm.bucket_plans["train"].batches(seed=13, epoch=7)
    dm.mark_consumed()
    dm.mark_consumed()
    restored = AtomsDataModule(**kwargs)
    restored.setup()
    restored.load_state_dict(dm.state_dict())
    resumed = restored.train_dataloader().batch_sampler
    assert list(resumed) == expected[2:]
    resumed.sampler.set_epoch(8)
    assert list(resumed) == dm.bucket_plans["train"].batches(seed=13, epoch=8)
    assert resumed.state_dict()["consumed"] == 0
    with pytest.raises(ValueError, match="unbucketed"):
        restored.load_state_dict({"loader": {}, "train_idx": dm.train_idx})


def test_distributed_tail_padding_and_cross_rank_replay(tmp_path):
    dm = AtomsDataModule(
        datapath=_source(tmp_path, [2] * 9), num_train=9, num_val=0, batch_size=2,
        train_val_split="sequential", cutoff=3., num_workers=0, batching="auto",
    )
    dm.setup()
    plan = dm.bucket_plans["train"]
    assert "validation" not in dm.bucket_plans
    samplers = [
        BucketBatchSampler(plan.n_atoms, 2, auto_plan=plan, num_replicas=2, rank=rank, shuffle=False)
        for rank in range(2)
    ]
    merged = [batch for pair in zip(*samplers, strict=True) for batch in pair]
    assert merged[:-1] == plan.batches()
    assert isinstance(merged[-1], ReplicaBatch)
    collate = dm.train_dataloader().collate_fn
    batches = list(DataLoader(ReplicaAwareDataset(dm.train_dataset), batch_sampler=samplers[1],
                              collate_fn=collate))
    for mask in ("graph_mask", "node_mask", "edge_mask"):
        assert not batches[-1][mask].any()
    samplers[0].mark_consumed()
    local = list(samplers[1])
    samplers[1].load_state_dict(samplers[0].state_dict())
    assert list(samplers[1]) == local[1:]


def test_plan_identity_covers_policy_shapes_and_legacy_state():
    def sampler(max_buckets, atoms):
        options = auto_options("auto", {"max_buckets": max_buckets}, manual=False)
        plan = plan_buckets([atoms] * 4, [2] * 4, 2, options=options)
        return BucketBatchSampler(plan.n_atoms, 2, auto_plan=plan, shuffle=False)

    first = sampler(1, 2)
    for other in (sampler(2, 2), sampler(1, 5)):
        assert list(first) == list(other)
        with pytest.raises(ValueError, match="batch plan"):
            other.load_state_dict(first.state_dict())
    with pytest.raises(ValueError, match="drop_last"):
        BucketBatchSampler(first.sizes, 2, auto_plan=first.auto_plan, drop_last=True)

    legacy = BucketBatchSampler([2] * 4, 2, shuffle=False)
    assert legacy.state_dict()["plan_id"] == sha256(repr((1, [[0, 1], [2, 3]])).encode()).hexdigest()


def test_domain_loaders_keep_separate_shapes_and_weights(tmp_path):
    path = _source(tmp_path, [2] * 8)
    combined = build_datamodule(
        {"short": {"datapath": path, "num_train": 2, "weight": .25, "bucketing": {"max_buckets": 1}},
         "long": {"datapath": path, "num_train": 6, "weight": .75}},
        cutoff=3., batch_size=2, num_val=2, train_val_split="sequential",
        num_workers=0, shuffle=False, bucketing={"mode": "auto", "target_utilization": .73},
    )
    combined.setup()
    loaders = combined.train_dataloader().iterables
    for i, (name, loader) in enumerate(loaders.items()):
        assert loader.batch_sampler.auto_plan is combined.domain_modules[name].bucket_plans["train"]
        assert loader.batch_sampler.auto_plan.options.target_utilization == .73
        assert loader.batch_sampler.auto_plan.options.max_buckets == (1 if name == "short" else 6)
        batch = next(iter(loader))
        assert (batch[p.domain] == i).all()
        assert (batch["domain_weight"][batch["graph_mask"]] == combined.domain_weights[name]).all()
        assert not batch["domain_weight"][~batch["graph_mask"]].any()
    combined.mark_consumed()
    assert len(loaders["short"].batch_sampler) == 1
    assert len(loaders["long"].batch_sampler) == 2
