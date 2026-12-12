"""Regression tests for budgeting, distributed tails and replay."""

import pytest
import torch
from torch.utils.data import DataLoader, DistributedSampler, Subset

from curator.data import properties as p
from curator.data.atoms_data import atoms_data_from_dict
from curator.data.collate_atoms_data import collate_atoms_data
from curator.data.sampler import BucketBatchSampler, ReplicaAwareDataset, ReplicaBatch, structure_sizes


def _sample(i):
    return {
        p.n_atoms: torch.tensor([i + 1]),
        p.n_pairs: torch.tensor([i * 2]),
        p.pbc: torch.tensor([[True, bool(i % 2), False]]),
        p.energy: torch.tensor([float(i)]),
    }


def test_metadata_fast_path_and_nested_subset_order():
    class Index:
        def __len__(self):
            return 4

        def get_n_atoms(self, i):
            return i + 1

        def get_pbc(self, i):
            return (True, bool(i % 2), False)

        def get_n_edges(self, i):
            return i * 2

        def __getitem__(self, i):
            raise AssertionError("metadata available")

    for ds in (Index(), [_sample(i) for i in range(4)]):
        dataset = Subset(Subset(ds, torch.tensor([3, 2, 0])), [2, 0, 2])
        assert structure_sizes(dataset, True, True) == (
            [1, 4, 1], [(True, False, False), (True, True, False), (True, False, False)], [0, 6, 0]
        )
        assert structure_sizes(dataset, False) == ([1, 4, 1], None)
    with pytest.raises(ValueError, match="edge counts"):
        structure_sizes([{p.n_atoms: 3}], include_edges=True)


def test_bucket_sampler_ddp_epoch_domain_and_dual_budget():
    sizes = list(range(3, 30)) * 4
    edges = [(i * 7) % 60 for i in range(len(sizes))]
    pbc = [(True, bool(i % 2), False) for i in range(len(sizes))]
    domains = [i % 3 for i in range(len(sizes))]
    opts = dict(
        pbc=pbc, domains=domains, bucket_width=7, max_atoms_per_batch=40, n_edges=edges,
        max_edges_per_batch=60, batch_size=4, seed=17,
    )
    serial = BucketBatchSampler(sizes, **opts)
    batches = list(serial)
    assert sorted(i for batch in batches for i in batch) == list(range(len(sizes)))
    for batch in batches:
        ns = [sizes[i] for i in batch]
        assert sum(ns) <= 40 and len(batch) <= 4 and max(ns) - min(ns) < 7
        assert sum(edges[i] for i in batch) <= 60
        assert len({(domains[i], pbc[i]) for i in batch}) == 1

    ranks = [BucketBatchSampler(sizes, sampler=DistributedSampler(sizes, 3, rank), **opts)
             for rank in range(3)]
    assert len({len(r) for r in ranks}) == 1
    merged = [batch for step in zip(*ranks) for batch in step]
    assert merged[:len(batches)] == batches
    assert all(isinstance(batch, ReplicaBatch) for batch in merged[len(batches):])
    for rank in ranks:
        rank.sampler.set_epoch(3)  # Lightning calls the nested sampler directly.
    serial.set_epoch(3)
    assert list(serial) != batches
    assert [batch for step in zip(*ranks) for batch in step][:len(serial)] == list(serial)


@pytest.mark.parametrize("workers", [0, 1])
def test_replica_markers_reach_the_collated_batch_without_mutating_samples(workers):
    source = [_sample(0), atoms_data_from_dict(_sample(1), "ase")]
    valid = []
    for rank in range(4):
        sampler = BucketBatchSampler([1, 2], 1, num_replicas=4, rank=rank, shuffle=False)
        loader = DataLoader(ReplicaAwareDataset(Subset(source, [0, 1])), num_workers=workers,
                            batch_sampler=sampler, collate_fn=collate_atoms_data)
        batch, = list(loader)
        assert batch["graph_mask"].tolist() == [rank < 2]
        idx, = next(iter(sampler))
        assert bool(loader.dataset[idx]["graph_mask"]) == (rank < 2)
        valid.extend(batch[p.energy][batch["graph_mask"]].tolist())
    assert valid == [0, 1]
    assert all("graph_mask" not in s for s in source)


def test_replay_after_prefetch_and_checkpoint_validation():
    sampler = BucketBatchSampler([2] * 30, 2, seed=3407, num_replicas=2, rank=0)
    sampler.set_epoch(9)
    expected = list(sampler)
    sampler.mark_consumed(2)
    state = sampler.state_dict()
    restored = BucketBatchSampler([2] * 30, 2, num_replicas=2, rank=0)
    restored.load_state_dict(state)
    assert list(restored) == expected[2:]
    assert len(restored) == len(expected) - 2
    other = BucketBatchSampler([2] * 30, 2, seed=3407, num_replicas=2, rank=1)
    other.set_epoch(9)
    local = list(other)
    other.load_state_dict(state)
    assert list(other) == local[2:]
    other.restart_cycle()
    assert list(other) == local
    restored.set_epoch(10)
    assert restored.state_dict()["consumed"] == 0
    with pytest.raises(ValueError, match="remaining"):
        restored.mark_consumed(100)
    with pytest.raises(ValueError, match="world size"):
        BucketBatchSampler([2] * 30, 2).load_state_dict(state)


@pytest.mark.parametrize("kwargs", [
    dict(n_edges=[5], max_edges_per_batch=4),
    dict(max_atoms_per_batch=1),
    dict(max_edges_per_batch=10),
    dict(pbc=[(True, False)]),
    dict(buckets=[dict(graphs=2, atoms=2, edges=10)], n_edges=[3]),
])
def test_invalid_options_rejected_before_iteration(kwargs):
    with pytest.raises(ValueError):
        BucketBatchSampler([2], 2, **kwargs)


def _gloo_replay(rank, rendezvous):
    from datetime import timedelta
    import torch.distributed as dist

    dist.init_process_group(
        "gloo", rank=rank, world_size=2, init_method=rendezvous, timeout=timedelta(seconds=45),
    )
    try:
        samples = ReplicaAwareDataset([_sample(i) for i in range(9)])
        options = dict(n_atoms=list(range(1, 10)), batch_size=2)
        sampler = BucketBatchSampler(**options, seed=3407)
        loader = DataLoader(samples, batch_sampler=sampler, collate_fn=collate_atoms_data)
        reference = list(loader)
        assert len(reference) == 3
        sampler.mark_consumed()
        state = [sampler.state_dict() if rank == 0 else None]
        dist.broadcast_object_list(state, src=0)
        resumed = BucketBatchSampler(**options)
        resumed.load_state_dict(state[0])
        replay = DataLoader(samples, batch_sampler=resumed, collate_fn=collate_atoms_data)
        seen = torch.zeros(len(samples), dtype=torch.long)
        for expected, actual in zip(reference, [reference[0], *replay], strict=True):
            torch.testing.assert_close(expected[p.energy], actual[p.energy])
            assert torch.equal(expected["graph_mask"], actual["graph_mask"])
            ids = actual[p.energy][actual["graph_mask"]].long()
            seen.index_add_(0, ids, torch.ones_like(ids))
        dist.all_reduce(seen)
        assert seen.tolist() == [1] * len(samples)
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(
    not torch.distributed.is_available() or not torch.distributed.is_gloo_available(),
    reason="requires CPU Gloo support",
)
def test_two_rank_gloo_replay_and_coverage(tmp_path):
    torch.multiprocessing.spawn(_gloo_replay, args=((tmp_path / "store").as_uri(),), nprocs=2)
