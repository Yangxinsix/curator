"""Exercise shape planning without loading either training backend."""

from random import Random

import pytest

from curator.core.batching import Bucket, smallest_bucket
from curator.core.bucketing import BucketOptions, auto_options, plan_buckets


def test_balanced_layout_avoids_a_single_large_tail():
    plan = plan_buckets([10, 10, 20, 20], [90, 90, 380, 380], 3,
                        options=BucketOptions(max_buckets=1))
    assert plan.layout == "balanced"
    assert plan.buckets == (Bucket(3, 31, 470),)
    assert [len(b) for b in plan.batches()] == [2, 2]
    assert plan.report()["utilization"] == {"graphs": 2/3, "atoms": 30/31, "edges": 1.0}


def test_bucket_selection_scored_as_in_the_loader():
    # (10,80) also fits in the large atom bucket at a lower edge cost than
    # (10,84). Stopping with those two shapes would waste almost 90% of atoms.
    plan = plan_buckets([100] + [10] * 100, [80, 84] + [80] * 99, 1)
    report = plan.report()
    assert report["target_met"]
    assert len(plan.buckets) == 3
    assert report["usage"]["2x11x80"]["steps"] == 99
    assert report["allocated"]["atoms"] == 1201


def test_rare_outlier_does_not_inflate_common_shape_or_get_dropped():
    plan = plan_buckets([32] * 9999 + [1024], [100] * 9999 + [12345], 16)
    report = plan.report(seed=3407)
    assert report["frames"] == 10000
    assert len(plan.buckets) == 2
    assert report["utilization"]["atoms"] > .99
    assert report["utilization"]["edges"] == 1.
    assert report["real"]["edges"] == 999900 + 12345


def test_empty_edges_and_unattainable_target():
    plan = plan_buckets([1] * 3, [0] * 3, 2, max_edges_per_batch=0, options=BucketOptions(1, 1.))
    report = plan.report()
    assert not report["target_met"]
    assert report["utilization"]["edges"] == 1.
    assert report["padding_fraction"]["edges"] == 0.
    assert report["allocated"]["edges"] == 0
    assert report["allocated"]["atoms"] == 6


def test_epoch_shuffle_preserves_partition_and_fits_all_hard_limits():
    rng = Random(3407)
    for _ in range(30):
        n = rng.randrange(40, 140)
        atoms = [rng.randint(1, 55) for _ in range(n)]
        edges = [rng.randint(0, 250) for _ in range(n)]
        pbc = [(bool(i % 2), True, False) for i in range(n)]
        cap = rng.randint(1, 6)
        width = rng.choice((12, 60))
        plan = plan_buckets(atoms, edges, 7, pbc=pbc, bucket_width=width,
                            max_atoms_per_batch=125, max_edges_per_batch=640,
                            options=BucketOptions(cap, .8))
        assert 1 <= len(plan.buckets) <= cap
        for epoch in range(3):
            batches = plan.batches(seed=7, epoch=epoch)
            assert batches == plan.batches(seed=7, epoch=epoch)
            assert sorted(i for batch in batches for i in batch) == list(range(n))
            allocated = 0
            for batch in batches:
                a = sum(atoms[i] for i in batch)
                e = sum(edges[i] for i in batch)
                assert len(batch) <= 7 and a <= 125 and e <= 640
                assert len({(pbc[i], (atoms[i] - 1) // width) for i in batch}) == 1
                allocated += smallest_bucket(plan.buckets, len(batch), a, e).edges
            assert plan.report(seed=7, epoch=epoch)["allocated"]["edges"] == allocated


def test_plan_is_deterministic_and_preserves_shuffle_room():
    a, e = [42, 43, 44, 44] * 15, [100, 102, 101, 103] * 15
    plan = plan_buckets(a, e, 7)
    assert plan.identity() == plan_buckets(a, e, 7).identity()
    assert plan.identity() != plan_buckets(a, list(reversed(e)), 7).identity()
    assert {tuple(sorted(b)) for b in plan.batches(5, 0)} != {
        tuple(sorted(b)) for b in plan.batches(5, 1)
    }
    for epoch in range(20):
        assert plan.report(5, epoch)["frames"] == len(a)


@pytest.mark.parametrize("atoms,edges,kwargs,match", [
    ([], [], {}, "nonempty"),
    ([2, 3], [1], {}, "matching"),
    ([0], [1], {}, "n_atoms"),
    ([1], [-1], {}, "n_edges"),
    ([1], [0], {"pbc": [(True, True)]}, "three axes"),
    ([1], [0], {"pbc": []}, "same number"),
    ([1, 4], [2, 3], {"max_atoms_per_batch": 3}, "Frame 1"),
    ([1, 4], [2, 3], {"max_edges_per_batch": 2}, "Frame 1"),
])
def test_invalid_frames(atoms, edges, kwargs, match):
    with pytest.raises(ValueError, match=match):
        plan_buckets(atoms, edges, 1, **kwargs)


@pytest.mark.parametrize("kwargs", [
    {"target_utilization": float("nan")}, {"target_utilization": 0},
    {"target_utilization": 1.001}, {"target_utilization": False},
    {"max_buckets": 0}, {"max_buckets": 1.5}, {"max_buckts": 3},
])
def test_invalid_options(kwargs):
    with pytest.raises(ValueError):
        auto_options("auto", kwargs)


def test_bucketing_is_opt_in_and_rejects_manual_conflicts():
    assert auto_options(None, {"mode": None, "max_buckets": 3}) is None
    assert auto_options("auto") == auto_options(bucketing={"mode": "auto"}) == BucketOptions()
    assert auto_options(None, manual=True) is None
    with pytest.raises(ValueError, match="conflicts"):
        auto_options("auto", manual=True)
