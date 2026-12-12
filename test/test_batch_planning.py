import pytest

from curator.core.batching import Bucket, pack_batches, smallest_bucket


def test_ordered_batch_packing_and_capacity_selection():
    sizes = [4] * 6
    edges = [1, 4, 3, 0, 6, 0]
    options = dict(max_atoms_per_batch=12, max_edges_per_batch=6)
    order = [4, 3, 1, 5, 0, 2]
    assert pack_batches(order, sizes, edges, 4, **options) == [[4, 3], [1, 5, 0], [2]]
    assert pack_batches(order, sizes, edges, 2, **options) == [[4, 3], [1, 5], [0, 2]]

    # Non-nested tiers: each batch must fit an actual tier, not their componentwise maximum.
    tiers = [dict(graphs=4, atoms=13, edges=2), Bucket(3, 9, 6)]
    assert smallest_bucket(tiers, 2, 8, 1) == Bucket(4, 13, 2)
    assert smallest_bucket(tiers, 2, 8, 6) == tiers[1]
    assert pack_batches(order, sizes, edges, 4, buckets=tiers) == [[4, 3], [1, 5], [0, 2]]
    assert pack_batches([3, 5], sizes, edges, 2, max_edges_per_batch=0) == [[3, 5]]
    assert pack_batches([], [], None, 3) == []


@pytest.mark.parametrize("sizes", [(2, 9, 6), (3, 8, 6), (3, 9, 5)])
def test_overflow_never_truncates_frames(sizes):
    with pytest.raises(ValueError, match="dummy"):
        smallest_bucket([Bucket(*sizes)], 2, 8, 6)
    with pytest.raises(ValueError, match="Frame 0"):
        pack_batches([0], [9], [6], 2, buckets=[Bucket(*sizes)])
    with pytest.raises(ValueError, match="n_edges"):
        pack_batches([0], [1], None, 2, max_edges_per_batch=2)
    with pytest.raises(ValueError, match="n_atoms"):
        pack_batches([0], [1.1], [2], 2)
