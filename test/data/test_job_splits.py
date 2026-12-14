"""Job partitioning must preserve the selected structures and their order."""

import pytest

from curator.commands.label import _job_images
from curator.core.splits import split_list


def test_legacy_split_list_import():
    from curator.utils import split_list as legacy_split_list

    assert legacy_split_list is split_list


@pytest.mark.parametrize("size, count, by_size, lengths", [
    (10, 3, False, [4, 3, 3]),
    (11, 4, False, [3, 3, 3, 2]),
    (3, 5, False, [1, 1, 1, 0, 0]),
    (0, 2, False, [0, 0]),
    (10, 3, True, [3, 3, 3, 1]),
    (6, 3, True, [3, 3]),
    (3, 8, True, [3]),
    (0, 2, True, []),
])
def test_ordered_job_partitions(size, count, by_size, lengths):
    images = list(reversed(range(size)))
    jobs = split_list(images, count, by_chunk_size=by_size)
    assert list(map(len, jobs)) == lengths
    assert [image for job in jobs for image in job] == images
    options = dict(split_jobs=None if by_size else count, imgs_per_job=count if by_size else None)
    assert [_job_images(images, job_order=i, **options) for i in range(len(jobs))] == jobs


@pytest.mark.parametrize("count", [0, -1, True, 2.5, "2"])
def test_bad_job_count_or_capacity(count):
    for by_size in (False, True):
        with pytest.raises(ValueError, match="positive integer"):
            split_list([0], count, by_size)


def test_job_modes_are_exclusive():
    with pytest.raises(ValueError, match="mutually exclusive"):
        _job_images([0], split_jobs=2, imgs_per_job=1, job_order=0)


@pytest.mark.parametrize("order", [None, -1, 2, 1.0, False, "0"])
def test_job_order_must_select_an_existing_job(order):
    for jobs, capacity in [(2, None), (None, 2)]:
        with pytest.raises(ValueError, match="job_order"):
            _job_images([8, 4, 2], split_jobs=jobs, imgs_per_job=capacity, job_order=order)
