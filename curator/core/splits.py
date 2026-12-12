"""Portable train/validation/test ids and ordered job partitions."""
from __future__ import annotations

import json
from numbers import Integral
from pathlib import Path

import numpy as np


SPLITS = ("train", "validation", "test")


def split_list(lst, chunk_or_num, by_chunk_size=False):
    """Partition in order by capacity or by an exact number of jobs.

    Jobs may be scheduled before the number of structures is known. Keep
    trailing empty jobs when the requested job count exceeds that number.
    """
    if isinstance(chunk_or_num, bool) or not isinstance(chunk_or_num, Integral) or chunk_or_num < 1:
        raise ValueError("Job count or chunk size must be a positive integer")
    count = int(chunk_or_num)
    if by_chunk_size:
        return [lst[i:i + count] for i in range(0, len(lst), count)]

    size, remainder = divmod(len(lst), count)
    jobs = []
    start = 0
    for i in range(count):
        stop = start + size + (i < remainder)
        jobs.append(lst[start:stop])
        start = stop
    return jobs


def _count(value, size):
    if value is None:
        return 0
    if value < 0 or (value >= 1 and int(value) != value):
        raise ValueError(f"Expected a non-negative count or fraction, got {value}")
    return int(value * size) if value < 1 else int(value)


def resolve_split(size, *, split_file=None, num_train=None, num_val=0.1, num_test=None,
                  mode="random", seed=3407, permutation=None):
    """Return a disjoint split. A supplied split file takes precedence over counts.

    A shared seed selects NumPy's permutation. A caller may supply its existing
    permutation instead, for example to preserve a training run's RNG stream.
    """
    if split_file is not None:
        splits = json.loads(Path(split_file).read_text(encoding="utf-8"))
        if not isinstance(splits, dict) or "train" not in splits or set(splits) - set(SPLITS):
            raise ValueError(f"Expected train and optional validation/test in {split_file}")
        seen = set()
        for name in SPLITS:
            ids = splits.setdefault(name, [])
            if not isinstance(ids, list):
                raise ValueError(f"Expected a list of frame ids for {name}")
            for idx in ids:
                if type(idx) is not int or not 0 <= idx < size:
                    raise ValueError(f"Invalid frame id {idx!r} in {name} (size={size})")
                if idx in seen:
                    raise ValueError(f"Duplicate frame id {idx} in split file")
                seen.add(idx)
        return splits

    val, test = _count(num_val, size), _count(num_test, size)
    train = _count(num_train, size) if num_train is not None else size - val - test
    if train < 0 or train + val + test > size:
        raise ValueError(f"Split sizes ({train}, {val}, {test}) exceed dataset size {size}")
    if permutation is not None:
        indices = list(permutation)
        if (len(indices) != size or not all(isinstance(i, Integral) for i in indices)
                or set(indices) != set(range(size))):
            raise ValueError("Expected a permutation of all dataset ids")
        indices = list(map(int, indices))
    elif mode == "random":
        indices = np.random.default_rng(seed).permutation(size).tolist()
    elif mode == "sequential":
        indices = list(range(size))
    else:
        raise ValueError(f"Unknown split mode {mode!r}")
    return {"train": indices[:train], "validation": indices[train:train + val],
            "test": indices[train + val:train + val + test]}
