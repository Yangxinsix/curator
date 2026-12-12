"""Content-addressed sample index and immutable, memory-mapped topology shards."""
from __future__ import annotations

import hashlib
import json
from functools import lru_cache
from pathlib import Path

import numpy as np


def file_fingerprint(source, *, allow_slice=False):
    """Digest all input bytes, including a SQLite write-ahead log if present."""
    if isinstance(source, (str, Path)):
        source = [source]
    result = []
    for name in source:
        if not isinstance(name, (str, Path)) or str(name).startswith(("http://", "https://")):
            raise ValueError("Static caching requires local dataset files")
        base, spec = str(name), None
        if allow_slice and "@" in base:
            base, spec = base.rsplit("@", 1)
        path = Path(base).resolve()
        digest = hashlib.sha256()
        for part in (path, Path(f"{path}-wal")):
            if part == path or part.is_file():
                with part.open("rb") as stream:
                    while chunk := stream.read(1 << 20):
                        digest.update(chunk)
        record = {"path": str(path), "sha256": digest.hexdigest()}
        if spec is not None:
            record["slice"] = spec
        result.append(record)
    return result


def fingerprint(options):
    payload = json.dumps(options, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(payload.encode()).hexdigest()


class HalfEdgeWriter:
    """Pack many frames per file, retaining full shifts for far unwrapped images."""
    def __init__(self, directory, max_pairs=262144):
        self.directory = Path(directory)
        self.max_pairs = max_pairs
        self._parts = []
        self._size = 0
        self._shard = 0

    def append(self, pairs):
        block = np.column_stack((pairs.i, pairs.j, pairs.offsets))
        self._parts.append(block)
        start = self._size
        self._size += len(block)
        pointer = (self._shard, start, self._size)
        if self._size >= self.max_pairs or len(self._parts) >= 1024:
            self.flush()
        return pointer

    def flush(self):
        if self._parts:
            array = np.concatenate(self._parts)
            if array.size and array.min() > -(2**31) and array.max() < 2**31:
                array = array.astype(np.int32)
            np.save(self.directory / f"pairs-{self._shard}.npy", array, allow_pickle=False)
            self._parts.clear()
            self._size = 0
            self._shard += 1


@lru_cache(maxsize=4)
def _shard(path):
    return np.load(path, mmap_mode="r", allow_pickle=False)


def read_half_edges(directory, pointer):
    shard, start, stop = pointer
    return _shard(Path(directory) / f"pairs-{shard}.npy")[start:stop]
