"""Ordered, read-only access to ASE shards and Curator SQLite frames."""

from bisect import bisect_right
from contextlib import ExitStack, contextmanager
import json
from pathlib import Path
import sqlite3
import warnings

import numpy as np
from ase import Atoms
from ase.io import read
from ase.io.trajectory import TrajectoryReader

from curator.core.index import file_fingerprint, fingerprint


def check_geometry(atoms):
    """Reject invalid coordinates before passing them to the native cell list."""
    if not len(atoms) or np.any((atoms.numbers < 1) | (atoms.numbers > 118)):
        raise ValueError("JAX requires nonempty frames with atomic numbers 1..118")
    if not np.isfinite(atoms.positions).all() or not np.isfinite(atoms.cell.array).all():
        raise ValueError("JAX requires finite positions and cell vectors")


def paths(source):
    """Normalize local paths but leave ASE's optional @start:stop:step intact."""
    if isinstance(source, (str, Path)):
        source = [source]
    if not isinstance(source, (tuple, list)) or not source:
        raise ValueError("Expected one or more local dataset paths")
    if not all(isinstance(p, (str, Path)) and str(p) for p in source):
        raise ValueError("Invalid dataset path")
    return [str(Path(p).expanduser()) for p in source]


def dataset_sha256(source):
    """Preserve the original v1 digest for one unsliced file.

    Ordered shard identities include slices and content, but no local paths.
    Independent split sources are named to disambiguate their role.
    """
    if isinstance(source, dict):
        return fingerprint({k: dataset_sha256(v) for k, v in source.items() if v is not None})
    records = file_fingerprint(paths(source), allow_slice=True)
    if len(records) == 1 and "slice" not in records[0]:
        return records[0]["sha256"]
    return fingerprint([{k: v for k, v in row.items() if k != "path"} for row in records])


class _SQLite:
    """Decode only numeric Curator columns. No Torch or Lightning imports."""

    def __init__(self, connection):
        self.connection = connection
        self.size = connection.execute("SELECT count(*) FROM data").fetchone()[0]
        info = {}
        if connection.execute("SELECT 1 FROM sqlite_master WHERE name='info'").fetchone():
            info = dict(connection.execute("SELECT key,value FROM info"))
        version = int(info.get("schema.version", 1))
        if version == 1:
            warnings.warn("Legacy scalar SQLite pbc can only represent all axes on or off",
                          stacklevel=2)
        elif version != 2:
            raise ValueError(f"Unsupported SQLite schema version {version}")
        extras = json.loads(info.get("schema.extra_columns", "{}"))
        self.dtypes = {key: spec.get("dtype", "float32") for key, spec in extras.items()}

    def __len__(self):
        return self.size

    def __getitem__(self, i):
        cursor = self.connection.execute("SELECT * FROM data WHERE id=?", (int(i),))
        values = cursor.fetchone()
        if values is None:
            raise KeyError(f"Missing SQLite frame {i}")
        row = {k[0]: value for k, value in zip(cursor.description, values) if value is not None}
        numbers = np.frombuffer(row.pop("atomic_numbers"), dtype="<i4")
        positions = np.frombuffer(row.pop("positions"), dtype="<f4").reshape(len(numbers), 3)
        cell = None
        if "cell" in row:
            cell = np.frombuffer(row.pop("cell"), dtype="<f4").reshape(3, 3)
        pbc = row.pop("pbc", cell is not None)
        if isinstance(pbc, bytes):
            pbc = np.frombuffer(pbc, dtype=bool)
            if pbc.size == 1:
                pbc = pbc.item()
        else:
            pbc = bool(pbc)
        atoms = Atoms(numbers=numbers, positions=positions, cell=cell, pbc=pbc)
        for key, value in row.items():
            if key == "id":
                continue
            if isinstance(value, bytes):
                dtype = np.dtype(self.dtypes.get(key, "float32")).newbyteorder("<")
                if dtype.kind not in "fiub":
                    raise ValueError(f"Unsupported SQLite dtype for {key}: {dtype}")
                value = np.frombuffer(value, dtype=dtype)
            atoms.info[key] = value
        return atoms


def _open(path, stack):
    if path.suffix == ".traj":
        source = TrajectoryReader(str(path))
        stack.callback(source.close)
        return source
    if path.suffix in (".sqlite", ".sqlite3"):
        conn = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)
        stack.callback(conn.close)
        return _SQLite(conn)
    return read(path, index=":")


def _indices(size, spec):
    if not spec:
        return range(size)
    if ":" not in spec:
        return [range(size)[int(spec)]]
    return range(size)[slice(*(int(i) if i else None for i in spec.split(":")))]


@contextmanager
def open_sources(source):
    """Use cumulative lengths for global frame ids without loading every .traj frame."""
    with ExitStack() as stack:
        parts, ends = [], []
        total = 0
        for path in paths(source):
            base, spec = path.rsplit("@", 1) if "@" in path else (path, None)
            frames = _open(Path(base), stack)
            indices = _indices(len(frames), spec)
            parts.append((frames, indices))
            total += len(indices)
            ends.append(total)

        def frame_at(i):
            if not 0 <= i < total:
                raise IndexError(f"Invalid dataset frame id {i}")
            shard = bisect_right(ends, i)
            frames, indices = parts[shard]
            return frames[indices[i - (ends[shard - 1] if shard else 0)]]

        yield total, frame_at
