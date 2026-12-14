"""Read ASE structures and inspect stored labels without running calculators."""

from array import array
from collections import Counter
from collections.abc import Iterator
from contextlib import closing
from io import StringIO
from itertools import islice
from numbers import Integral
from os import PathLike, fspath
from pathlib import Path

import numpy as np
from ase import Atoms
from ase.io import iread, read
from ase.io.extxyz import XYZError
from ase.io.formats import get_compression, open_with_compression, parse_filename


def _xyz_chunks(stream):
    # ASE's generic reader indexes the entire file before yielding any frames.
    # Frame one chunk at a time, leaving all property parsing to ASE.
    lines = iter(stream.readline, "")
    while True:
        position = stream.tell()
        header = next(lines, None)
        if header is None:
            return
        if not header.strip():
            continue
        n = int(header)
        if n < 0:
            raise ValueError("Negative atom count")
        body = list(islice(lines, n + 1))
        if len(body) != n + 1:
            raise ValueError("Incomplete XYZ frame")
        yield position, header + "".join(body)


def _xyz_frames(path: str, selection: slice) -> Iterator[Atoms]:
    bounds = selection.start, selection.stop, selection.step
    with open_with_compression(path) as stream:
        chunks = _xyz_chunks(stream)
        if any(n is not None and n < 0 for n in bounds):
            # Negative bounds need the length. Store file positions, never Atoms.
            offsets = array("Q", (position for position, _ in chunks))
            for i in range(len(offsets))[selection]:
                stream.seek(offsets[i])
                _, chunk = next(_xyz_chunks(stream))
                yield read(StringIO(chunk), format="extxyz", parallel=False)
        else:
            for _, chunk in islice(chunks, *bounds):
                yield read(StringIO(chunk), format="extxyz", parallel=False)


def iter_frames(data) -> Iterator[Atoms]:
    """Yield one structure at a time from Atoms, paths, or an ordered iterable.

    Each path can end in @index or @start:stop:step. Indices in the resulting
    sequence are zero-based after slicing and concatenation.
    """
    if isinstance(data, Atoms):
        yield data
    elif isinstance(data, (str, PathLike)):
        path, index = parse_filename(fspath(data))
        if isinstance(index, str):
            raise ValueError(f"Invalid frame index in {data!r}")
        if isinstance(index, int):
            index = slice(index, None if index == -1 else index + 1)
        index = index or slice(None)
        if index.step == 0:
            raise ValueError("Frame slice step cannot be zero")
        if Path(get_compression(path)[0]).suffix.lower() in {".xyz", ".extxyz"}:
            try:
                yield from _xyz_frames(path, index)
            except (ValueError, XYZError) as exc:
                raise ValueError(f"Invalid XYZ data in {path}: {exc}") from exc
        else:
            yield from iread(path, index=index, parallel=False)
    else:
        for item in data:
            if not isinstance(item, (Atoms, str, PathLike)):
                raise TypeError("Expected Atoms or a trajectory path")
            yield from iter_frames(item)


def _label_status(value, shapes):
    if value is None:
        return "missing"
    try:
        array = np.asarray(value, dtype=float)
    except (TypeError, ValueError):
        return "invalid"
    if array.shape not in shapes or not np.isfinite(array).all():
        return "invalid"
    return "valid"


def inspect_dataset(data, *, limit=100) -> dict:
    """Summarize up to limit selected frames, or all of them for limit=None.

    All counts refer to the inspected sequence. A prefix stops at the limit
    without checking for further frames. Labels must have the expected shape
    and all finite components. No attached calculator is asked to compute.
    """
    if limit is not None:
        if isinstance(limit, bool) or not isinstance(limit, Integral) or limit < 1:
            raise ValueError("limit must be a positive integer or None")
        limit = int(limit)
    elements = Counter()
    pbc = Counter()
    labels = {
        name: {"valid": 0, "missing": 0, "invalid": 0}
        for name in ("energy", "forces", "stress")
    }
    count = total = 0
    smallest = largest = None
    with closing(iter_frames(data)) as frames:
        for atoms in islice(frames, limit):
            count += 1
            n = len(atoms)
            total += n
            smallest = n if smallest is None else min(smallest, n)
            largest = n if largest is None else max(largest, n)
            elements.update(atoms.symbols)
            pbc["".join("T" if periodic else "F" for periodic in atoms.pbc)] += 1
            stored = getattr(atoms.calc, "results", {})
            if stored and hasattr(atoms.calc, "check_state") and atoms.calc.check_state(atoms):
                # A caller may have changed positions or cell since the last calculation.
                stored = {}
            for name, shapes in (
                ("energy", ((), (1,))),
                ("forces", ((n, 3),)),
                ("stress", ((6,), (3, 3), (9,))),
            ):
                value = stored.get(name, atoms.info.get(name, atoms.arrays.get(name)))
                labels[name][_label_status(value, shapes)] += 1

    return {
        "ok": True,
        "status": "completed",
        "num_structures": count,
        "scope": "prefix" if count == limit else "all",
        "limit": limit,
        "atoms": {
            "total": total, "min": smallest, "max": largest,
            "mean": total / count if count else None,
        },
        "elements": dict(sorted(elements.items())),
        "pbc": dict(sorted(pbc.items())),
        "labels": labels,
    }
