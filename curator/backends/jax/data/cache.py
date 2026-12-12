"""Host-side caching with Curator's content keys and memory-mapped half pairs."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from curator.core.index import HalfEdgeWriter, fingerprint, read_half_edges
from curator.core.topology import expand_half_edges
from .sources import check_geometry


def _options(digest, ids, domain, topology):
    # Host geometry is float64 for text/trajectory input even when training at
    # lower precision. Keep label and precision semantics distinct from Torch.
    return dict(version=1, backend="jax", dataset_sha256=digest, ids=ids, domain=domain,
                topology=topology, ordering="numpy-stable-v1", geometry_dtype="float64",
                units={"energy": "eV", "positions": "Angstrom", "forces": "eV/Angstrom"})


def _geometry(atoms, half, topology):
    return expand_half_edges(half[:, 0], half[:, 1], half[:, 2:], atoms.positions,
                             atoms.cell.array, topology.get("max_neighbors"))


def load_cached_frames(root, digest, subset, ids, domain, topology, frame_at, make_frame):
    """Read labels in requested order. Search once per immutable topology key."""
    from curator.native import neighbor_pairs

    options = dict(_options(digest, ids, domain, topology), split=subset)
    root = Path(root).expanduser()
    root.mkdir(parents=True, exist_ok=True)
    directory = root / fingerprint(options)
    index = directory / "index.json"
    frames = []
    if index.is_file():
        manifest = json.loads(index.read_text(encoding="utf-8"))
        if manifest["options"] != options or len(manifest["frames"]) != len(ids):
            raise ValueError(f"Inconsistent topology index {index}")
        for i, row in zip(ids, manifest["frames"]):
            atoms = frame_at(i)
            half = read_half_edges(directory, row["pairs"])
            frames.append(make_frame(atoms, index=i, topology=_geometry(atoms, half, topology)))
        return frames

    with TemporaryDirectory(dir=root) as tmp:
        writer = HalfEdgeWriter(tmp)
        rows = []
        for i in ids:
            atoms = frame_at(i)
            check_geometry(atoms)
            pairs = neighbor_pairs(atoms.positions, topology["cutoff"], cell=atoms.cell.array, pbc=atoms.pbc)
            graph = expand_half_edges(pairs.i, pairs.j, pairs.offsets, atoms.positions,
                                      atoms.cell.array, topology["max_neighbors"])
            frame = make_frame(atoms, index=i, topology=graph)
            frames.append(frame)
            rows.append(dict(id=i, n_atoms=len(atoms), n_edges=len(frame.edges),
                             pbc=frame.pbc.tolist(), elements=np.unique(frame.numbers).tolist(),
                             weight=frame.weight, pairs=writer.append(pairs),
                             valid_counts={k: int(np.isfinite(v).sum()) for k, v in frame.targets.items()}))
        writer.flush()
        (Path(tmp) / "index.json").write_text(json.dumps(dict(options=options, frames=rows),
                                                         allow_nan=False), encoding="utf-8")
        try:
            Path(tmp).rename(directory)
        except OSError:
            if not index.is_file():
                raise
    return frames


def statistics_path(root, digest, train_ids, domain, topology):
    key = fingerprint(_options(digest, train_ids, domain, topology))
    return Path(root).expanduser() / f"statistics-{key}.json"
