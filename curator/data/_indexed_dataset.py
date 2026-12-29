"""Static split indexing, with optional compact CPU neighbor lists."""
from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from torch.utils.data import Dataset

from curator.core.index import HalfEdgeWriter, fingerprint, read_half_edges
from curator.core.statistics import TrainingStatistics
from curator.core.topology import expand_half_edges, neighbor_order
from ._neighborlist import NativeNeighborList
from . import properties as p
from .atoms_data import AtomsData, get_sample_atoms, split_atoms_targets

logger = logging.getLogger(__name__)


class PortableNativeNeighborList(NativeNeighborList):
    """Apply the same optional CPU neighbor cap as the JAX data reader."""

    def _limit_neighbors(self, edge_info):
        edges = edge_info[p.edge_idx]
        delta = edge_info[p.edge_diff]
        keep = neighbor_order(edges.cpu().numpy(), delta.detach().cpu().numpy(), self.max_neighbors)
        selected = torch.as_tensor(keep, dtype=torch.long, device=edges.device)
        return {k: v[selected] for k, v in edge_info.items()}


def fetch_many(dataset, ids):
    get_many = getattr(dataset, "__getitems__", None)
    return get_many(ids) if get_many else [dataset[i] for i in ids]


def _half_pairs(atoms, transform):
    from curator.native import neighbor_pairs

    pos = atoms[p.positions].detach().numpy()
    cell = atoms.get(p.cell)
    pbc = atoms.get(p.pbc)
    return neighbor_pairs(pos, transform.cutoff,
                          cell=None if cell is None else cell.detach().numpy(),
                          pbc=None if pbc is None else pbc.reshape(3).tolist(),
                          num_threads=transform.num_threads)


def _edge_count(atoms, transform, writer):
    if writer is not None:
        pairs = _half_pairs(atoms, transform)
        n = 2 * pairs.count
        if transform.symmetrize_edges and transform.max_neighbors is not None:
            # Completing a capped graph can add neighbors to full rows. Use
            # exactly the replay policy when reserving static bucket capacity.
            half = np.column_stack((pairs.i, pairs.j, pairs.offsets))
            graph = dict(atoms)
            _attach_edges(graph, half, transform)
            n = len(graph[p.edge_idx])
        elif transform.max_neighbors is not None:
            counts = np.bincount(np.concatenate((pairs.i, pairs.j)))
            n = int(np.minimum(counts, transform.max_neighbors).sum())
        return n, writer.append(pairs)
    if p.edge_idx in atoms:
        return len(atoms[p.edge_idx]), None
    if p.n_pairs in atoms:
        return int(atoms[p.n_pairs]), None
    if transform is not None:
        return int(transform(dict(atoms))[p.n_pairs]), None
    return None, None


def _attach_edges(atoms, half, transform):
    """Rebuild geometry from the current inputs without caching Cartesian data."""
    edges, shifts = expand_half_edges(half[:, 0], half[:, 1], half[:, 2:], atoms[p.positions])
    edges, shifts = torch.from_numpy(edges), torch.from_numpy(shifts)
    pos = atoms[p.positions]
    cell = atoms.get(p.cell)
    offset = (shifts.double() @ cell.double() if cell is not None
              else pos.new_zeros((len(shifts), 3)))
    diff = pos[edges[:, 1]].double() - pos[edges[:, 0]].double() + offset
    graph = {p.edge_idx: edges, "_cell_shift": shifts,
             p.edge_diff: diff.to(pos.dtype), p.cell_displacements: offset.to(pos.dtype)}
    # Reuse exactly the ordering policy of the corresponding uncached transform.
    graph = transform._limit_neighbors(graph)
    if transform.symmetrize_edges:
        graph = transform._symmetrize_edges(graph)
    atoms.update(graph)
    atoms[p.n_pairs] = torch.tensor([len(atoms[p.edge_idx])])
    if transform.requires_grad:
        atoms[p.edge_diff].requires_grad_()


def scan(dataset, transform=None, *, ids=None, split="train", writer=None, index=False):
    """One pass per split, accumulating numeric statistics only for training."""
    stats = TrainingStatistics() if split == "train" else None
    rows = []
    for start in range(0, len(dataset), 64):
        batch = fetch_many(dataset, list(range(start, min(start + 64, len(dataset)))))
        for i, sample in enumerate(batch, start):
            atoms = get_sample_atoms(sample)
            numbers = atoms.get(p.Z)
            if numbers is None:  # Custom datasets may provide scalar targets only.
                numbers = torch.zeros(int(atoms[p.n_atoms]), dtype=torch.long)
            targets = (sample.normalized_targets() if isinstance(sample, AtomsData)
                       else split_atoms_targets(sample)[1])
            edges, pointer = _edge_count(atoms, transform, writer)
            if stats is not None:
                stats.update(numbers, targets, edges or 0)
            if index:
                pbc = atoms.get(p.pbc)
                observed = {k: int(torch.isfinite(v).sum()) for k, v in targets.items() if v is not None}
                meta = sample.get("meta") or {}
                rows.append(dict(id=ids[i], n_atoms=len(numbers), n_edges=edges,
                                 pbc=[False] * 3 if pbc is None else pbc.reshape(3).tolist(),
                                 elements=sorted(set(numbers.tolist())),
                                 labels=sorted(k for k, count in observed.items() if count),
                                 valid_counts=observed, weight=float(sample.get("weight", 1.0)),
                                 pbc_source=meta.get("pbc_source"), pairs=pointer))
    if writer is not None:
        writer.flush()
    return stats, rows


class IndexedDataset(Dataset):
    """Subset-order metadata and optional raw-sample to graph conversion."""
    def __init__(self, dataset, directory, transform):
        self.dataset = dataset
        self.directory = directory
        self.transform = transform
        content = json.loads((directory / "index.json").read_text(encoding="utf-8"))
        self.frames = content["frames"]
        if len(self.frames) != len(dataset):
            raise ValueError(f"Frame count mismatch in {directory}")
        self.stats = (TrainingStatistics.from_dict(content["statistics"])
                      if content["statistics"] is not None else None)

    def __len__(self):
        return len(self.frames)

    def get_n_atoms(self, idx):
        return self.frames[idx]["n_atoms"]

    def get_n_edges(self, idx):
        count = self.frames[idx]["n_edges"]
        if count is None:
            raise ValueError("An edge budget requires a neighbor list or a cutoff")
        return count

    def get_pbc(self, idx):
        return tuple(self.frames[idx]["pbc"])

    def __getitem__(self, idx):
        return self.__getitems__([idx])[0]

    def __getitems__(self, ids):
        samples = fetch_many(self.dataset, ids)
        if self.transform is not None:
            for sample, i in zip(samples, ids):
                pairs = read_half_edges(self.directory, self.frames[i]["pairs"])
                _attach_edges(get_sample_atoms(sample), pairs, self.transform)
        return samples


def index_dataset(dataset, root, options, transform):
    """Publish the index with its complete shards in a single directory rename."""
    root = Path(root)
    root.mkdir(exist_ok=True, parents=True)
    directory = root / fingerprint(options)
    if not directory.is_dir():
        start = time.perf_counter()
        with TemporaryDirectory(dir=root) as tmp:
            writer = HalfEdgeWriter(tmp) if options["cache_topology"] else None
            stats, frames = scan(dataset, transform, ids=options["ids"], split=options["split"],
                                 writer=writer, index=True)
            manifest = dict(options=options, frames=frames,
                            statistics=stats.to_dict() if stats is not None else None)
            (Path(tmp) / "index.json").write_text(
                json.dumps(manifest, allow_nan=False), encoding="utf-8")
            try:
                Path(tmp).rename(directory)
            except OSError:
                if not (directory / "index.json").is_file():  # Another rank may have won.
                    raise
        logger.info("Built %s cache in %.3fs (%d bytes): %s", options["split"],
                    time.perf_counter() - start,
                    sum(f.stat().st_size for f in directory.iterdir()), directory)
    else:
        logger.info("Reusing %s cache: %s", options["split"], directory)
    return IndexedDataset(dataset, directory, transform if options["cache_topology"] else None)
