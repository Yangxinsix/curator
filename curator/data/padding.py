"""Isolated dummy graphs for flat batches, adapted from curator-velm@021f44e."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from math import isfinite

import torch

from curator.core.batching import Bucket, smallest_bucket
from . import properties as p
from .atoms_data import is_atomwise_target


_NODE = {p.node_embedding, p.node_vect, p.domain_atom, p.atomic_charge}
_EDGE = {p.edge_idx, p.edge_forces, "_cell_shift"}
_GRAPH = {p.domain, p.total_charge, p.dipole, p.total_magmom, "weight", "domain_weight"}


def _append(value, count, fill=0):
    if not count:
        return value
    return torch.cat((value, value.new_full((count, *value.shape[1:]), fill)))


def _extent(key, graphs, atoms, edges):
    if key in _NODE or key in p._NODE_FIELDS or is_atomwise_target(key):
        return atoms
    if key in _EDGE or key in p._EDGE_FIELDS:
        return edges
    if key in _GRAPH or key in p._GRAPH_FIELDS:
        return graphs
    return None


def prepare_padded_edges(data, cutoff):
    """Keep dummy loops finite before direction normalization and differentiation.

    Supply both edge differences and Cartesian cell displacements, covering
    PairwiseDistance in either its edge or coordinate differentiation mode.
    """
    if not isfinite(cutoff) or cutoff <= 0:
        raise ValueError("cutoff must be finite and positive")
    mask = data["edge_mask"][:, None]
    pos, edge = data[p.positions], data[p.edge_idx]
    offset = pos.new_tensor([float(cutoff) + 1.0, 0.0, 0.0])
    shifts, diff = data.get(p.cell_displacements), data.get(p.edge_diff)
    delta = pos[edge[:, 1]] - pos[edge[:, 0]]
    if diff is None and "_cell_shift" in data and p.cell in data:
        # Preserve Native precision when very large image translations
        # nearly cancel unwrapped coordinates in a float32 input.
        cell = data[p.cell].reshape(-1, 3, 3)[data[p.image_idx][edge[:, 0]]]
        cartesian = torch.einsum("ei,eij->ej", data["_cell_shift"].double(), cell.double())
        diff = (pos[edge[:, 1]].double() - pos[edge[:, 0]].double() + cartesian).to(pos)
        shifts = cartesian.to(pos)
    if shifts is None:
        shifts = (diff - delta).detach() if diff is not None else torch.zeros_like(delta)
    if diff is None:
        diff = delta + shifts
    # A masked DDP replica can have arbitrary non-self edges. Cancel even
    # unwrapped coordinate differences before adding the safe offset.
    data[p.cell_displacements] = torch.where(mask, shifts, offset - delta.detach())
    data[p.edge_diff] = torch.where(mask, diff, offset)
    if p.edge_dist in data:
        dist = data[p.edge_dist]
        data[p.edge_dist] = torch.where(mask.reshape_as(dist), dist, offset[0])
    return data


def micro_pad(batch, atom_multiple=64, edge_multiple=512, *, buckets=None, cutoff=5.0):
    """Pad a collated batch, including labels, without changing physical edges.

    Explicit buckets reserve a final graph and an endpoint at every shape.
    Without buckets, retain v2's round-to-multiple behavior, including the
    no-op when both dimensions already fit. Labels use the same padded storage
    at the top level and under targets. Validity is True on real observations.
    """
    if "node_mask" in batch or "edge_mask" in batch:
        raise ValueError("Batch already has a node or edge mask")
    if p.edge_idx not in batch:
        raise ValueError("Micro-padding requires precomputed edge_idx")
    if any("energy_hessian" in key for key in batch):
        raise ValueError("Micro-padding does not support Hessian targets")

    g, n, e = batch[p.n_atoms].numel(), len(batch[p.Z]), len(batch[p.edge_idx])
    if not g or not n:
        raise ValueError("Cannot pad an empty batch")
    if buckets is None:
        if atom_multiple < 1 or edge_multiple < 1:
            raise ValueError("Atom and edge multiples must be positive")
        pad_e = (-e) % edge_multiple
        pad_n = (-n) % atom_multiple
        if pad_e and not pad_n:
            pad_n = atom_multiple
        if not pad_n:
            return dict(batch)
        size = Bucket(g + 1, n + pad_n, e + pad_e)
    else:
        size = smallest_bucket(buckets, g, n, e)
    dg, dn, de = size.graphs - g, size.atoms - n, size.edges - e

    data = dict(batch)
    targets = batch.get("targets", {})
    for key, value in batch.items():
        if not torch.is_tensor(value) or not value.ndim or key in targets:
            continue
        if key in (p.n_atoms, p.n_pairs):
            data[key] = _append(value, dg)
            data[key][-1] = dn if key == p.n_atoms else de
        elif key == p.image_idx:
            data[key] = _append(value, dn, size.graphs - 1)
        elif key == p.edge_idx:
            data[key] = _append(value, de, n)
        elif key == "_edge_ptr":
            data[key] = _append(value, dn, size.edges)
        elif key == p.cell:
            eye = torch.eye(3, device=value.device, dtype=value.dtype)
            cells = torch.cat((value.reshape(g, 3, 3), eye.expand(dg, 3, 3)))
            data[key] = cells.reshape(-1, *value.shape[1:])
        elif key == p.pbc:
            data[key] = _append(value.reshape(g, 3), dg).reshape(-1, *value.shape[1:])
        elif key in (p.Z, p.atomic_types, p.domain, p.domain_atom):
            # Keep dummy lookups inside the domain and species tables.
            extra = dg if key == p.domain else dn
            data[key] = torch.cat((value, value[:1].expand(extra, *value.shape[1:])))
        else:
            count = _extent(key, dg, dn, de)
            if count is not None:
                data[key] = _append(value, count)

    if "targets" in batch:
        padded = {}
        for key, value in targets.items():
            count = _extent(key, dg, dn, de)
            padded[key] = _append(value, dg if count is None else count)
        data["targets"] = padded
        data.update(padded)
    if "masks" in batch:
        data["masks"] = {k: _append(v, dg) for k, v in batch["masks"].items()}
    for key in ("task", "meta"):
        if key in batch:
            data[key] = list(batch[key]) + [batch[key][0] if key == "task" else None] * dg

    mask = batch.get("graph_mask")
    if mask is None:
        mask = data[p.image_idx].new_ones(g, dtype=torch.bool)
    data["graph_mask"] = _append(mask.reshape(g), dg)
    data["node_mask"] = data["graph_mask"][data[p.image_idx]]
    data["edge_mask"] = data["node_mask"][data[p.edge_idx][:, 0]]
    return prepare_padded_edges(data, cutoff)


def physical_batch(data):
    """Return physical-prefix views for inspection outside a compiled model.

    This eager helper reads masks on the host. Training keeps the full shapes.
    """
    if "node_mask" not in data:
        return data
    counts = []
    for key in ("graph_mask", "node_mask", "edge_mask"):
        mask = data[key]
        count = int(mask.sum())
        if not mask[:count].all():
            raise ValueError("physical_batch requires prefix-packed observations")
        counts.append(count)
    g, n, e = counts
    physical = dict(data)
    for key, value in data.items():
        if not torch.is_tensor(value) or not value.ndim:
            continue
        if key in (p.cell, p.pbc):
            width = 9 if key == p.cell else 3
            physical[key] = value.reshape(-1, width)[:g].reshape(-1, *value.shape[1:])
        elif key == "_edge_ptr":
            physical[key] = value[:n + 1]
        else:
            count = _extent(key, g, n, e)
            if count is not None:
                physical[key] = value[:count]
    for key in ("task", "meta"):
        if key in data:
            physical[key] = data[key][:g]
    if "masks" in data:
        physical["masks"] = {k: v[:g] for k, v in data["masks"].items()}
    if "targets" in data:
        physical["targets"] = {}
        for key, value in data["targets"].items():
            count = _extent(key, g, n, e)
            physical["targets"][key] = value[:g if count is None else count]
            if data.get(key) is value:
                physical[key] = physical["targets"][key]
    for key in ("graph_mask", "node_mask", "edge_mask"):
        physical.pop(key)
    return physical


@dataclass
class PaddedCollate:
    collate_fn: Callable
    atom_multiple: int = 64
    edge_multiple: int = 512
    buckets: Sequence | None = None
    cutoff: float = 5.0

    def __call__(self, samples):
        return micro_pad(
            self.collate_fn(samples), self.atom_multiple, self.edge_multiple,
            buckets=self.buckets, cutoff=self.cutoff,
        )
