"""Static host graphs. Only the connectivity is fixed during differentiation."""

from dataclasses import dataclass, field
from functools import partial
from numbers import Integral

import numpy as np
from ase.data import atomic_numbers

from curator.core.artifacts import read_json, write_json
from curator.core.splits import resolve_split
from curator.core.statistics import TrainingStatistics
from curator.core.topology import native_edges
from .labels import read_labels
from .sources import check_geometry, dataset_sha256, open_sources
from .cache import load_cached_frames


# FP32 periodic coordinates are packed in a nearby image before casting.
# Keep this independent of the raw geometry and integer topology cache.
PERIODIC_PACKING_VERSION = 2


def total_charge(atoms):
    """Read an immutable charge value from an ASE scalar or single-element array."""
    charge = float(np.asarray(atoms.info.get("total_charge", 0.)).item())
    if not np.isfinite(charge):
        raise ValueError("total_charge must be finite")
    return charge


@dataclass
class Frame:
    numbers: np.ndarray
    positions: np.ndarray
    cell: np.ndarray
    pbc: np.ndarray
    edges: np.ndarray
    shifts: np.ndarray
    targets: dict
    weight: float
    domain_id: int = 0
    domain_weight: float = 1.
    index: int = -1
    probes: np.ndarray | None = None
    total_charge: float = 0.
    # A direct constructor or dataclasses.replace requests a full FP32 check.
    _shortest_edge: float = field(init=False, default=0., repr=False, compare=False)

    @classmethod
    def from_atoms(cls, atoms, cutoff, max_neighbors=None, *, domain_id=0, domain_weight=1.,
                   index=-1, topology=None, include_labels=True):
        if topology is None:
            check_geometry(atoms)
        targets, probes = read_labels(atoms) if include_labels else ({}, None)
        charge = total_charge(atoms)
        weight = float(np.asarray(atoms.info.get("weight", 1.0)).item()) if include_labels else 1.
        if not np.isfinite(weight) or weight < 0:
            raise ValueError("Frame weight must be finite and nonnegative")
        if not np.isfinite(domain_weight) or domain_weight < 0:
            raise ValueError("Domain weight must be finite and nonnegative")
        pos, cell = atoms.positions, atoms.cell.array
        if topology is None:
            edges, shifts = native_edges(pos, cell, atoms.pbc, cutoff, max_neighbors)
        else:
            edges, shifts = topology
        if np.max(np.abs(shifts), initial=0) > np.iinfo(np.int32).max:
            raise OverflowError("JAX integer cell shifts must fit int32")
        vectors = pos[edges[:, 1]] - pos[edges[:, 0]] + shifts @ cell
        shortest = float(np.min(np.linalg.norm(vectors, axis=1), initial=np.inf))
        if shortest == 0:
            raise ValueError("JAX cannot normalize zero-length edges")
        frame = cls(atoms.numbers, pos, cell, atoms.pbc, edges, shifts, targets, weight,
                    domain_id, domain_weight, index, probes, charge)
        frame._shortest_edge = shortest
        return frame


def read_frames(path, cutoff, max_neighbors=None, *, split_options=None, domain_id=0,
                domain_weight=1., indices=None, cache_dir=None, cache_topology=False,
                source_digest=None, domain_name="default", split_name="evaluation"):
    """Read selected frames in split order. Evaluation keeps the given order."""
    if max_neighbors is not None and (type(max_neighbors) is not int or max_neighbors < 1):
        raise ValueError("max_neighbors must be a positive integer")
    if cache_topology and not cache_dir:
        raise ValueError("data.cache_topology requires data.cache_dir")
    if cache_topology and source_digest is None:
        source_digest = dataset_sha256(path)
    make_frame = partial(Frame.from_atoms, cutoff=cutoff, max_neighbors=max_neighbors,
                         domain_id=domain_id, domain_weight=domain_weight)
    with open_sources(path) as (size, frame_at):
        if split_options is None:
            ids = range(size) if indices is None else list(indices)
            if any(isinstance(i, bool) or not isinstance(i, Integral) for i in ids):
                raise ValueError("Evaluation frame ids must be integers")
            splits = {"evaluation": list(map(int, ids))}
        else:
            if indices is not None:
                raise ValueError("Use either evaluation indices or training split options")
            splits = resolve_split(size, **split_options)
            if not splits["train"] or not splits["validation"]:
                raise ValueError("JAX training needs nonempty train and validation splits")
        frames = {}
        for subset, ids in splits.items():
            if subset == "test":
                continue
            if cache_topology:
                frames[subset] = load_cached_frames(
                    cache_dir, source_digest, split_name if subset == "evaluation" else subset,
                    ids, domain_name, dict(cutoff=cutoff, max_neighbors=max_neighbors), frame_at, make_frame,
                )
            else:
                frames[subset] = [make_frame(frame_at(i), index=i) for i in ids]
        return frames, splits


def species_number(species):
    if isinstance(species, str) and atomic_numbers.get(species, 0) > 0:
        return atomic_numbers[species]
    if str(species).isdigit() and 1 <= int(species) <= 118:
        return int(species)
    raise ValueError(f"Expected an element symbol or integer atomic number, got {species!r}")


def _atomic_references(value, stats):
    if value is None:
        return {}
    if value == "auto":
        return stats.reference("energy") or {}
    if not isinstance(value, dict):
        raise ValueError("atomic_energies must be 'auto', null, or a mapping by species")
    refs = {}
    for name, shift in value.items():
        z = species_number(name)
        if z in refs or not np.isfinite(float(shift)):
            raise ValueError(f"Duplicate or non-finite atomic_energies entry for {name!r}")
        refs[z] = float(shift)
    return refs


def statistics(train_frames, *, normalize, scale_forces, atomic_energies=None, cache=None):
    if cache is not None and cache.is_file():
        summary = read_json(cache)
        stats = TrainingStatistics.from_dict(summary)
    else:
        stats = TrainingStatistics()
        for frame in train_frames:
            # Teacher targets and Hessians are not observations for energy calibration.
            targets = {k: v for k, v in frame.targets.items() if k in ("energy", "forces")}
            stats.update(frame.numbers, targets, len(frame.edges))
        summary = stats.to_dict()
        if cache is not None:
            write_json(cache, summary, atomic=True)
    refs = _atomic_references(atomic_energies, stats)
    shift, scale = 0.0, 1.0
    if normalize:
        if "energy" in summary["moments"]:
            shift, scale = stats.scale_shift("energy", per_species_shift=refs)
        if scale_forces and "forces" in summary["moments"]:
            scale = stats.rms("forces") or 1.0
    calibration = dict(shift=shift, scale=scale, version=1)
    if refs:
        calibration["atomic_energies"] = [refs.get(z, 0.) for z in range(119)]
    return calibration, summary
