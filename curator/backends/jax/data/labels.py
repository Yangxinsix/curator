"""Normalize observed ASE labels and assemble padded, block-local targets."""

import numpy as np
from ase.calculators.calculator import PropertyNotImplementedError


PROBES = "energy_hessian_probe_vectors"
PROJECTED = "energy_hessian_projected"
HESSIAN = "energy_hessian"
GRAPH_SHAPES = {"energy": (), "stress": (6,), "virial": (6,)}
ATOM_SHAPES = {"forces": (3,), "atomic_energy": (), "atomic_charge": ()}
ALIASES = {"atomic_energy": "energies", "atomic_charge": "charges"}
SUPPORTED = (*GRAPH_SHAPES, *ATOM_SHAPES, HESSIAN, PROJECTED)


def _source(atoms, key):
    if key in atoms.info:
        return atoms.info[key]
    return atoms.arrays.get(key)


def _array(key, value, n):
    value = np.asarray(value, dtype=float)
    if key in ("stress", "virial") and value.size == 9:
        value = value.reshape(-1)[[0, 4, 8, 5, 2, 1]]
    if key in GRAPH_SHAPES:
        shape = GRAPH_SHAPES[key]
    elif key in ATOM_SHAPES:
        shape = (n, *ATOM_SHAPES[key])
    elif key == HESSIAN:
        shape = (n, 3, n, 3)
    else:
        shape = (-1, n, 3)
    try:
        return value.reshape(shape)
    except ValueError as exc:
        raise ValueError(f"Invalid {key} shape {value.shape}, expected {shape}") from exc


def read_labels(atoms):
    """Retain partial NaNs for component masks and omit entirely absent fields."""
    fields = {}
    if atoms.calc is not None:
        for key, getter in (
            ("energy", atoms.get_potential_energy),
            ("forces", lambda: atoms.get_forces(apply_constraint=False)),
            ("stress", lambda: atoms.get_stress(apply_constraint=False)),
        ):
            try:
                fields[key] = getter()
            except PropertyNotImplementedError:
                pass
        for key, alias in ALIASES.items():
            if alias in atoms.calc.results:
                fields[key] = atoms.calc.results[alias]

    targets = {}
    for prefix in ("", "teacher_"):
        for key in SUPPORTED:
            name = prefix + key
            value = fields[name] if name in fields else _source(atoms, name)
            if value is None and key in ALIASES:
                value = _source(atoms, prefix + ALIASES[key])
            if value is not None:
                values = _array(key, value, len(atoms))
                if np.isfinite(values).any():
                    targets[name] = values.item() if not values.ndim else values
        if prefix + "stress" in targets:
            volume = float(atoms.cell.volume)
            if not np.isfinite(volume) or volume <= 0:
                raise ValueError("A stress label requires a nonzero cell volume")
            targets.setdefault(prefix + "virial", -targets[prefix + "stress"] * volume)

    probes = None
    for name in (PROBES, "teacher_" + PROBES):
        values = _source(atoms, name)
        if values is None:
            continue
        vectors = _array(PROBES, values, len(atoms))
        if not len(vectors) or not np.isfinite(vectors).all():
            raise ValueError("Hessian probes must be nonempty and finite")
        if probes is not None and not np.array_equal(vectors, probes):
            raise ValueError("Conflicting Hessian probe vectors")
        probes = vectors
    return targets, probes


def collate_labels(frames, capacity, dtype, *, target_keys=(), num_probes=None, include_extra_labels=True):
    """Hessians are block diagonal. Probes share the leading dimension.

    Explicit projection keeps the batch signature stable and avoids allocating
    dense Hessian blocks for unrelated objectives, including metrics-only runs.
    """
    keys = set(target_keys)
    if include_extra_labels:
        keys.update(("energy", "forces"))
        for frame in frames:
            keys.update(frame.targets)
    use_probes = include_extra_labels or PROJECTED in keys or "teacher_" + PROJECTED in keys
    counts = set() if num_probes is None else {num_probes}
    if use_probes:
        for frame in frames:
            if frame.probes is not None:
                counts.add(len(frame.probes))
            for key in (PROJECTED, "teacher_" + PROJECTED):
                if key in keys and key in frame.targets:
                    counts.add(len(frame.targets[key]))
                    if frame.probes is None:
                        raise ValueError(f"{key} requires {PROBES}")
    if len(counts) > 1 or (counts and min(counts) < 1):
        raise ValueError("All Hessian labels in a batch require the same positive probe count")
    probes = next(iter(counts), 0)
    g, a = capacity.graphs, capacity.atoms
    shapes = {
        **{key: (g, *tail) for key, tail in GRAPH_SHAPES.items()},
        **{key: (a, *tail) for key, tail in ATOM_SHAPES.items()},
        HESSIAN: (a, 3, a, 3), PROJECTED: (probes, a, 3),
    }
    targets, masks = {}, {}
    for key in sorted(keys):
        base = key.removeprefix("teacher_")
        if base not in shapes:
            raise ValueError(f"Unsupported JAX label {key}")
        if base == PROJECTED and not probes:
            raise ValueError("Specify num_probes to pad an unlabeled projected Hessian batch")
        targets[key] = np.zeros(shapes[base], dtype)
        masks[key] = np.zeros(g, bool)

    result = {"targets": targets, "masks": masks}
    if use_probes and probes:
        result[PROBES] = np.zeros((probes, a, 3), dtype)
    start = 0
    for i, frame in enumerate(frames):
        nodes = slice(start, start + len(frame.numbers))
        if use_probes and frame.probes is not None:
            result[PROBES][:, nodes] = frame.probes
        for key, value in frame.targets.items():
            if key not in keys or not np.isfinite(value).any():
                continue
            base = key.removeprefix("teacher_")
            if base == HESSIAN:
                targets[key][nodes, :, nodes, :] = value
            elif base == PROJECTED:
                targets[key][:, nodes] = value
            else:
                targets[key][nodes if base in ATOM_SHAPES else i] = value
            masks[key][i] = True
        start = nodes.stop
    return result
