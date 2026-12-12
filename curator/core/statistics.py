"""Bounded-memory statistics shared by Torch and JAX data readers."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np


@dataclass
class DataContext:
    species: list[str] = field(default_factory=list)
    avg_num_neighbors: float | None = None
    head_scale_shift: dict[str, dict[str, float]] = field(default_factory=dict)
    head_species_scale: dict[str, dict[int, float]] = field(default_factory=dict)
    head_species_shift: dict[str, dict[int, float]] = field(default_factory=dict)


@dataclass
class _Moments:
    count: int = 0
    mean: float = 0.0
    m2: float = 0.0

    def update(self, values):
        n = values.size
        delta = float(values.mean()) - self.mean
        self.count += n
        self.mean += delta * n / self.count
        self.m2 += float(values.var()) * n + delta ** 2 * n * (self.count - n) / self.count


class _ScalarFit:
    """Streaming QR of [1, target, composition], with and without normalization.

    The compact R preserves least squares as well as residual moments for any
    reference energies supplied *after* scanning. Avoid forming normal equations
    or retaining every scalar label and composition for a second pass.
    """
    def __init__(self):
        self.elements = []
        self.r = [np.empty((0, 2)), np.empty((0, 2))]
        self.pending = []
        self.count = 0

    def add(self, counts, value):
        self.pending.append((counts, value))
        self.count += 1
        if len(self.pending) >= 256:
            self.flush()

    def flush(self):
        if not self.pending:
            return
        extra = {z for counts, _ in self.pending for z in counts} - set(self.elements)
        self.elements.extend(sorted(extra))
        columns = {z: i + 2 for i, z in enumerate(self.elements)}
        rows = np.zeros((len(self.pending), len(columns) + 2))
        for row, (counts, value) in zip(rows, self.pending):
            row[:2] = (1, value)
            for z, n in counts.items():
                row[columns[z]] = n
        for i in (0, 1):
            if i:
                rows[:, 1:] /= rows[:, 2:].sum(axis=1, keepdims=True)
            previous = np.pad(self.r[i], ((0, 0), (0, len(extra))))
            self.r[i] = np.linalg.qr(np.vstack((previous, rows)), mode="r")
        self.pending.clear()

    def reference(self):
        self.flush()
        r = self.r[0]
        cutoff = max(self.count, len(self.elements)) * np.finfo(float).eps
        coeffs = np.linalg.lstsq(r[:, 2:], r[:, 1], rcond=cutoff)[0]
        return dict(zip(self.elements, coeffs.tolist()))

    def scale_shift(self, atomwise_normalization, shifts):
        self.flush()
        r = self.r[int(atomwise_normalization)]
        residual = r[:, 1] - r[:, 2:] @ [shifts.get(z, 0.) for z in self.elements]
        # QR with first column equal to ones leaves the centered residual below row 0.
        mean = residual[0] / r[0, 0]
        std = np.linalg.norm(residual[1:]) / np.sqrt(max(1, self.count - 1))
        if std <= np.finfo(float).eps * max(1., np.linalg.norm(r[:, 1])) * 8:
            std = 1.
        return float(mean), float(std)

    def to_dict(self):
        self.flush()
        return dict(elements=self.elements, count=self.count, r=[r.tolist() for r in self.r])

    @classmethod
    def from_dict(cls, state):
        fit = cls()
        fit.elements = state["elements"]
        fit.count = state["count"]
        fit.r = [np.asarray(r) for r in state["r"]]
        return fit


class TrainingStatistics:
    """Accumulate only observed training labels and the graphs actually used."""
    def __init__(self):
        self.n_atoms = self.n_edges = 0
        self._species = set()
        self._moments = {}
        self._fits = {}

    @property
    def species(self):
        return sorted(self._species)

    @property
    def avg_num_neighbors(self):
        return self.n_edges / self.n_atoms if self.n_atoms else None

    def update(self, numbers, targets, n_edges):
        z = np.asarray(numbers, dtype=int).ravel()
        if not len(z):
            raise ValueError("Training frames must have at least one atom")
        self.n_atoms += len(z)
        self.n_edges += int(n_edges)
        elements, counts = np.unique(z, return_counts=True)
        composition = dict(zip(elements.tolist(), counts.tolist()))
        self._species.update(composition)
        for key, values in targets.items():
            if values is None:
                continue
            values = np.asarray(values, dtype=float).ravel()
            # Match observation_layout: missing components do not contribute to
            # either moments or their denominator, even within a force vector.
            valid = np.isfinite(values)
            if not valid.any():
                continue
            self._moments.setdefault(key, _Moments()).update(values[valid])
            if key in {"forces", "stress", "virial", "dipole", "ewald_forces", "residual_forces"}:
                continue
            if values.size not in (1, len(z)):
                continue
            if key not in self._fits:
                self._fits[key] = _ScalarFit()
            fit = self._fits[key]
            if values.size == 1:
                fit.add(composition, values[0])
            else:
                for element, value in zip(z[valid].tolist(), values[valid]):
                    fit.add({element: 1}, value)

    def rms(self, key):
        stats = self._moments[key]
        return float(np.sqrt(stats.mean ** 2 + stats.m2 / stats.count))

    def reference(self, key, is_atomwise=False):
        # Scalar atomwise labels accumulate one-hot rows, so the same fit
        # returns per-species means. Vector-valued targets have no scalar fit.
        if key in self._fits and self._fits[key].count == self._moments[key].count:
            return self._fits[key].reference()
        return None

    def scale_shift(self, key, atomwise_normalization=True, per_species_shift=None):
        stats = self._moments[key]
        if key in self._fits and self._fits[key].count == stats.count:
            return self._fits[key].scale_shift(atomwise_normalization, per_species_shift or {})
        return stats.mean, float(np.sqrt(stats.m2 / max(1, stats.count - 1))) or 1.

    def to_dict(self):
        return dict(n_atoms=self.n_atoms, n_edges=self.n_edges, species=self.species,
                    moments={k: asdict(v) for k, v in self._moments.items()},
                    fits={k: v.to_dict() for k, v in self._fits.items()})

    @classmethod
    def from_dict(cls, state):
        stats = cls()
        stats.n_atoms, stats.n_edges = state["n_atoms"], state["n_edges"]
        stats._species.update(state["species"])
        stats._moments = {k: _Moments(**v) for k, v in state["moments"].items()}
        stats._fits = {k: _ScalarFit.from_dict(v) for k, v in state["fits"].items()}
        return stats
