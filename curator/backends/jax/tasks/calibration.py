"""Training statistics and physical units shared by model IO and objectives."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Calibration:
    """Physical scale and offsets, shared or indexed by graph domain."""

    shift: float | tuple = 0.0  # per atom, eV
    scale: float | tuple = 1.0  # same multiplier for energy and its derivatives
    version: int = 1
    atomic_energies: tuple | None = None  # [119] or [domains, 119], indexed by Z

    def __post_init__(self):
        domains = set()
        for name in ("shift", "scale", "atomic_energies"):
            value = getattr(self, name)
            if name == "atomic_energies" and value is None:
                continue
            array = np.asarray(value, dtype=float)
            if not array.size or not np.isfinite(array).all():
                raise ValueError(f"Calibration {name} must be nonempty and finite")
            if name == "scale" and (array <= 0).any():
                raise ValueError("Calibration scale must be positive")
            if name == "atomic_energies":
                if array.ndim not in (1, 2) or array.shape[-1] != 119:
                    raise ValueError("Calibration atomic_energies requires 119 entries per domain")
                if array.ndim == 2:
                    domains.add(len(array))
                    object.__setattr__(self, name, tuple(map(tuple, array.tolist())))
                    continue
            elif array.ndim == 1:
                domains.add(len(array))
            elif array.ndim != 0:
                raise ValueError(f"Calibration {name} requires one value per domain")
            object.__setattr__(self, name, tuple(array.tolist()) if array.ndim else float(array))
        if len(domains) > 1:
            raise ValueError("Calibration fields disagree on the number of domains")

    @classmethod
    def from_torch(cls, state, *, prefix="output_modules.1."):
        """Convert one global rescaling layer with optional reference energies."""
        if bool(state[prefix + "atomic_scales.0.enabled"].item()):
            raise ValueError("JAX does not support per-species energy scales")
        refs = None
        if bool(state[prefix + "atomic_shifts.0.enabled"].item()):
            refs = state[prefix + "atomic_shifts.0.values"].tolist()
        return cls(shift=float(state[prefix + "shifts.0.shift"].item()),
                   scale=float(state[prefix + "scales.0.scale"].item()), atomic_energies=refs)

    def physical(self, predictions, batch):
        # Calibration tables are also used while planning CPU-only batches.
        from .observables import physical

        energy, forces = predictions
        result = physical({"energy": energy, "forces": forces}, batch, self)
        return result["energy"], result["forces"]
