"""ASE interface for local JAX potentials with checked CPU or GPU geometry."""

import jax
import numpy as np
from ase.calculators.calculator import Calculator, PropertyNotImplementedError, all_changes

from curator.simulate._neighbors import use_cuda_neighbors
from .data.frames import total_charge
from .data.live import live_batch
from .models import check_frames, enable_x64, load_model
from .tasks.observables import physical, predict


def _device(device):
    if device is None or isinstance(device, jax.Device):
        return device if device is not None else jax.local_devices()[0]
    platform, _, ordinal = str(device).partition(":")
    if platform == "cuda":
        platform = "gpu"
    index = int(ordinal or 0)
    devices = jax.local_devices(backend=platform)
    if not 0 <= index < len(devices):
        raise ValueError(f"No local JAX device {device}")
    return devices[index]


class JaxCalculator(Calculator):
    """Evaluate a JAX run or NPZ archive. Rebuild connectivity on each geometry change."""

    implemented_properties = ["energy", "free_energy", "forces", "stress"]

    def __init__(self, model, *, device=None, raw=False, domain=None, neighbor_backend="auto",
                 wrapper_backend=None, **kwargs):
        super().__init__(**kwargs)
        self.device = _device(device)
        self._cuda_neighbors = use_cuda_neighbors(neighbor_backend, cuda_device=self.device.platform == "gpu")
        with jax.default_device(self.device):
            self.model, self.params, self.calibration, info = load_model(model, raw=raw, backend=wrapper_backend)
        self.dtype = info["dtype"]
        self.spec = info["model"]
        names = self.spec.get("domains", ["default"])
        if domain is None and len(names) == 1:
            domain = names[0]
        if domain not in names:
            raise ValueError(f"Set domain to one of {names}")
        self._domain = names.index(domain)
        self._topology = info["topology"] if len(names) == 1 else info["topology"][domain]
        self._capacity = None
        self._size = None
        self._evaluate = jax.jit(self._predict, static_argnums=2)

    def _predict(self, params, batch, stress):
        keys = ("energy", "forces", "stress") if stress else ("energy", "forces")
        return physical(predict(self.model, params, batch, keys), batch, self.calibration)

    def check_state(self, atoms, tol=1e-15):
        changes = super().check_state(atoms, tol)
        if self.atoms is not None and total_charge(self.atoms) != total_charge(atoms):
            changes.append("total_charge")
        return changes

    def calculate(self, atoms=None, properties=("energy", "forces"), system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        self.results = {}
        atoms = self.atoms
        # ASE copies the info mapping shallowly. Keep a scalar snapshot so
        # an in-place change to a charge array invalidates the cached result.
        atoms.info["total_charge"] = total_charge(atoms)
        stress = "stress" in properties
        if stress and atoms.cell.volume <= 0:
            raise PropertyNotImplementedError("Stress requires nonzero cell volume")
        check_frames(self.spec, [atoms])
        with jax.default_device(self.device), enable_x64(self.dtype == "float64"):
            batch, capacity = live_batch(
                atoms, self._topology, self.dtype, self._domain,
                device=self.device if self._cuda_neighbors else None,
                capacity=self._capacity if self._size == len(atoms) else None,
            )
            values = jax.device_get(self._evaluate(self.params, jax.device_put(batch, self.device), stress))
        self._capacity, self._size = capacity, len(atoms)
        energy = float(values["energy"][0])
        self.results = dict(energy=energy, free_energy=energy, forces=np.asarray(values["forces"][:len(atoms)]))
        if stress:
            self.results["stress"] = np.asarray(values["stress"][0])
