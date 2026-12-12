"""Pure JAX operations shared by the local MTP and NEP representations."""

from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np


def descriptor_options(rep, species, avg_num_neighbors):
    """Use the species and statistics resolved on the host for this training split."""
    options = {key: value for key, value in rep.items() if not key.startswith("_")}
    if options.pop("inference_backend", "reference") not in ("reference", "auto"):
        raise ValueError("JAX descriptors do not support Torch native inference_backend")
    options.pop("heads", None)  # Domain-specific readouts are handled by the wrapper.
    options["species"] = tuple(species)
    if options.get("avg_num_neighbors") in (None, "auto"):
        options["avg_num_neighbors"] = avg_num_neighbors
    if options["avg_num_neighbors"] in (None, "auto"):
        raise ValueError("Resolve avg_num_neighbors on the training data before building")
    options["avg_num_neighbors"] = float(options["avg_num_neighbors"])
    return options


def geometry(batch, positions):
    """Rebuild differentiable, directed PBC displacements on a static graph."""
    center, neighbor = batch["_edge_index"].T
    cell = batch["cell"][batch["_image_index"][center]]
    shifts = jnp.einsum("ei,eij->ej", batch["_cell_shift"], cell)
    vector = positions[neighbor] - positions[center] + shifts
    vector = jnp.where(batch["edge_mask"][:, None], vector, 0.0)
    squared = jnp.sum(vector**2, axis=-1)
    active = squared > 0
    # Mask before sqrt and division. A zero multiplier after sqrt would
    # still give NaNs in the force loss mixed derivative at a dummy row.
    distance = jnp.sqrt(jnp.where(active, squared, 1.0))
    return center, neighbor, vector, distance, active


def cosine_cutoff(distance, cutoff):
    return jnp.where(
        distance < cutoff, 0.5 * (jnp.cos(jnp.pi * distance / cutoff) + 1.0), 0.0
    )


@dataclass(frozen=True)
class Descriptor:
    species: tuple[int, ...]
    cutoff: float = 5.0
    avg_num_neighbors: float = 1.0

    def __post_init__(self):
        if not self.species or len(set(self.species)) != len(self.species) or any(
            not isinstance(z, (int, np.integer)) or not 1 <= z <= 118 for z in self.species
        ):
            raise ValueError("species must be unique atomic numbers in 1..118")
        object.__setattr__(self, "species", tuple(sorted(map(int, self.species))))
        if not 0 < self.cutoff < np.inf:
            raise ValueError("cutoff must be positive and finite")
        if not 0 < self.avg_num_neighbors < np.inf:
            raise ValueError("avg_num_neighbors must be positive and finite")

    @property
    def num_elements(self):
        return len(self.species)

    def _type_table(self, unknown=-1):
        table = np.full(119, unknown, np.int32)
        table[list(self.species)] = np.arange(self.num_elements)
        return table

    def types(self, batch):
        # Padding may safely gather the first species. Real species are
        # validated against the saved vocabulary by the host before JIT.
        types = jnp.asarray(self._type_table())[batch["atomic_numbers"]]
        return jnp.where(batch["node_mask"], types, 0)

    def energy(self, params, batch, positions):
        atomic = self.atomic_energy(params, batch, positions)
        return jax.ops.segment_sum(
            atomic, batch["_image_index"], num_segments=batch["n_atoms"].shape[0]
        )

    def predict(self, params, batch):
        def total(positions):
            energies = self.energy(params, batch, positions)
            return jnp.sum(energies), energies

        grad, energies = jax.grad(total, has_aux=True)(batch["positions"])
        return energies, -grad

    def from_torch(self, state, *, prefix="", dtype=None):
        """Copy a compatible Torch state dictionary without importing Torch."""
        remaining = {
            key[len(prefix):]: value.detach().cpu().numpy() if hasattr(value, "detach") else np.asarray(value)
            for key, value in state.items() if key.startswith(prefix)
        }
        params = {}
        for name, shape in self.shapes().items():
            key = name.removeprefix("readout.")
            value = remaining.pop(key)
            if value.shape != shape:
                raise ValueError(f"{prefix + key}: expected {shape}, got {value.shape}")
            params[name] = jnp.array(value, dtype=dtype, copy=True)

        # Basis order and species matter even if parameter shapes agree.
        buffers = {"avg_num_neighbors": self.avg_num_neighbors, **self._torch_buffers()}
        for name, expected in buffers.items():
            array = remaining.pop(name)
            if array.shape != np.shape(expected) or not np.allclose(array, expected, rtol=1e-6, atol=0):
                raise ValueError(f"Incompatible Torch descriptor buffer {prefix + name}")
        if remaining:
            raise ValueError(f"Unsupported Torch descriptor parameters {sorted(remaining)}")
        return params
