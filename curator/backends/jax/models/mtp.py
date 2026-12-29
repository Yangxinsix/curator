"""Linear moment tensor potential with the same contractions as curator.model.MTP."""

import math
from dataclasses import dataclass
from functools import cached_property

import jax
import jax.numpy as jnp
import numpy as np

from curator.core.mtp_basis import enumerate_basis
from .descriptors import Descriptor, cosine_cutoff, descriptor_options, geometry


def build_mtp(rep, species, avg_num_neighbors):
    return MTP(**descriptor_options(rep, species, avg_num_neighbors))


def _polynomial(distance, cutoff, p):
    x = jnp.minimum(distance / cutoff, 1.0)
    y = 1.0 - x
    if p == 6.0:
        # Factor the triple root to preserve curvature close to the cutoff.
        return y**3 * (1 + x * (3 + x * (6 + x * (10 + x * (15 + x * 21)))))
    return 1.0 - x**p * (1.0 + y * (p + p * (p + 1.0) * 0.5 * y))


def _invariants(indices, scalar, vector, tensor):
    """Gather only retained contractions, in the saved linear readout order."""
    trace = jnp.trace(tensor, axis1=-2, axis2=-1)
    # n is the node, k the contraction, and i,j,l are Cartesian components.
    contractions = {
        "moment_0": ("nk->nk", scalar),
        "trace_2": ("nk->nk", trace),
        "moment_0_0": ("nk,nk->nk", scalar, scalar),
        "moment_0_trace_2": ("nk,nk->nk", scalar, trace),
        "trace_2_2": ("nk,nk->nk", trace, trace),
        "dot_1_1": ("nki,nki->nk", vector, vector),
        "frob_2_2": ("nkij,nkij->nk", tensor, tensor),
        "moment_0_0_0": ("nk,nk,nk->nk", scalar, scalar, scalar),
        "moment_0_0_trace_2": ("nk,nk,nk->nk", scalar, scalar, trace),
        "moment_0_trace_2_2": ("nk,nk,nk->nk", scalar, trace, trace),
        "trace_2_2_2": ("nk,nk,nk->nk", trace, trace, trace),
        "moment_0_dot_1_1": ("nk,nki,nki->nk", scalar, vector, vector),
        "trace_2_dot_1_1": ("nk,nki,nki->nk", trace, vector, vector),
        "moment_0_frob_2_2": ("nk,nkij,nkij->nk", scalar, tensor, tensor),
        "trace_2_frob_2_2": ("nk,nkij,nkij->nk", trace, tensor, tensor),
        "vector_tensor_vector": ("nki,nkij,nkj->nk", vector, tensor, vector),
        "trace_2_2_2_connected": ("nkij,nkjl,nkli->nk", tensor, tensor, tensor),
    }
    blocks = []
    for name, index in indices.items():
        if index.size:
            equation, *moments = contractions[name]
            values = [m[:, channel] for m, channel in zip(moments, index.T)]
            blocks.append(jnp.einsum(equation, *values))
    return jnp.concatenate(blocks, axis=1)


@dataclass(frozen=True)
class MTP(Descriptor):
    n_max: int = 3
    max_rank: int = 2
    max_correlation: int = 3
    max_level: int = 12
    radial_basis: str = "bessel"
    cutoff_fn: str = "polynomial"
    cutoff_power: float = 6.0

    def __post_init__(self):
        super().__post_init__()
        if self.n_max < 1 or self.max_level < 2:
            raise ValueError("MTP requires n_max >= 1 and max_level >= 2")
        if not 0 <= self.max_rank <= 2 or not 1 <= self.max_correlation <= 3:
            raise ValueError("MTP requires max_rank in 0..2 and max_correlation in 1..3")
        object.__setattr__(self, "radial_basis", self.radial_basis.lower())
        object.__setattr__(self, "cutoff_fn", self.cutoff_fn.lower())
        if self.radial_basis not in ("bessel", "gaussian", "sine"):
            raise ValueError("MTP radial_basis must be bessel, gaussian or sine")
        if self.radial_basis == "gaussian" and self.n_max < 2:
            raise ValueError("Gaussian basis requires MTP n_max >= 2")
        if self.cutoff_fn not in ("polynomial", "cosine"):
            raise ValueError("MTP cutoff_fn must be polynomial or cosine")
        if self.cutoff_fn == "polynomial" and not 2.0 <= self.cutoff_power < math.inf:
            raise ValueError("MTP cutoff_power must be finite and at least 2")

    @cached_property
    def _basis(self):
        return enumerate_basis(
            self.n_max * self.num_elements, self.n_max, self.max_rank,
            self.max_correlation, self.max_level,
        )

    @property
    def descriptor_dim(self):
        return len(self._basis[1])

    def shapes(self):
        return {
            "readout.linear_coefficients": (self.num_elements, self.descriptor_dim),
            "readout.atomic_bias": (self.num_elements,),
        }

    def lora_targets(self):
        return {"readout.linear_coefficients": "readout"}

    def initialize(self, seed, dtype):
        rng = np.random.default_rng(seed)
        shape = self.shapes()["readout.linear_coefficients"]
        weights = rng.normal(0.0, self.descriptor_dim**-0.5, shape)
        return {
            "readout.linear_coefficients": jnp.asarray(weights, dtype=dtype),
            "readout.atomic_bias": jnp.zeros(self.num_elements, dtype=dtype),
        }

    @cached_property
    def _radial_constants(self):
        # The Torch constructor creates these buffers in float32 before the
        # model is cast to training precision. Preserve them on FP64 replay.
        if self.radial_basis == "bessel":
            freq = np.arange(1, self.n_max + 1, dtype=np.float32) * np.float32(math.pi)
            return {"bessel_weights": freq / np.float32(self.cutoff)}
        if self.radial_basis == "gaussian":
            offsets = np.linspace(0, self.cutoff, self.n_max, dtype=np.float32)
            return {"offsets": offsets, "widths": np.full_like(offsets, offsets[1])}
        return {}

    def _torch_buffers(self):
        indices, levels = self._basis
        return {
            "embeddings.onehot.type_mapper.index_to_Z": self.species,
            "embeddings.onehot.type_mapper.Z_to_index": self._type_table(),
            "basis_levels": levels,
            **{"basis_" + name: index for name, index in indices.items()},
            **{"embeddings.radial.basis." + k: v for k, v in self._radial_constants.items()},
        }

    def _radial(self, distance):
        r = distance[:, None]
        if self.radial_basis == "sine":
            n = jnp.arange(1, self.n_max + 1, dtype=r.dtype)
            return jnp.sin(r * n * jnp.pi / self.cutoff) / r
        constants = {k: jnp.asarray(v, dtype=r.dtype) for k, v in self._radial_constants.items()}
        if self.radial_basis == "gaussian":
            return jnp.exp(-0.5 * ((r - constants["offsets"]) / constants["widths"])**2)
        freq = constants["bessel_weights"]
        angle = r * freq
        small = angle < 0.05
        x = angle**2
        series = 1.0 + x * (-1.0 / 6.0 + x * (1.0 / 120.0 - x / 5040.0))
        safe = jnp.where(small, 1.0, angle)
        return math.sqrt(2.0 / self.cutoff) * freq * jnp.where(small, series, jnp.sin(safe) / safe)

    def atomic_energy(self, params, batch, positions):
        center, neighbor, vector, distance, active = geometry(batch, positions)
        types = self.types(batch)
        if self.cutoff_fn == "cosine":
            envelope = cosine_cutoff(distance, self.cutoff)
        else:
            envelope = _polynomial(distance, self.cutoff, self.cutoff_power)
        radial = self._radial(distance) * jnp.where(active, envelope, 0.0)[:, None]

        # Scatter directly into species channels to avoid an [edges, types,
        # radial, 3, 3] one-hot intermediate for rank-two moments.
        atoms = positions.shape[0]
        segments = center * self.num_elements + types[neighbor]

        def moments(values):
            total = jax.ops.segment_sum(values, segments, num_segments=atoms * self.num_elements)
            return total.reshape(atoms, self.num_elements * self.n_max, *values.shape[2:]) / self.avg_num_neighbors

        scalar = moments(radial)
        first = radial[:, :, None] * vector[:, None, :]
        second = first[:, :, :, None] * vector[:, None, None, :]
        descriptor = _invariants(self._basis[0], scalar, moments(first), moments(second))
        weights = params["readout.linear_coefficients"][types]
        if "_projection" in batch:
            values = batch["_projection"](descriptor[:, None, :], weights[:, :, None])[:, 0, 0]
        else:
            values = jnp.sum(descriptor * weights, axis=1)
        atomic = values + params["readout.atomic_bias"][types]
        return jnp.where(batch["node_mask"], atomic, 0.0)
