"""O(3) tensor products and conservative energies on static JAX graphs.

An irrep is a (degree, parity) pair. Its features have shape
(items, channels, 2 * degree + 1). Channel mixing never acts on the last axis.
"""

import math
from operator import matmul

import e3nn_jax as e3nn
import jax
import jax.numpy as jnp
import numpy as np

from .. import ops


SCALAR = (0, 1)


def label(irrep):
    degree, parity = irrep
    return f"{degree}{'e' if parity == 1 else 'o'}"


def product_paths(inputs, lmax, parity, remaining):
    """Reachable paths, omitting irreps unable to reach 0e at the last product."""
    paths = {}
    for key in inputs:
        degree, sign = key
        for ell in range(lmax + 1):
            out_sign = sign * (-1) ** ell
            for out in range(abs(degree - ell), min(degree + ell, lmax) + 1):
                if remaining == 0 and (out, out_sign) != SCALAR:
                    continue
                # Only natural-parity tensors couple to a harmonic to produce 0e.
                if (not parity or remaining == 1) and out_sign != (-1) ** out:
                    continue
                paths.setdefault((out, out_sign), []).append((key, ell))
    return paths


def mix_channels(features, weights):
    """Mix channels with shared or per-item weights, preserving irrep components."""
    # Keep atoms or edges outermost for both [c, q] and [n, c, q] weights.
    # A shared nci,co->noi einsum can lower to a transposed GEMM on GPU.
    # In a fused readout or its derivative that can mix adjacent items.
    return (features.swapaxes(1, 2) @ weights).swapaxes(1, 2)


def tensor_product(left, right, degree, ell, out):
    """Channelwise Clebsch-Gordan coupling with component normalization."""
    # For a scalar input the normalized coupling is the identity. For a
    # scalar output it is a scaled inner product of equal-degree irreps.
    # Keep these paths in edge order. Fusing the dense identity contractions
    # on GPU can transpose the edge and component axes in the angular VJP.
    if degree == 0 or ell == 0:
        return left * right
    if out == 0:
        return jnp.sum(left * right, axis=-1, keepdims=True) / math.sqrt(2 * ell + 1)
    cg = e3nn.clebsch_gordan(degree, ell, out) * math.sqrt(2 * out + 1)
    return jnp.einsum("eci,ecj,ijk->eck", left, right, jnp.asarray(cg, left.dtype))


def mlp_shapes(prefix, widths):
    shapes = {}
    for i, (a, b) in enumerate(zip(widths, widths[1:])):
        shapes[f"{prefix}.{i}.weight"] = (a, b)
        shapes[f"{prefix}.{i}.bias"] = (b,)
    return shapes


def mlp(params, prefix, x, depth, activation="silu", *, project=matmul):
    for i in range(depth + 1):
        if i and activation == "silu":
            x = jax.nn.silu(x)
        elif i and activation == "tanh":
            x = jnp.tanh(x)
        x = project(x, params[f"{prefix}.{i}.weight"]) + params[f"{prefix}.{i}.bias"]
    return x


class EquivariantPotential:
    """Shared geometry, parameter and prediction protocol for energy models."""

    def __post_init__(self):
        if not self.species or len(set(self.species)) != len(self.species) or any(
            not isinstance(z, (int, np.integer)) or not 1 <= z <= 118 for z in self.species
        ):
            raise ValueError("species must contain unique atomic numbers in 1..118")
        if not math.isfinite(self.avg_num_neighbors) or self.avg_num_neighbors < 0:
            raise ValueError("avg_num_neighbors must be finite and nonnegative")
        if not math.isfinite(self.cutoff) or self.cutoff <= 0:
            raise ValueError("cutoff must be finite and positive")
        if min(self.num_interactions, self.num_basis, self.power) < 1 or self.lmax < 0:
            raise ValueError("Require positive interactions, basis and power, and lmax >= 0")
        if self.radial_mlp_width < 1 or self.radial_mlp_depth < 0:
            raise ValueError("Invalid radial MLP width or depth")

    @property
    def normalization(self):
        return 1.0 / math.sqrt(self.avg_num_neighbors or 1.0)

    def initialize(self, seed, dtype):
        rng = np.random.default_rng(seed)
        params = {}
        for name, shape in self.shapes().items():
            if name.endswith(".bias"):
                value = np.zeros(shape)
            else:
                value = rng.standard_normal(shape)
                if not name.startswith("embedding."):
                    value /= math.sqrt(shape[-2])
            params[name] = jnp.asarray(value, dtype=dtype)
        return params

    def lora_targets(self):
        return {
            name: "readout" if name.startswith("readout.") else "representation"
            for name, shape in self.shapes().items()
            if len(shape) == 2 and name.endswith(".weight") and not name.startswith("embedding.")
        }

    def geometry(self, batch, positions):
        center, neighbor, direction, distance, valid = ops.edge_directions(
            batch, positions, mask_nodes=True,
        )
        x = distance / self.cutoff
        n = jnp.arange(1, self.num_basis + 1)
        radial = (2.0 / self.cutoff) * jnp.sin(jnp.pi * x * n) / distance
        # Factor the polynomial cutoff to avoid cancellation near r_max.
        y = jnp.minimum(x, 1.0)
        poly = sum(math.comb(k + 2, 2) * y**k for k in range(self.power))
        envelope = jnp.where(valid[:, None], (1 - y) ** 3 * poly, 0.0)
        harmonics = e3nn.spherical_harmonics(
            range(self.lmax + 1),
            e3nn.IrrepsArray("1o", direction),
            normalize=False,
            normalization="component",
        )
        return center, neighbor, radial, envelope, harmonics.chunks

    def atom_types(self, batch):
        # The runner rejects unknown elements. Do not silently alias them to
        # species zero for callers that bypass the runner and trace directly.
        match = batch["atomic_numbers"][:, None] == jnp.asarray(self.species)
        return jnp.argmax(match, axis=1), jnp.any(match, axis=1)

    @staticmethod
    def mask_energy(energy, batch, known):
        return jnp.where(batch["node_mask"], jnp.where(known, energy, jnp.nan), 0.0)

    def energy(self, params, batch, positions):
        return ops.sum_per_graph(self.atomic_energy(params, batch, positions), batch)

    def predict(self, params, batch):
        """Return standardized energies and their conservative forces."""
        return ops.energy_and_forces(self.energy, params, batch)
