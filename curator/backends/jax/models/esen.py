"""Native JAX eSEN-style smooth local energy model for Curator graphs.

The edge axis defines SO(2) modes without choosing a discontinuous transverse
frame. The implementation retains scalar, vector and symmetric traceless
rank-two channels, uses smooth invariant gates in place of a spherical-grid
nonlinearity and differentiates the energy to get forces. Its layer layout,
normalization and parameter format are specific to Curator. FairChem modules,
hooks, task embeddings, direct-force heads and checkpoints are unsupported.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite, sqrt
from operator import index

import jax
import jax.numpy as jnp
import numpy as np


# Frobenius-orthonormal basis of real symmetric traceless 3x3 tensors.
_STF = np.array([
    [[1, 0, 0], [0, -1, 0], [0, 0, 0]],
    [[-1, 0, 0], [0, -1, 0], [0, 0, 2]],
    [[0, 1, 0], [1, 0, 0], [0, 0, 0]],
    [[0, 0, 1], [0, 0, 0], [1, 0, 0]],
    [[0, 0, 0], [0, 0, 1], [0, 1, 0]],
], dtype=float) / np.sqrt([2, 6, 2, 2, 2])[:, None, None]


def _quadrupole_axes(axis):
    """Orthonormal m=0 and transverse m=1 maps in the five STF coordinates.

    For each channel Q the projections are sqrt(3/2) n.Q.n and
    sqrt(2) (Q.n - n (n.Q.n)). Their orthogonal complement carries |m|=2.
    """
    qn = jnp.einsum("kij,ej->eki", jnp.asarray(_STF, axis.dtype), axis)
    axial = jnp.einsum("eki,ei->ek", qn, axis)
    tangent = qn - axial[:, :, None] * axis[:, None, :]
    return sqrt(1.5) * axial, sqrt(2.) * tangent


def _lift_m1(tangent, modes):
    return jnp.einsum("eki,eic->ekc", tangent, modes)


def _edge_geometry(batch, positions, cutoff, num_basis):
    dst, src = batch["_edge_index"].T
    cells = batch["cell"][batch["_image_index"][dst]]
    delta = positions[src] - positions[dst] + jnp.einsum("ei,eij->ej", batch["_cell_shift"], cells)
    mask = batch["edge_mask"] & batch["node_mask"][src] & batch["node_mask"][dst]
    # Avoid sqrt(0) and undefined angular derivatives on padding edges.
    delta = jnp.where(mask[:, None], delta, jnp.ones_like(delta))
    r = jnp.linalg.norm(delta, axis=1, keepdims=True)
    x = jnp.minimum(r / cutoff, 1.)
    centers = jnp.linspace(0., 1., num_basis, dtype=positions.dtype)
    basis = jnp.exp(-0.5 * ((x - centers) * (num_basis - 1)) ** 2)
    # C2 at the cutoff. Apply to the complete filter after its nonlinearity.
    envelope = (1. - x) ** 3 * (1. + 3. * x + 6. * x ** 2)
    return dst, src, delta / r, basis, jnp.where(mask[:, None], envelope, 0.)


def _project(s, v, q, axis, axes, dst, src):
    """Separate the incoming irreps into longitudinal and transverse channels."""
    scalar = [s[dst], s[src]]
    tangent, transverse = [], None
    if v is not None:
        longitudinal = jnp.einsum("ei,eic->ec", axis, v[src])
        scalar.append(longitudinal)
        tangent.append(v[src] - axis[:, :, None] * longitudinal[:, None])
    if q is not None:
        b0, b1 = axes
        q0 = jnp.einsum("ek,ekc->ec", b0, q[src])
        q1 = jnp.einsum("eki,ekc->eic", b1, q[src])
        scalar.append(q0)
        tangent.append(q1)
        transverse = q[src] - b0[:, :, None] * q0[:, None] - _lift_m1(b1, q1)
    return jnp.concatenate(scalar, -1), tangent, transverse


def _norm_features(message):
    # An invariant smooth at zero, including in the mixed force derivative.
    return jnp.log1p(jnp.sum(message * message, axis=1))


@dataclass(frozen=True)
class ESEN:
    species: tuple[int, ...]
    avg_num_neighbors: float
    cutoff: float = 5.
    feature_dim: int = 128
    num_interactions: int = 3
    num_basis: int = 16
    lmax: int = 2

    def __post_init__(self):
        species = tuple(index(z) for z in self.species)
        if not species or len(set(species)) != len(species) or not all(1 <= z <= 118 for z in species):
            raise ValueError("eSEN requires unique atomic numbers from 1 to 118")
        object.__setattr__(self, "species", species)
        if self.lmax not in (1, 2):
            raise ValueError("JAX eSEN supports lmax=1 or 2")
        if not isfinite(self.cutoff) or self.cutoff <= 0:
            raise ValueError("eSEN cutoff must be positive and finite")
        if not isfinite(self.avg_num_neighbors) or self.avg_num_neighbors <= 0:
            raise ValueError("eSEN avg_num_neighbors must be positive and finite")
        if min(self.feature_dim, self.num_interactions) < 1 or self.num_basis < 2:
            raise ValueError("eSEN needs positive feature_dim and interaction count, num_basis >= 2")

    def shapes(self):
        c = self.feature_dim
        shapes = {"embeddings.weight": (len(self.species), c)}
        for i in range(self.num_interactions):
            name = f"interactions.{i}"
            # At layer zero all input embeddings are scalars. Following
            # layers consume l=0..lmax and mix only equal SO(2) frequencies.
            inputs = self.lmax if i else 0
            modes = self.lmax + 1 + inputs + (inputs == 2)
            shapes[f"{name}.radial_in.weight"] = (self.num_basis, c)
            shapes[f"{name}.radial_out.weight"] = (c, modes * c)
            shapes[f"{name}.m0.weight"] = ((2 + inputs) * c, (1 + self.lmax) * c)
            if inputs:
                shapes[f"{name}.m1.weight"] = (inputs * c, inputs * c)
            if inputs == 2:
                shapes[f"{name}.m2.weight"] = (c, c)
            shapes[f"{name}.ffn_in.weight"] = ((self.lmax + 1) * c, c)
            shapes[f"{name}.ffn_out.weight"] = (c, c)
            if i < self.num_interactions - 1:
                shapes[f"{name}.gate.weight"] = (c, self.lmax * c)
        shapes["readout.hidden.weight"] = (c, c)
        shapes["readout.energy.weight"] = (c, 1)
        return shapes

    def parameter_groups(self):
        return {name: name.split(".")[0] for name in self.shapes()}

    def lora_targets(self):
        return self.parameter_groups()

    def initialize(self, seed, dtype):
        rng = np.random.default_rng(seed)
        params = {}
        for key, shape in self.shapes().items():
            scale = 1. if key.startswith("embeddings.") else shape[0] ** -.5
            params[key] = jnp.asarray(rng.normal(0., scale, shape), dtype=dtype)
        return params

    def _convolve(self, params, i, state, geometry, axes):
        """SO(2) convolution in the edge frame followed by inverse projection."""
        s, v, q = state
        dst, src, axis, basis, envelope = geometry
        prefix = f"interactions.{i}"

        def linear(part, x):
            return x @ params[f"{prefix}.{part}.weight"]

        radial = linear("radial_out", jax.nn.silu(linear("radial_in", basis))) * envelope
        end = (self.lmax + 1) * self.feature_dim
        scalar, tangent, transverse = _project(s, v, q, axis, axes, dst, src)
        # The same channel weights act on both real components of each
        # nonzero |m|. This also preserves reflection equivariance.
        m0 = jax.nn.silu(linear("m0", scalar)) * radial[:, :end]
        zero = jnp.split(m0, self.lmax + 1, axis=-1)
        vector = axis[:, :, None] * zero[1][:, None]
        quad = axes[0][:, :, None] * zero[2][:, None] if self.lmax == 2 else None
        if tangent:
            stop = end + self.lmax * self.feature_dim
            m1 = linear("m1", jnp.concatenate(tangent, axis=-1)) * radial[:, None, end:stop]
            vector = vector + m1[:, :, :self.feature_dim]
            if self.lmax == 2:
                m2 = linear("m2", transverse) * radial[:, None, stop:]
                quad = quad + _lift_m1(axes[1], m1[:, :, self.feature_dim:]) + m2

        def aggregate(value):
            return jax.ops.segment_sum(value, dst, num_segments=len(s)) / sqrt(self.avg_num_neighbors)

        s = s + aggregate(zero[0])
        v = aggregate(vector) + (0. if v is None else v)
        features = [s, _norm_features(v)]
        if quad is not None:
            q = aggregate(quad) + (0. if q is None else q)
            features.append(_norm_features(q))

        hidden = jax.nn.silu(linear("ffn_in", jnp.concatenate(features, axis=-1)))
        s = s + linear("ffn_out", hidden)
        if i < self.num_interactions - 1:
            gates = jax.nn.sigmoid(linear("gate", hidden))
            v = v * gates[:, None, :self.feature_dim]
            if q is not None:
                q = q * gates[:, None, self.feature_dim:]
        return s, v, q

    def atomic_energy(self, params, batch, positions):
        matches = batch["atomic_numbers"][:, None] == jnp.asarray(self.species)
        geometry = _edge_geometry(batch, positions, self.cutoff, self.num_basis)
        axes = _quadrupole_axes(geometry[2]) if self.lmax == 2 else None
        embedding = params["embeddings.weight"]
        state = (matches.astype(embedding.dtype) @ embedding, None, None)
        for i in range(self.num_interactions):
            state = self._convolve(params, i, state, geometry, axes)
        scalar = jax.nn.silu(state[0] @ params["readout.hidden.weight"])
        atomic = (scalar @ params["readout.energy.weight"])[:, 0]
        atomic = jnp.where(matches.any(axis=1) | ~batch["node_mask"], atomic, jnp.nan)
        return jnp.where(batch["node_mask"], atomic, 0.)

    def energy(self, params, batch, positions):
        atomic = self.atomic_energy(params, batch, positions)
        return jax.ops.segment_sum(atomic, batch["_image_index"], num_segments=len(batch["n_atoms"]))

    def predict(self, params, batch):
        def total(positions):
            energy = self.energy(params, batch, positions)
            return energy.sum(), energy

        grad, energy = jax.grad(total, has_aux=True)(batch["positions"])
        return energy, -grad


def build_esen(rep, species, avg_num_neighbors):
    """Accept Curator's unconfigured external preset and native JAX options."""
    rep = dict(rep)
    rep.pop("_target_", None)
    rep.pop("species", None)
    for key in ("pretrained_path", "backbone", "backbone_builder", "use_fairchem_batch"):
        if rep.pop(key, None) is not None:
            raise ValueError(f"JAX eSEN does not load external Torch/FairChem {key}")
    if rep.pop("backbone_kwargs", None):
        raise ValueError("JAX eSEN requires native settings, not external backbone_kwargs")
    defaults = dict(strict_load=True, feature_layer="energy_block", feature_hook="input",
                    dataset_name="train")
    for key, default in defaults.items():
        if rep.pop(key, default) != default:
            raise ValueError(f"JAX eSEN cannot use FairChem {key}")
    readout = rep.pop("readout", None)
    if readout and readout != {"_target_": "curator.layer.AtomwiseNN", "_partial_": True}:
        raise ValueError("JAX eSEN only supports the native scalar readout")
    if rep.pop("max_neighbors", None) not in (None, 300):
        raise ValueError("Set data.max_neighbors when constructing the JAX eSEN graph")
    if "num_layers" in rep:
        if "num_interactions" in rep:
            raise ValueError("Specify one of eSEN num_layers and num_interactions")
        rep["num_interactions"] = rep.pop("num_layers")
    if rep.get("avg_num_neighbors") in (None, "auto"):
        rep["avg_num_neighbors"] = avg_num_neighbors
    if rep.get("cutoff") is None:
        rep.pop("cutoff", None)
    unsupported = set(rep) - set(ESEN.__dataclass_fields__)
    if unsupported:
        raise ValueError(f"Unsupported JAX eSEN settings: {sorted(unsupported)}")
    return ESEN(species=tuple(species), **rep)
