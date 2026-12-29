"""JAX Allegro with strictly local directed-edge tensor products.

Each layer couples an edge tensor to a weighted density of neighbors of its
*center*. No features are forwarded from a neighbor's own environment. The
scalar contractions update invariant edge latents, which contribute pair
energies to the center. This native model does not wrap a Torch backbone or
consume the external Allegro checkpoints, hooks or atomwise feature head.
"""

from dataclasses import dataclass
import math
from operator import matmul

import jax
import jax.numpy as jnp

from .equivariant import (
    SCALAR,
    EquivariantPotential,
    label,
    mix_channels,
    mlp,
    mlp_shapes,
    product_paths,
    tensor_product,
)


@dataclass(frozen=True)
class Allegro(EquivariantPotential):
    species: tuple[int, ...]
    avg_num_neighbors: float
    feature_dim: int = 128
    num_features: int = 16
    num_interactions: int = 2
    cutoff: float = 5.0
    num_basis: int = 8
    power: int = 6
    lmax: int = 2
    parity: bool = True
    radial_mlp_depth: int = 1
    radial_mlp_width: int = 128

    def __post_init__(self):
        super().__post_init__()
        if min(self.feature_dim, self.num_features) < 1:
            raise ValueError("feature_dim and num_features must be positive")

    @property
    def _harmonic_irreps(self):
        return [(ell, (-1) ** ell) for ell in range(self.lmax + 1)]

    def _layers(self):
        inputs = self._harmonic_irreps
        for i in range(self.num_interactions):
            remaining = self.num_interactions - i - 1
            paths = product_paths(inputs, self.lmax, self.parity, remaining)
            yield f"interactions.{i}", paths, remaining
            inputs = paths

    def shapes(self):
        c, d = self.num_features, self.feature_dim
        shapes = {"embedding.weight": (len(self.species), c)}
        hidden = (self.radial_mlp_width,) * self.radial_mlp_depth
        shapes.update(mlp_shapes("pair", (2 * c + self.num_basis, *hidden, d)))
        shapes["initial.weight"] = (d, (self.lmax + 1) * c)
        for prefix, paths, remaining in self._layers():
            shapes[f"{prefix}.environment.weight"] = (d, (self.lmax + 1) * c)
            n_scalars = len(paths[SCALAR]) * c
            shapes.update(mlp_shapes(f"{prefix}.latent", (d + n_scalars, d, d)))
            if remaining:
                for key, terms in paths.items():
                    shapes[f"{prefix}.out.{label(key)}.weight"] = (len(terms) * c, c)
        shapes.update(mlp_shapes("readout.edge", (d, d, 1)))
        shapes["readout.atomic.bias"] = (len(self.species),)
        return shapes

    def atomic_energy(self, params, batch, positions):
        center, neighbor, radial, envelope, harmonics = self.geometry(batch, positions)
        types, known = self.atom_types(batch)
        project = batch.get("_projection", matmul)
        embedding = params["embedding.weight"][types]
        pair = jnp.concatenate([embedding[center], embedding[neighbor], radial], axis=1)
        latent = mlp(params, "pair", pair, self.radial_mlp_depth, project=project)
        c = self.num_features

        def expand(weights, ell):
            return weights[:, ell * c:(ell + 1) * c, None] * harmonics[ell]

        def aggregate(values):
            return self.normalization * jax.ops.segment_sum(
                values, center, num_segments=types.shape[0]
            )

        initial = project(latent, params["initial.weight"])
        tensors = {key: expand(initial, key[0]) for key in self._harmonic_irreps}
        for prefix, paths, remaining in self._layers():
            # Both uses of an edge in a summation (density and pair energy)
            # receive the smooth cutoff, including when the MLP has a bias.
            weights = project(latent, params[f"{prefix}.environment.weight"]) * envelope
            environment = [
                aggregate(expand(weights, ell))[center] for ell in range(self.lmax + 1)
            ]
            products = {}
            for key, terms in paths.items():
                products[key] = jnp.concatenate([
                    tensor_product(tensors[source], environment[ell], source[0], ell, key[0])
                    for source, ell in terms
                ], axis=1)
            invariants = jnp.concatenate([latent, products[SCALAR][:, :, 0]], axis=1)
            delta = mlp(params, f"{prefix}.latent", invariants, depth=1, project=project)
            latent = (latent + delta) / math.sqrt(2)
            if remaining:
                tensors = {
                    key: mix_channels(x, params[f"{prefix}.out.{label(key)}.weight"])
                    for key, x in products.items()
                }

        pair_energy = mlp(params, "readout.edge", latent, depth=1, project=project) * envelope
        energy = aggregate(pair_energy[:, 0]) + params["readout.atomic.bias"][types]
        return self.mask_energy(energy, batch, known)


def build_allegro(rep, species, avg_num_neighbors):
    """Build a trainable local model from Curator's resolved Allegro config."""
    options = dict(rep)
    options.pop("_target_", None)
    options.pop("species", None)
    for key in ("backbone", "backbone_builder", "pretrained_path", "type_map", "feature_layer"):
        if options.pop(key, None) is not None:
            raise ValueError(f"JAX Allegro cannot use external Torch option {key}")
    if options.pop("backbone_kwargs", None):
        raise ValueError("JAX Allegro cannot use external backbone_kwargs")
    if options.pop("feature_hook", "output") != "output" or not options.pop("strict_load", True):
        raise ValueError("JAX Allegro cannot configure Torch feature_hook or strict_load")
    readout = options.pop("readout", None)
    if readout and readout != {"_target_": "curator.layer.AtomwiseNN", "_partial_": True}:
        raise ValueError("JAX Allegro has an edge readout and cannot use custom Torch readout")
    if options.get("cutoff") is None:
        options["cutoff"] = 5.0
    if options.get("avg_num_neighbors") in (None, "auto"):
        options["avg_num_neighbors"] = avg_num_neighbors
    unsupported = set(options) - set(Allegro.__dataclass_fields__)
    if unsupported:
        raise ValueError(f"Unsupported JAX Allegro settings: {sorted(unsupported)}")
    return Allegro(tuple(species), **options)
