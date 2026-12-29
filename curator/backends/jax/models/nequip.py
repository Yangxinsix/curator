"""NequIP message passing in JAX, with a scalar atomic energy head.

This model uses the Curator NequIP layer widths, gated irreps and radial MLPs.
It has its own flat checkpoint format. In particular the weights for each
tensor-product path, type-specific self connection and gate are not packed as
in e3nn-torch. The cutoff multiplies the radial MLP output (including biases).
"""

from dataclasses import dataclass
from operator import matmul

import jax
import jax.numpy as jnp

from ..distributed import exchange_nodes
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
class NequIP(EquivariantPotential):
    species: tuple[int, ...]
    avg_num_neighbors: float
    num_features: tuple[int, ...] = (32, 32)
    num_interactions: int = 4
    cutoff: float = 5.0
    num_basis: int = 8
    power: int = 6
    lmax: int = 1
    parity: bool = True
    type_embed_num_features: int = 32
    radial_mlp_depth: int = 1
    radial_mlp_width: int = 128
    readout_mlp_hidden_layers_depth: int = 0
    readout_mlp_hidden_layers_width: int = 32
    readout_mlp_nonlinearity: str | None = "silu"
    resnet: bool = False

    def __post_init__(self):
        super().__post_init__()
        if len(self.num_features) != self.lmax + 1 or min(self.num_features) < 1:
            raise ValueError("num_features must give positive widths for degrees 0..lmax")
        if min(self.type_embed_num_features, self.readout_mlp_hidden_layers_width) < 1:
            raise ValueError("Invalid type embedding or readout width")
        if self.readout_mlp_hidden_layers_depth < 0:
            raise ValueError("Invalid readout depth")
        if self.readout_mlp_nonlinearity not in ("silu", "tanh", "identity", None):
            raise ValueError("Unsupported readout_mlp_nonlinearity")

    def _layers(self):
        """Plan the same tensor-product paths for initialization and tracing."""
        inputs = {SCALAR: self.type_embed_num_features}
        for i in range(self.num_interactions):
            paths = product_paths(inputs, self.lmax, self.parity, self.num_interactions - i - 1)
            outputs = {key: self.num_features[key[0]] for key in paths}
            # Every nonscalar channel needs its own invariant gate.
            widths = outputs.copy()
            widths[SCALAR] += sum(n for (degree, _), n in outputs.items() if degree)
            yield i, inputs, paths, widths, outputs
            inputs = outputs

    def shapes(self):
        ntypes = len(self.species)
        shapes = {"embedding.weight": (ntypes, self.type_embed_num_features)}
        for i, inputs, paths, widths, _ in self._layers():
            prefix = f"interactions.{i}"
            for key, width in inputs.items():
                shapes[f"{prefix}.in.{label(key)}.weight"] = (width, width)
            radial_width = 0
            for key, terms in paths.items():
                channels = sum(inputs[source] for source, _ in terms)
                radial_width += channels
                shapes[f"{prefix}.out.{label(key)}.weight"] = (channels, widths[key])
                if i and key in inputs:
                    shapes[f"{prefix}.skip.{label(key)}.weight"] = (
                        ntypes, inputs[key], widths[key]
                    )
            hidden = (self.radial_mlp_width,) * self.radial_mlp_depth
            shapes.update(mlp_shapes(f"{prefix}.radial", (self.num_basis, *hidden, radial_width)))
        hidden = (self.readout_mlp_hidden_layers_width,) * self.readout_mlp_hidden_layers_depth
        shapes.update(mlp_shapes("readout", (self.num_features[0], *hidden, 1)))
        return shapes

    def atomic_energy(self, params, batch, positions):
        center, neighbor, radial, envelope, harmonics = self.geometry(batch, positions)
        types, known = self.atom_types(batch)
        project = batch.get("_projection", matmul)
        features = {SCALAR: params["embedding.weight"][types, :, None]}
        for i, inputs, paths, _, outputs in self._layers():
            if i:
                features = exchange_nodes(batch, features)
            prefix = f"interactions.{i}"
            filters = mlp(params, f"{prefix}.radial", radial, self.radial_mlp_depth, project=project) * envelope
            projected = {
                key: mix_channels(x, params[f"{prefix}.in.{label(key)}.weight"])[neighbor]
                for key, x in features.items()
            }
            fields = {}
            offset = 0
            for key, terms in paths.items():
                products = []
                for source, ell in terms:
                    tp = tensor_product(projected[source], harmonics[ell], source[0], ell, key[0])
                    stop = offset + inputs[source]
                    products.append(tp * filters[:, offset:stop, None])
                    offset = stop
                aggregated = jax.ops.segment_sum(
                    jnp.concatenate(products, axis=1), center, num_segments=types.shape[0]
                )
                weight = params[f"{prefix}.out.{label(key)}.weight"]
                x = self.normalization * mix_channels(aggregated, weight)
                if i and key in inputs:
                    skip = params[f"{prefix}.skip.{label(key)}.weight"][types]
                    x += mix_channels(features[key], skip)
                fields[key] = x

            gates = jax.nn.silu(fields[SCALAR])
            start = outputs[SCALAR]
            updated = {SCALAR: gates[:, :start]}
            for key, width in outputs.items():
                if key[0]:
                    updated[key] = fields[key] * gates[:, start:start + width]
                    start += width
                elif key[1] == -1:
                    updated[key] = jnp.tanh(fields[key])
            if self.resnet and i and inputs == outputs:
                updated = {key: x + features[key] for key, x in updated.items()}
            features = updated

        energy = mlp(
            params, "readout", features[SCALAR][:, :, 0],
            self.readout_mlp_hidden_layers_depth, self.readout_mlp_nonlinearity, project=project,
        )
        return self.mask_energy(energy[:, 0], batch, known)


def build_nequip(rep, species, avg_num_neighbors):
    """Convert the resolved Curator representation config into a static model."""
    options = dict(rep)
    options.pop("_target_", None)
    options.pop("species", None)
    if options.pop("num_elements", None) not in (None, len(species)):
        raise ValueError("num_elements must match the species list")
    lmax = options.get("lmax", 1)
    widths = options.pop("num_features", None)
    if widths is None:
        widths = 32
    if isinstance(widths, int):
        widths = (widths,) * (lmax + 1)
    if not widths or len(widths) != lmax + 1:
        raise ValueError("num_features must have length lmax + 1")
    for name in ("type_embed_num_features", "readout_mlp_hidden_layers_width"):
        if options.get(name) is None:
            options[name] = widths[0]
    if options.get("avg_num_neighbors") in (None, "auto"):
        options["avg_num_neighbors"] = avg_num_neighbors
    unsupported = set(options) - set(NequIP.__dataclass_fields__)
    if unsupported:
        raise ValueError(f"Unsupported JAX NequIP settings: {sorted(unsupported)}")
    return NequIP(tuple(species), num_features=tuple(widths), **options)
