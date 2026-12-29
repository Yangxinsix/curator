"""Differentiable DPA4C descriptors, equivariant moments and local energies."""

from dataclasses import dataclass
from functools import cached_property
from math import ceil, sqrt
from operator import index, matmul

import jax
import jax.numpy as jnp
import numpy as np

from curator.core.dpa4c_basis import degree_channels, degree_triples
from . import dpa4c_basis as basis
from .descriptors import Descriptor, descriptor_options, geometry


def build_dpa4c(rep, species, avg_num_neighbors):
    # DPA4C uses two local normalizers. The common artifact field is always 1.
    options = descriptor_options(rep, species, 1.0)
    options["avg_num_neighbors"] = 1.0
    return DPA4C(**options)


@dataclass(frozen=True)
class DPA4C(Descriptor):
    cutoff: float = 6.0
    channels: int = 32
    l_max: int = 2
    radial_modes: int = 0
    n_radial: int = 16
    radial_basis: str = "bessel"
    readout_hidden_features: tuple[int, ...] | None = None
    readout_activation: str = "silu"

    def __post_init__(self):
        super().__post_init__()
        widths = degree_channels(self.channels, self.l_max)
        for field in ("channels", "l_max", "radial_modes", "n_radial"):
            object.__setattr__(self, field, index(getattr(self, field)))
        object.__setattr__(self, "degree_channels", tuple(widths))
        object.__setattr__(self, "bispectrum_ranks", (widths[2], 2) + (1,) * (self.l_max - 2))
        if self.radial_modes < 0 or self.n_radial < 2:
            raise ValueError("DPA4C requires radial_modes >= 0 and n_radial >= 2")
        object.__setattr__(self, "radial_basis", self.radial_basis.lower())
        if self.radial_basis not in ("bessel", "gaussian"):
            raise ValueError("DPA4C radial_basis must be bessel or gaussian")
        hidden = self.readout_hidden_features
        hidden = (128,) * 3 if hidden is None else tuple(map(index, hidden))
        if not hidden or min(hidden) < 1 or len(set(hidden)) != 1:
            raise ValueError("DPA4C readout_hidden_features must have equal positive widths")
        object.__setattr__(self, "readout_hidden_features", hidden)
        if self.readout_activation not in ("silu", "tanh"):
            raise ValueError("DPA4C readout_activation must be silu or tanh")

    @cached_property
    def _basis(self):
        return basis.bispectrum_tables(self.l_max, self.bispectrum_ranks)

    @property
    def descriptor_dim(self):
        gram = sum(w * (w + 1) // 2 for w in self.degree_channels[1:])
        bispectrum = sum(v.size for k, v in self._basis.items() if k.startswith("bispectrum_index_"))
        quartic = self.bispectrum_ranks[0] * self.bispectrum_ranks[1]
        return 2 * self.channels + 2 + gram + bispectrum + quartic

    @cached_property
    def _frozen(self):
        # Preserve the precision of saved coefficients, including checkpoints
        # initialized in float32 and later converted to float64.
        return {
            "calibration_mean": np.zeros(self.descriptor_dim),
            "calibration_inv_std": np.ones(self.descriptor_dim),
            **{k: v for k, v in self._basis.items() if v.size and v.dtype.kind == "f"},
        }

    def _torch_buffers(self):
        buffers = {
            "embeddings.onehot.type_mapper.index_to_Z": self.species,
            "embeddings.onehot.type_mapper.Z_to_index": self._type_table(),
            **{k: v for k, v in self._basis.items() if k not in self._frozen},
        }
        for d in range(1, 5):
            if d > self.l_max:
                buffers[f"projection_{d}"] = np.empty((0, 0))
            elif self.degree_channels[d] == self.bispectrum_ranks[d - 1]:
                buffers[f"projection_{d}"] = np.eye(self.degree_channels[d])
        return buffers

    def from_torch(self, state, *, prefix="", dtype=None):
        params = super().from_torch(state, prefix=prefix, dtype=dtype)
        for name, expected in self._frozen.items():
            array = np.asarray(params[name])
            if name.startswith("calibration_"):
                valid = np.isfinite(array).all() and (name == "calibration_mean" or (array > 0).all())
            else:
                valid = np.allclose(array, expected, rtol=1.e-6, atol=1.e-13)
            if not valid:
                raise ValueError(f"Incompatible Torch DPA4C buffer {prefix + name}")
        return params

    def shapes(self):
        c, modes = self.channels, self.radial_modes
        radial, pair = 8 * ceil(c / 3), 8 * ceil(2 * c / 3)
        shapes = {
            "element_embedding.weight": (self.num_elements, c),
            "readout.atomic_bias": (self.num_elements,),
            "radial_network.input.linear.weight": (self.n_radial, 2 * radial),
            "radial_network.output.linear.weight": (radial, c),
            "pair_network.input.linear.weight": (2 * c, 2 * pair),
            "pair_network.output.linear.weight": (pair, c * (2 + modes)),
        }
        if modes:
            shapes["radial_mode_head.linear.weight"] = (radial, modes)
        names = ("bessel_weights",) if self.radial_basis == "bessel" else ("offsets", "widths")
        for name in names:
            shapes["embeddings.radial." + name] = (self.n_radial,)
        for d, rank in enumerate(self.bispectrum_ranks, 1):
            width = self.degree_channels[d]
            if d <= 2:
                shapes[f"alignment_{d}"] = (width, width)
            if width != rank:
                shapes[f"projection_{d}"] = (width, rank)
        widths = (self.descriptor_dim, *self.readout_hidden_features, 1)
        layers = ("input", *(f"hidden.{i}" for i in range(len(self.readout_hidden_features) - 1)), "head")
        for name, a, b in zip(layers, widths, widths[1:]):
            shapes[f"readout.readout_{name}.linear.weight"] = (a, b)
            shapes[f"readout.readout_{name}.linear.bias"] = (b,)
        shapes.update({name: value.shape for name, value in self._frozen.items()})
        return shapes

    def trainable_mask(self):
        return {name: name not in self._frozen for name in self.shapes()}

    def parameter_groups(self):
        def group(name):
            if name.startswith(("embeddings.", "element_embedding.")):
                return "embedding"
            if name.startswith(("radial_", "pair_network.")):
                return "radial"
            if name.startswith("readout."):
                return "readout"
            return "invariants"
        return {name: group(name) for name in self.shapes()}

    def lora_targets(self):
        return {k: v for k, v in self.parameter_groups().items() if k.endswith(".linear.weight")}

    def initialize(self, seed, dtype):
        rng = np.random.default_rng(seed)
        shapes = self.shapes()
        params = dict(self._frozen)
        if self.radial_basis == "bessel":
            params["embeddings.radial.bessel_weights"] = np.arange(1, self.n_radial + 1) * np.pi / self.cutoff
        else:
            params["embeddings.radial.offsets"] = np.linspace(0, self.cutoff, self.n_radial)
            params["embeddings.radial.widths"] = np.full(self.n_radial, self.cutoff / (self.n_radial - 1))
        for name, shape in shapes.items():
            if name in params:
                continue
            if name == "element_embedding.weight":
                params[name] = rng.standard_normal(shape) / sqrt(self.channels)
            elif name.startswith("projection_"):
                params[name] = np.linalg.qr(rng.standard_normal(shape))[0]
            elif name.endswith((".weight", ".bias")):
                bound = 1 / sqrt(shapes[name.rsplit(".", 1)[0] + ".weight"][0])
                params[name] = rng.uniform(-bound, bound, shape)
            else:
                params[name] = np.zeros(shape)
        return {name: jnp.asarray(value, dtype=dtype) for name, value in params.items()}

    @jax.default_matmul_precision("highest")
    def atomic_energy(self, params, batch, positions):
        types = self.types(batch)
        project = batch.get("_projection", matmul)
        center, neighbor, vector, distance, active = geometry(batch, positions, squared_epsilon=1.e-14)
        active &= batch["node_mask"][center] & batch["node_mask"][neighbor]
        envelope = basis.cutoff_envelope(distance, active, self.cutoff)
        amplitude = pair_amplitude(
            params, basis.radial(params, distance, self.radial_basis), types[center], types[neighbor],
            channels=self.channels, radial_modes=self.radial_modes, project=project,
        )
        blocks, divisors = moments(
            center, vector / distance[:, None], amplitude, envelope, degree_channels=self.degree_channels,
            num_nodes=positions.shape[0], dtype=params["element_embedding.weight"].dtype,
        )
        descriptor = calibrated_descriptor(
            params, params["element_embedding.weight"][types], blocks[0][:, 0], divisors,
            invariants(params, blocks, self.bispectrum_ranks, self._basis),
        )
        atomic = readout(
            params, descriptor, types, hidden_features=self.readout_hidden_features,
            activation=self.readout_activation, project=project,
        )
        return jnp.where(batch["node_mask"], atomic, 0.)


def swiglu(params, name, inputs, *, project):
    gate, value = jnp.split(project(inputs, params[name + ".input.linear.weight"]), 2, axis=-1)
    hidden = jax.nn.silu(gate) * value
    return project(hidden, params[name + ".output.linear.weight"]), hidden


def pair_amplitude(params, radial_features, center, neighbor, *, channels, radial_modes, project):
    """Mix radial features using the ordered center and neighbor species indices."""
    radial, hidden = swiglu(params, "radial_network", radial_features, project=project)
    # The ordered species-pair network is evaluated once per type pair.
    embedding = params["element_embedding.weight"]
    left, right = jnp.broadcast_arrays(embedding[:, None], embedding[None])
    output, _ = swiglu(params, "pair_network", jnp.concatenate((left, right), axis=-1), project=project)
    scale, shift, mixing = jnp.split(jnp.tanh(0.1 * output), (channels, 2 * channels), axis=-1)
    amplitude = ((1. + scale[center, neighbor]) * radial
                 + (left + right + shift)[center, neighbor])
    if radial_modes:
        modes = project(hidden, params["radial_mode_head.linear.weight"])
        mixing = mixing[center, neighbor].reshape(len(radial_features), channels, radial_modes)
        amplitude += jnp.sum(mixing * modes[:, None], axis=-1)
    return amplitude


def moments(center, direction, amplitude, envelope, *, degree_channels, num_nodes, dtype):
    """Reduce edge contributions to normalized [atom, m, channel] blocks."""
    channels = degree_channels[0]
    # Scalars use the envelope once. Angular moments use its square.
    amplitude = amplitude * envelope[:, None]
    higher = basis.higher_harmonics(direction, len(degree_channels) - 1)
    # One neighbor reduction for both normalization factors and all l.
    messages = [envelope[:, None]**2, envelope[:, None]**4, amplitude]
    for d, width in enumerate(degree_channels[1:], 1):
        harmonic = direction if d == 1 else higher[:, d**2 - 4:(d + 1)**2 - 4]
        block = harmonic[:, :, None] * amplitude[:, None, :width] * envelope[:, None, None]
        messages.append(block.reshape(len(center), (2 * d + 1) * width))
    reduced = jax.ops.segment_sum(jnp.concatenate(messages, axis=1), center, num_nodes)
    divisors = jnp.sqrt(reduced[:, :2] + 0.25)
    scalar = reduced[:, 2:2 + channels] / divisors[:, :1]
    angular = reduced[:, 2 + channels:] / divisors[:, 1:]
    blocks = [scalar[:, None]]
    offset = 0
    for d, width in enumerate(degree_channels[1:], 1):
        end = offset + (2 * d + 1) * width
        blocks.append(angular[:, offset:end].reshape(num_nodes, 2 * d + 1, width))
        offset = end
    return [block.astype(dtype) for block in blocks], divisors.astype(dtype)


def invariants(params, blocks, ranks, tables):
    """Contract Gram, bispectrum and quartic terms in the saved descriptor order."""
    grams, bispectrum = [], []
    projected = {}
    for d, block in enumerate(blocks[1:], 1):
        width = block.shape[-1]
        if d <= 2:
            block = block @ (jnp.eye(width, dtype=block.dtype) + params[f"alignment_{d}"])
        gram = jnp.einsum("nmc,nmd->ncd", block, block)
        row, col = np.triu_indices(width)
        grams.append(gram[:, row, col] * jnp.asarray(np.where(row == col, 1., sqrt(2.)), gram.dtype))
        if width != ranks[d - 1]:
            block = block @ params[f"projection_{d}"]
        projected[d] = block

    # The normalized (1,1,2) tensor is -STF/sqrt(5). Reuse its vector
    # contraction in both the bispectrum and the quartic invariants.
    v = projected[1]
    stf = jnp.asarray(-sqrt(5.) * basis.coupling((1, 1, 2)), dtype=v.dtype)
    q = jnp.einsum("ijk,nkb->nbij", stf, projected[2])
    qv = jnp.einsum("nbij,nja->nbai", q, v)
    quartic = jnp.sum(qv**2, axis=-1).reshape(len(v), -1)
    for degrees in degree_triples(len(ranks)):
        name = "".join(map(str, degrees))
        if name == "112":
            full = -jnp.einsum("nia,nbci->nacb", v, qv) / sqrt(5.)
        elif name == "222":
            full = -sqrt(12. / 35.) * jnp.einsum("naij,nbjk,ncki->nabc", q, q, q)
        else:
            cg = jax.lax.stop_gradient(params["coupling_" + name])
            full = jnp.einsum("abc,nai,nbj,nck->nijk", cg, *(projected[d] for d in degrees))
        ids = tables["bispectrum_index_" + name]
        scale = jax.lax.stop_gradient(params["bispectrum_scale_" + name])
        bispectrum.append(full.reshape(len(v), -1)[:, ids] * scale)
    return [*grams, *bispectrum, quartic]


def calibrated_descriptor(params, embedding, scalar, divisors, contractions):
    raw = jnp.concatenate([embedding, scalar, divisors, *contractions], axis=1)
    mean = jax.lax.stop_gradient(params["calibration_mean"])
    inv_std = jax.lax.stop_gradient(params["calibration_inv_std"])
    return (raw - mean) * inv_std


def readout(params, descriptor, types, *, hidden_features, activation, project):
    def dense(x, name):
        prefix = f"readout.readout_{name}.linear."
        weight = params[prefix + "weight"]
        if name == "input":
            # A captured, constant input matrix can trigger an incorrect
            # GPU fusion with the descriptor in the FP64 force graph.
            weight = jax.lax.optimization_barrier(weight)
        return project(x, weight) + params[prefix + "bias"]

    activate = jax.nn.silu if activation == "silu" else jnp.tanh
    hidden = activate(dense(descriptor, "input"))
    for i in range(len(hidden_features) - 1):
        hidden = hidden + activate(dense(hidden, f"hidden.{i}"))
    return dense(hidden, "head")[:, 0] + params["readout.atomic_bias"][types]
