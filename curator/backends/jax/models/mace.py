"""Single-energy MACE with JAX-native geometry, interactions and product bases.

The model follows Curator's real agnostic first/residual blocks. Each channel
of the neighbor density is contracted in a reduced symmetric power basis.
This changes the coordinates and number of product weights relative to
Curator's Torch U tensors. Only native JAX MACE checkpoints are supported.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from itertools import combinations_with_replacement
from math import isfinite, sqrt
from operator import index, matmul

import e3nn_jax as e3
import jax
import jax.numpy as jnp
import numpy as np

from .. import ops
from ..distributed import exchange_nodes
from .equivariant import mix_channels


def _irreps(lmax, parity):
    return e3.Irreps.spherical_harmonics(lmax, p=-1 if parity else 1)


def _coupling_paths(lmax, parity, inputs):
    """Yield the radial-filter order shared by both message implementations."""
    irreps = _irreps(lmax, parity)
    for i, ell in enumerate(inputs):
        incoming = irreps[ell].ir
        for _, harmonic in irreps:
            for _, target in irreps:
                if target in incoming * harmonic:
                    yield i, harmonic.l, target.l, e3.clebsch_gordan(ell, harmonic.l, target.l)


@lru_cache(maxsize=32)
def _couplings(lmax, parity, inputs):
    """Pack all allowed (input, spherical harmonic, output) paths by input.

    One channelwise radial weight applies to all m components of a path.
    Separate the angular map from the radial filters so the angular matrices
    do not carry a channel dimension.
    """
    irreps = _irreps(lmax, parity)
    blocks = [([], []) for _ in inputs]
    outputs = [[] for _ in irreps]
    slices = irreps.slices()
    offset = 0
    paths = list(_coupling_paths(lmax, parity, inputs))
    for path, (i, ell, target, cg) in enumerate(paths):
        width = cg.shape[-1]
        block = np.zeros((cg.shape[0], irreps.dim, width))
        block[:, slices[ell], :] = cg
        blocks[i][0].append(block)
        blocks[i][1].extend([path] * width)
        outputs[target].extend(range(offset, offset + width))
        offset += width
    packed = [(np.concatenate(b, axis=-1), np.asarray(p, np.int32)) for b, p in blocks]
    return packed, [np.asarray(group, np.int32) for group in outputs], len(paths)


@lru_cache(maxsize=32)
def _product_basis(lmax, parity, degree, outputs):
    """Static coefficients of Sym^degree(density) in a real irrep basis.

    Coalesce permutations of identical monomials before tracing. With lmax=3
    this stores 816 cubic monomials per channel instead of a 16^3 outer product.
    """
    source = _irreps(lmax, parity)
    reduced = e3.reduced_symmetric_tensor_product_basis(
        source, degree, keep_ir=[source[ell].ir for ell in outputs]
    )
    # Accumulate all ordered permutations including repeated indices.
    indices = np.asarray(list(combinations_with_replacement(range(source.dim), degree)))
    multiplicity = np.ones(len(indices))
    for i in range(1, degree):
        repeats = (indices[:, :i] == indices[:, i:i + 1]).sum(axis=1)
        multiplicity *= (i + 1) / (repeats + 1)
    matrix = np.asarray(reduced.array)[tuple(indices.T)] * multiplicity[:, None]
    used = np.any(matrix != 0, axis=1)
    parts = tuple((ir.l, mul, section) for (mul, ir), section
                  in zip(reduced.irreps, reduced.irreps.slices()))
    return indices[used].T.astype(np.int32), matrix[used], parts


@jax.custom_jvp
def compact_silu(x):
    """SiLU with a single array of slopes saved for the pullback."""
    return jax.nn.silu(x)


@compact_silu.defjvp
def _compact_silu_jvp(primals, tangents):
    x, = primals
    dx, = tangents
    # SiLU is pointwise, so a unit tangent gives the entire diagonal.
    # Compute it on the primal side: the transpose needs only slope, not
    # separate input, sigmoid and sigmoid-derivative arrays. Differentiating
    # the native JVP again also keeps force training on the same SiLU rule.
    value, slope = jax.jvp(jax.nn.silu, (x,), (jnp.ones_like(x),))
    return value, slope * dx


def _radial(distance, mask, cutoff, num_basis, power):
    x = jnp.minimum(distance / cutoff, 1.)
    # Factored DimeNet polynomial: value and first two derivatives vanish
    # at the cutoff, avoiding cancellation of large terms in float32.
    polynomial = 0.
    for k in reversed(range(power)):
        polynomial = (k + 1) * (k + 2) / 2 + x * polynomial
    envelope = jnp.where(mask, (1. - x) ** 3 * polynomial, 0.)
    frequencies = jnp.arange(1, num_basis + 1, dtype=distance.dtype)
    bessel = jnp.sin(jnp.pi * x[:, None] * frequencies) / distance[:, None]
    return sqrt(2. / cutoff) * bessel * envelope[:, None]


@dataclass(frozen=True)
class MACE:
    receiver_column = 1  # Messages propagate from column 0 to column 1.

    species: tuple[int, ...]
    avg_num_neighbors: float
    cutoff: float = 5.
    num_interactions: int = 3
    num_features: int = 32
    num_basis: int = 8
    power: int = 6
    lmax: int = 3
    parity: bool = True
    correlation: int | tuple[int, ...] = 3
    radial_MLP: tuple[int, ...] = (64, 64, 64)
    hidden_degrees: tuple[int, ...] | None = None
    mlp_features: int | None = None
    gate: str = "silu"
    backend: str = "e3nn"

    def __post_init__(self):
        # JSON checkpoints round-trip tuples as lists. Keep model metadata
        # immutable and hashable when used as a static JAX argument.
        species = tuple(index(z) for z in self.species)
        if not species or len(set(species)) != len(species) or not all(1 <= z <= 118 for z in species):
            raise ValueError("MACE species must be unique atomic numbers from 1 to 118")
        if not isfinite(self.cutoff) or self.cutoff <= 0:
            raise ValueError("MACE cutoff must be positive and finite")
        if not isfinite(self.avg_num_neighbors) or self.avg_num_neighbors <= 0:
            raise ValueError("MACE avg_num_neighbors must be positive and finite")
        if not 0 <= self.lmax <= 3:
            raise ValueError("JAX MACE supports lmax from 0 to 3")
        if self.power < 2 or min(self.num_features, self.num_interactions, self.num_basis) < 1:
            raise ValueError("MACE requires power >= 2 and positive feature, interaction and basis counts")
        degrees = (tuple(range(self.lmax + 1)) if self.hidden_degrees is None
                   else tuple(self.hidden_degrees))
        if tuple(sorted(set(degrees))) != degrees or not degrees or degrees[0] != 0 or degrees[-1] > self.lmax:
            raise ValueError("MACE hidden degrees must be unique, ordered and include the scalar")
        orders = self.correlation
        if isinstance(orders, (int, np.integer)):
            orders = (orders,) * self.num_interactions
        orders = tuple(index(k) for k in orders)
        if len(orders) != self.num_interactions or not all(1 <= k <= 3 for k in orders):
            raise ValueError("JAX MACE correlation must be 1..3, once or per interaction")
        widths = tuple(index(width) for width in self.radial_MLP)
        mlp = max(1, self.num_features // 2) if self.mlp_features is None else self.mlp_features
        if min((*widths, mlp)) < 1:
            raise ValueError("MACE radial_MLP and MLP_irreps widths must be positive")
        if self.gate not in {"silu", "abs", "tanh", "none"}:
            raise ValueError("Unsupported MACE gate")
        for name, value in (("species", species), ("correlation", orders), ("radial_MLP", widths),
                            ("hidden_degrees", degrees), ("mlp_features", mlp)):
            object.__setattr__(self, name, value)

        if self.backend in ("auto", "cueq"):
            from .mace_cueq import kernels
            operations = kernels(self)
            object.__setattr__(self, "backend", "cueq" if operations is not None else "e3nn")
        elif self.backend == "e3nn":
            operations = None
        else:
            raise ValueError(f"Unsupported JAX MACE wrapper.backend {self.backend!r}")
        # Keep compiled descriptors out of asdict(), hashes and checkpoints.
        object.__setattr__(self, "_kernels", operations)

    def _layers(self):
        for i, order in enumerate(self.correlation):
            inputs = (0,) if i == 0 else self.hidden_degrees
            outputs = (0,) if i == self.num_interactions - 1 else self.hidden_degrees
            yield i, inputs, outputs, order

    def shapes(self):
        c, z = self.num_features, len(self.species)
        shapes = {"embeddings.chemical_embedding.weight": (z, c)}
        for i, inputs, outputs, order in self._layers():
            prefix = f"interactions.{i}"
            _, components, paths = _couplings(self.lmax, self.parity, inputs)
            for ell in inputs:
                shapes[f"{prefix}.linear_up.{ell}.weight"] = (c, c)
            widths = (self.num_basis, *self.radial_MLP, c * paths)
            for k, dims in enumerate(zip(widths, widths[1:])):
                shapes[f"{prefix}.radial.{k}.weight"] = dims
            for ell, component in enumerate(components):
                shapes[f"{prefix}.linear.{ell}.weight"] = (c * len(component) // (2 * ell + 1), c)
            for ell in (outputs if i else range(self.lmax + 1)):
                shapes[f"{prefix}.skip_tp.{ell}.weight"] = (z, c, c)
            for degree in range(1, order + 1):
                _, _, parts = _product_basis(self.lmax, self.parity, degree, outputs)
                for ell, mul, _ in parts:
                    shapes[f"products.{i}.order{degree}.{ell}.weight"] = (z, c, mul)
            for ell in outputs:
                shapes[f"products.{i}.linear.{ell}.weight"] = (c, c)
            if i == self.num_interactions - 1:
                shapes[f"readout.{i}.hidden.weight"] = (c, self.mlp_features)
                shapes[f"readout.{i}.linear.weight"] = (self.mlp_features, 1)
            else:
                shapes[f"readout.{i}.linear.weight"] = (c, 1)
        return shapes

    def parameter_groups(self):
        def group(name):
            if not name.startswith("interactions."):
                return name.split(".")[0]
            decay = ".linear." in name or ".skip_tp." in name
            return "interactions_decay" if decay else "interactions_no_decay"
        return {name: group(name) for name in self.shapes()}

    def lora_targets(self):
        return {name: name.split(".")[0] for name, shape in self.shapes().items() if len(shape) == 2}

    def initialize(self, seed, dtype):
        rng = np.random.default_rng(seed)
        params = {}
        for name, shape in self.shapes().items():
            if name.startswith("embeddings."):
                fan_in = 1
            elif ".order" in name:
                fan_in = shape[-1]
            else:
                fan_in = shape[-2]
            params[name] = jnp.asarray(rng.normal(0., fan_in**-.5, shape), dtype=dtype)
        return params

    def _interaction(self, params, nodes, i, inputs, mix_species, src, dst, radial, sh, kernels, project=matmul):
        """Accumulate edge messages into a channel-major neighbor density."""
        name = f"interactions.{i}"
        n, c = len(nodes[inputs[0]]), self.num_features
        radial_depth = len(self.radial_MLP)
        filters = radial
        silu = jax.nn.silu if kernels is None else compact_silu
        for k in range(radial_depth):
            # Approximately unit second moment for SiLU on a normal input.
            filters = 1.676 * silu(project(filters, params[f"{name}.radial.{k}.weight"]))
        weight = params[f"{name}.radial.{radial_depth}.weight"]
        up = [mix_channels(nodes[ell], params[f"{name}.linear_up.{ell}.weight"]) for ell in inputs]
        if kernels is None:
            blocks, components, paths = _couplings(self.lmax, self.parity, inputs)
            filters = project(filters, weight).reshape(len(src), c, paths)
            projected = []
            for features, (basis, paths_for_m) in zip(up, blocks, strict=True):
                angular = jnp.einsum("ej,ijk->eik", sh, jnp.asarray(basis, sh.dtype))
                messages = jnp.einsum("eci,eik->eck", features[src], angular)
                messages = messages * filters[:, :, paths_for_m]
                projected.append(jax.ops.segment_sum(messages, dst, num_segments=n))
            aggregate = jnp.concatenate(projected, axis=-1) / self.avg_num_neighbors
            messages = [aggregate[:, :, group].reshape(n, c * (len(group) // (2 * ell + 1)), 2 * ell + 1)
                        for ell, group in enumerate(components)]
        else:
            # cuEq takes [path, channel]. Permute the trainable columns before
            # projection so neither the filters nor their cotangents need an
            # edge-sized transpose. Checkpoints still use [channel, path].
            ordered = weight.reshape(len(weight), c, -1).swapaxes(1, 2).reshape(weight.shape)
            messages = kernels.projected_messages(up, src, dst, sh, filters, ordered, project,
                                                  avg_num_neighbors=self.avg_num_neighbors)
        density = []
        for ell, block in enumerate(messages):
            block = mix_channels(block, params[f"{name}.linear.{ell}.weight"])
            if i == 0:
                block = mix_species(block, params[f"{name}.skip_tp.{ell}.weight"])
            density.append(block)
        return jnp.concatenate(density, axis=-1)

    def _powers(self, params, i, outputs, order, types, density):
        result = dict.fromkeys(outputs, 0.)
        for degree in range(1, order + 1):
            indices, matrix, parts = _product_basis(self.lmax, self.parity, degree, outputs)
            products = density[:, :, indices[0]]
            for axis in indices[1:]:
                products = products * density[:, :, axis]
            reduced = products @ jnp.asarray(matrix, density.dtype)
            for ell, mul, section in parts:
                equivariant = reduced[:, :, section].reshape(*density.shape[:2], mul, 2 * ell + 1)
                weight = params[f"products.{i}.order{degree}.{ell}.weight"][types]
                result[ell] = result[ell] + jnp.einsum("ncmd,ncm->ncd", equivariant, weight)
        return result

    def _product(self, params, nodes, i, outputs, order, types, density, mix_species, kernels):
        if kernels is None:
            result = self._powers(params, i, outputs, order, types, density)
        else:
            result = dict(zip(outputs, kernels.contract(params, types, density), strict=True))
        for ell in outputs:
            result[ell] = mix_channels(result[ell], params[f"products.{i}.linear.{ell}.weight"])
            if i:
                result[ell] += mix_species(nodes[ell], params[f"interactions.{i}.skip_tp.{ell}.weight"])
        return result

    def atomic_energy(self, params, batch, positions):
        # Curator MACE propagates column 0 -> column 1 on directed edges.
        src, dst, direction, distance, valid = ops.edge_directions(batch, positions, mask_nodes=True)
        radial = _radial(distance[:, 0], valid, self.cutoff, self.num_basis, self.power)
        sh = e3.spherical_harmonics(
            _irreps(self.lmax, self.parity), direction,
            normalize=False, normalization="component", algorithm=("recursive", "dense"),
        ).array

        project = batch.get("_projection", matmul)
        matches = batch["atomic_numbers"][:, None] == jnp.asarray(self.species)
        types = jnp.argmax(matches, axis=1)
        table = params["embeddings.chemical_embedding.weight"]
        if self._kernels and len(types) > 1 and len(table) > 1:
            from .mace_cueq import indexed_species
            embedding, mix_species = indexed_species(table, types)
        else:
            embedding = table[types]

            def mix_species(features, weight):
                return mix_channels(features, weight[0] if self._kernels and len(weight) == 1 else weight[types])

        nodes = {0: embedding[:, :, None]}
        energy = jnp.zeros(len(types), dtype=positions.dtype)
        for i, inputs, outputs, order in self._layers():
            if i:
                nodes = exchange_nodes(batch, nodes)
            kernels = None if self._kernels is None else self._kernels[i]
            density = self._interaction(params, nodes, i, inputs, mix_species, src, dst, radial, sh, kernels, project)
            nodes = self._product(params, nodes, i, outputs, order, types, density, mix_species, kernels)
            scalar = nodes[0][:, :, 0]
            if i == self.num_interactions - 1:
                scalar = project(scalar, params[f"readout.{i}.hidden.weight"])
                scalar = {"silu": jax.nn.silu, "abs": jnp.abs, "tanh": jnp.tanh,
                          "none": lambda x: x}[self.gate](scalar)
            energy += project(scalar, params[f"readout.{i}.linear.weight"])[:, 0]
        # Unknown real elements must never silently become the first species.
        energy = jnp.where(matches.any(axis=1) | ~batch["node_mask"], energy, jnp.nan)
        return jnp.where(batch["node_mask"], energy, 0.)

    def energy(self, params, batch, positions):
        return ops.sum_per_graph(self.atomic_energy(params, batch, positions), batch)

    def predict(self, params, batch):
        """Return standardized energies and their conservative forces."""
        return ops.energy_and_forces(self.energy, params, batch)


def build_mace(rep, species, avg_num_neighbors, *, backend=None):
    """Translate the built-in Hydra preset into immutable, serializable options."""
    rep = dict(rep)
    rep.pop("_target_", None)
    rep.pop("species", None)
    count = rep.pop("num_elements", None)
    if count is not None and count != len(species):
        raise ValueError("MACE num_elements must match the resolved species")
    if rep.get("avg_num_neighbors") in (None, "auto"):
        rep["avg_num_neighbors"] = avg_num_neighbors
    hidden = rep.pop("hidden_irreps", None)
    if hidden is not None:
        irreps = e3.Irreps(hidden).regroup()
        parity = rep.get("parity", True)
        if not irreps or len({mul for mul, _ in irreps}) != 1 or any(
            ir.p != ((-1) ** ir.l if parity else 1) for _, ir in irreps
        ):
            raise ValueError("MACE hidden_irreps require one common multiplicity and compatible parity")
        rep.update(lmax=irreps.lmax, num_features=irreps[0].mul,
                   hidden_degrees=tuple(ir.l for _, ir in irreps))
    elif rep.get("num_features") is None:
        rep["num_features"] = 32
    mlp = rep.pop("MLP_irreps", None)
    if mlp is not None:
        irreps = e3.Irreps(mlp).regroup()
        if len(irreps) != 1 or str(irreps[0].ir) != "0e":
            raise ValueError("MACE MLP_irreps must be scalar 0e")
        rep["mlp_features"] = irreps[0].mul
    if rep.get("radial_MLP") is None:
        rep.pop("radial_MLP", None)
    rep["gate"] = str(rep.get("gate", "silu")).lower()
    if "backend" in rep:
        raise ValueError("Select JAX MACE operators with wrapper.backend")
    unsupported = set(rep) - set(MACE.__dataclass_fields__)
    if unsupported:
        raise ValueError(f"Unsupported JAX MACE settings: {sorted(unsupported)}")
    return MACE(species=tuple(species), backend="e3nn" if backend is None else backend, **rep)
