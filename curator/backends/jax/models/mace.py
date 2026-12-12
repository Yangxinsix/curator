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
from operator import index

import e3nn_jax as e3
import jax
import jax.numpy as jnp
import numpy as np


def _irreps(lmax, parity):
    return e3.Irreps.spherical_harmonics(lmax, p=-1 if parity else 1)


@lru_cache(maxsize=32)
def _couplings(lmax, parity, inputs):
    """Pack all allowed (input, spherical harmonic, output) paths by input.

    One channelwise radial weight applies to all m components of a path.
    Separate the angular map from the radial filters so the angular matrices
    do not carry a channel dimension.
    """
    irreps = _irreps(lmax, parity)
    blocks = []
    outputs = [[] for _ in irreps]
    path = offset = 0
    for ell in inputs:
        incoming = irreps[ell].ir
        basis, radial = [], []
        for harmonic, section in zip(irreps, irreps.slices()):
            for _, target in irreps:
                if target not in incoming * harmonic.ir:
                    continue
                cg = e3.clebsch_gordan(ell, harmonic.ir.l, target.l)
                block = np.zeros((incoming.dim, irreps.dim, target.dim))
                block[:, section, :] = cg
                basis.append(block)
                radial.extend([path] * target.dim)
                outputs[target.l].extend(range(offset, offset + target.dim))
                offset += target.dim
                path += 1
        blocks.append((np.concatenate(basis, axis=-1), np.asarray(radial, np.int32)))
    return blocks, [np.asarray(group, np.int32) for group in outputs], path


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


def _mix(features, weights):
    """Mix channels, sharing coefficients across all components of an irrep."""
    equation = "nci,cq->nqi" if weights.ndim == 2 else "nci,ncq->nqi"
    return jnp.einsum(equation, features, weights)


@dataclass(frozen=True)
class MACE:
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

    def _interaction(self, params, nodes, i, inputs, types, src, dst, radial, sh):
        name = f"interactions.{i}"
        n, c = len(types), self.num_features
        blocks, components, paths = _couplings(self.lmax, self.parity, inputs)
        filters = radial
        for k in range(len(self.radial_MLP)):
            # Approximately unit second moment for SiLU on a normal input.
            filters = 1.676 * jax.nn.silu(filters @ params[f"{name}.radial.{k}.weight"])
        filters = filters @ params[f"{name}.radial.{len(self.radial_MLP)}.weight"]
        filters = filters.reshape(len(src), c, paths)

        projected = []
        for ell, (basis, paths_for_m) in zip(inputs, blocks):
            features = _mix(nodes[ell], params[f"{name}.linear_up.{ell}.weight"])
            angular = jnp.einsum("ej,ijk->eik", sh, jnp.asarray(basis, sh.dtype))
            messages = jnp.einsum("eci,eik->eck", features[src], angular)
            messages = messages * filters[:, :, paths_for_m]
            projected.append(jax.ops.segment_sum(messages, dst, num_segments=n))
        aggregate = jnp.concatenate(projected, axis=-1) / self.avg_num_neighbors
        density = []
        for ell, group in enumerate(components):
            block = aggregate[:, :, group].reshape(n, c * (len(group) // (2 * ell + 1)), 2 * ell + 1)
            block = _mix(block, params[f"{name}.linear.{ell}.weight"])
            if i == 0:
                block = _mix(block, params[f"{name}.skip_tp.{ell}.weight"][types])
            density.append(block)
        return jnp.concatenate(density, axis=-1)

    def _product(self, params, nodes, i, outputs, order, types, density):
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
        for ell in outputs:
            result[ell] = _mix(result[ell], params[f"products.{i}.linear.{ell}.weight"])
            if i:
                skip = params[f"interactions.{i}.skip_tp.{ell}.weight"][types]
                result[ell] += _mix(nodes[ell], skip)
        return result

    def atomic_energy(self, params, batch, positions):
        # Curator MACE propagates column 0 -> column 1 on directed edges.
        src, dst = batch["_edge_index"].T
        image = batch["_image_index"]
        shift = jnp.einsum("ei,eij->ej", batch["_cell_shift"], batch["cell"][image[src]])
        delta = positions[dst] - positions[src] + shift
        valid = batch["edge_mask"] & batch["node_mask"][src] & batch["node_mask"][dst]
        delta = jnp.where(valid[:, None], delta, jnp.ones_like(delta))
        distance = jnp.linalg.norm(delta, axis=-1)
        radial = _radial(distance, valid, self.cutoff, self.num_basis, self.power)
        sh = e3.spherical_harmonics(
            _irreps(self.lmax, self.parity), delta / distance[:, None],
            normalize=False, normalization="component", algorithm=("recursive", "dense"),
        ).array

        matches = batch["atomic_numbers"][:, None] == jnp.asarray(self.species)
        types = jnp.argmax(matches, axis=1)
        nodes = {0: params["embeddings.chemical_embedding.weight"][types, :, None]}
        energy = jnp.zeros(len(types), dtype=positions.dtype)
        for i, inputs, outputs, order in self._layers():
            density = self._interaction(params, nodes, i, inputs, types, src, dst, radial, sh)
            nodes = self._product(params, nodes, i, outputs, order, types, density)
            scalar = nodes[0][:, :, 0]
            if i == self.num_interactions - 1:
                scalar = scalar @ params[f"readout.{i}.hidden.weight"]
                scalar = {"silu": jax.nn.silu, "abs": jnp.abs, "tanh": jnp.tanh,
                          "none": lambda x: x}[self.gate](scalar)
            energy += (scalar @ params[f"readout.{i}.linear.weight"])[:, 0]
        # Unknown real elements must never silently become the first species.
        energy = jnp.where(matches.any(axis=1) | ~batch["node_mask"], energy, jnp.nan)
        return jnp.where(batch["node_mask"], energy, 0.)

    def energy(self, params, batch, positions):
        atomic = self.atomic_energy(params, batch, positions)
        return jax.ops.segment_sum(atomic, batch["_image_index"], num_segments=len(batch["n_atoms"]))

    def predict(self, params, batch):
        def total(positions):
            energies = self.energy(params, batch, positions)
            return energies.sum(), energies

        grad, energies = jax.grad(total, has_aux=True)(batch["positions"])
        return energies, -grad


def build_mace(rep, species, avg_num_neighbors):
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
    unsupported = set(rep) - set(MACE.__dataclass_fields__)
    if unsupported:
        raise ValueError(f"Unsupported JAX MACE settings: {sorted(unsupported)}")
    return MACE(species=tuple(species), **rep)
