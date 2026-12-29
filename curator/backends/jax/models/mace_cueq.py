"""cuEquivariance implementations of the two tensor contractions in JAX MACE.

Descriptors are made once from the actual Clebsch–Gordan and product tables.
A segment is one magnetic component with all its channels. Keeping the original
path order (including redundant paths) leaves the parameters, their gradients
and optimizer slots in the original coordinates throughout training.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from functools import lru_cache

import jax
import jax.numpy as jnp
import numpy as np

from curator.native.mace.tiles import channel_polynomial, projection_plan
from .mace import _coupling_paths, _product_basis
from .mace_projected import apply_polynomial, cached, edge_product


@lru_cache(maxsize=64)
def _linear_map(inputs, outputs):
    import cuequivariance as cue

    d = cue.SegmentedTensorProduct.from_subscripts("uv,u,v")
    d.add_path(None, None, None, c=1., dims={"u": inputs, "v": outputs})
    return cue.SegmentedPolynomial(d.operands[:2], d.operands[2:], [((0, 1, 2), d)])


def indexed_species(table, types):
    """Group only the skip inputs, without changing graph, edge or feature order.

    cuEq's indexed GEMM takes one count per weight matrix. Prefix counts
    give each atom a unique temporary slot. Reuse the same permutation across
    layers and angular orders, and keep the trainable tables in archive order.
    """
    import cuequivariance_jax as cuex

    labels = jnp.arange(len(table))
    matches = types[:, None] == labels
    # The public loader checks species. For unchecked inputs retain a valid
    # partition for the CUDA call and mark the offending feature as invalid.
    known = matches.any(axis=1)
    members = (matches | (~known[:, None] & (labels == 0))).astype(jnp.int32)
    # Give every species one zero input. Empty intervals in the reference
    # indexed-linear transpose would otherwise reduce a neighbouring row.
    counts = members.sum(axis=0, dtype=jnp.int32) + 1
    starts = jnp.cumsum(counts, dtype=jnp.int32) - counts
    slots = jnp.cumsum(members, axis=0, dtype=jnp.int32) + starts - 1
    inverse = (slots * members).sum(axis=1, dtype=jnp.int32)
    embedding = members.astype(table.dtype) @ table

    def mix(x, weights):
        n, inputs, dim = x.shape
        outputs = weights.shape[-1]
        size = n + len(counts)
        ordered = jnp.zeros((size, dim, inputs), x.dtype).at[inverse].set(x.swapaxes(1, 2), unique_indices=True)
        y, = cuex.segmented_polynomial(
            _linear_map(inputs, outputs), [weights.reshape(len(weights), -1), ordered.reshape(size * dim, inputs)],
            [jax.ShapeDtypeStruct((size * dim, outputs), x.dtype)],
            [cuex.Repeats(counts * dim), None, None], method="indexed_linear", name="mace_skip",
        )
        result = y.reshape(size, dim, outputs).swapaxes(1, 2)
        return jnp.take(result, inverse, axis=0, unique_indices=True)

    return jnp.where(known[:, None], embedding, jnp.nan), mix


def _edge(cue, channels, inputs, lmax, paths, *, grouped=False):
    """An indexed input and output implement the gather and scatter in the same operation."""
    d = cue.SegmentedTensorProduct.from_subscripts("u,iu,j,ku+ijk")
    for ell in inputs:
        d.add_segment(1, (2 * ell + 1, channels))
    for ell in range(lmax + 1):
        d.add_segment(2, (2 * ell + 1,))
    groups = [[] for _ in range(lmax + 1)]
    offset = 0
    for i, harmonic, target, cg in paths:
        d.add_path(None, i, harmonic, None, c=cg)
        end = offset + 2 * target + 1
        groups[target].extend(range(offset, end))
        offset = end
    d = d.flatten_coefficient_modes()
    splits = None
    if grouped:
        # Group outputs by angular degree in the descriptor. Filter slots,
        # paths, and the order inside each degree stay in checkpoint order.
        order = tuple(i for group in groups for i in group)
        output = d.operands[3]
        if (sorted(order) == list(range(output.num_segments))
                and all(segment == (channels,) for segment in output.segments)):
            if order != tuple(range(len(order))):
                d = d.permute_segments(3, order)
            splits = tuple(np.cumsum([len(g) for g in groups[:-1]]).tolist())
    poly = cue.SegmentedPolynomial(d.operands[:-1], d.operands[-1:], [((0, 1, 2, 3), d)])
    return poly, tuple(tuple(g) for g in groups), splits


def _reduced_terms(model, i, outputs, degree):
    indices, matrix, parts = _product_basis(model.lmax, model.parity, degree, outputs)
    for ell, mul, section in parts:
        tensor = matrix[:, section].reshape(len(matrix), mul, 2 * ell + 1)
        row, w, m = np.nonzero(tensor)
        yield f"products.{i}.order{degree}.{ell}.weight", mul, w, indices[:, row], m, tensor[row, w, m]


def _symmetric(cue, model, layer):
    """Compile sparse monomials without assuming a library-specific U-matrix convention."""
    i, _, outputs, order = layer
    channels = model.num_features
    dims = tuple(2 * ell + 1 for ell in outputs)
    offsets = np.cumsum((0, *dims))
    polys, names = [], []
    for degree in range(1, order + 1):
        terms = _reduced_terms(model, i, outputs, degree)
        d = cue.SegmentedTensorProduct.from_subscripts(",".join(["u"] * (degree + 2)))
        for slot in range(1, degree + 1):
            d.add_segments(slot, [(channels,)] * (model.lmax + 1)**2)
        d.add_segments(degree + 1, [(channels,)] * sum(dims))
        for ell, (key, width, w, xs, m, values) in enumerate(terms):
            names.append(key)
            start = d.operands[0].num_segments
            d.add_segments(0, [(channels,)] * width)
            for path in zip(w + start, *xs, m + offsets[ell], values, strict=True):
                d.add_path(*map(int, path[:-1]), c=path[-1])
        op = [0] + [1] * degree + [2]
        polys.append(cue.SegmentedPolynomial(d.operands[:2], d.operands[-1:], [(op, d)]))
    poly = cue.SegmentedPolynomial.stack(polys, [True, False, False])
    return poly.unsymmetrize_for_identical_operands(), tuple(names), tuple(offsets[1:-1])


@dataclass(frozen=True)
class _Kernels:
    edge: object
    groups: tuple
    symmetric: object
    names: tuple
    splits: tuple
    edge_splits: tuple | None = None

    def convolve(self, nodes, src, dst, sh, filters):
        n, channels = nodes[0].shape[:2]
        if not len(src):
            return jnp.zeros((n, self.edge.outputs[0].size // channels, channels), nodes[0].dtype)
        x = jnp.concatenate([v.swapaxes(1, 2).reshape(n, -1) for v in nodes], axis=1)
        y = edge_product(self.edge, filters.reshape(len(src), -1), x, sh, src, dst)
        return y.reshape(n, -1, channels)

    def projected_messages(self, nodes, src, dst, sh, hidden, weight, project, *, avg_num_neighbors=None):
        """Project the final radial features in the same loop as the indexed cuEq contraction."""
        n, channels = nodes[0].shape[:2]
        inputs, outputs = weight.shape
        paths = outputs // channels
        width, parts, capacity = projection_plan(len(src), paths, channels, hidden.dtype.itemsize)
        share = capacity and capacity * parts <= np.iinfo(np.int32).max and _can_share(hidden)
        if parts == 1 and not share:
            return self.grouped_messages(nodes, src, dst, sh, project(hidden, weight),
                                         avg_num_neighbors=avg_num_neighbors)

        # Channelwise connectivity makes each tile independent. Reorder only
        # node features and the small trainable [input, path, channel] matrix.
        # Edge indices, harmonics and the earlier radial layers remain shared.
        w = weight.reshape(inputs, paths, parts, width).transpose(2, 0, 1, 3)
        x = jnp.concatenate(nodes, axis=-1).reshape(n, parts, width, -1).transpose(1, 0, 3, 2)
        tiles = w.reshape(parts, inputs, -1), x.reshape(parts, n, -1)

        # XLA reserves the value tape even in the overflow branch. There
        # both a filter and its adjoint are live, so give each half a tile
        # to keep their combined workspace within one indexed adjoint.
        size = width // 2 if share else width
        plain_edge = channel_polynomial(self.edge, size)

        def contract(pair):
            matrix, features = pair
            filters = project(hidden, matrix)
            y = edge_product(plain_edge, filters, features, sh, src, dst)
            return y.reshape(n, -1, size)

        body = jax.checkpoint(contract, prevent_cse=False)
        if not share:
            return self._group(jax.lax.map(body, tiles), avg_num_neighbors)

        from curator.native.mace import compact

        rows, index, fits = compact(jax.lax.stop_gradient(hidden), capacity)
        edge = self.edge if parts == 1 else channel_polynomial(self.edge, width)

        def shared():
            # Order columns of the small weight matrix by tile before the
            # GEMM. The projection is already [row, tile, path * width].
            # cuEq reads this as a table, without stacking a scan's worth
            # of output filters or copying each one into a larger tape.
            packed = w.swapaxes(0, 1).reshape(inputs, outputs)
            values = project(jax.lax.stop_gradient(hidden)[rows], jax.lax.stop_gradient(packed))
            table = values.reshape(capacity * parts, -1)
            offsets = index * parts

            def indexed(args):
                matrix, features, tile = args
                y = cached(edge, project, hidden, matrix, features, sh, src, dst, table, offsets + tile)
                return y.reshape(n, -1, width)

            return jax.lax.map(indexed, (*tiles, jnp.arange(parts, dtype=index.dtype)))

        def overflow(pair):
            # Join the two halves within this tile. Both branches now
            # return the same layout and share a single unsplit cotangent.
            def halves(a):
                return a.reshape(len(a), -1, 2, size).transpose(2, 0, 1, 3).reshape(2, len(a), -1)

            y = jax.lax.map(body, tuple(map(halves, pair)))
            return y.transpose(1, 2, 0, 3).reshape(n, -1, width)

        y = jax.lax.cond(fits, shared, lambda: jax.lax.map(overflow, tiles))
        return self._group(y, avg_num_neighbors)

    def grouped_messages(self, nodes, src, dst, sh, filters, *, avg_num_neighbors=None):
        return self._group(self.convolve(nodes, src, dst, sh, filters), avg_num_neighbors)

    def _group(self, y, avg_num_neighbors):
        """Split by angular degree and restore the linear input layout."""
        if avg_num_neighbors is not None:
            y = y / avg_num_neighbors
        n = y.shape[-3]
        result = []
        # A split transposes to one concatenate. Separate slices would need a
        # full-size padded result for each angular degree.
        chunks = (jnp.split(y, self.edge_splits, axis=-2) if self.edge_splits is not None
                  else (y[..., indices, :] for indices in self.groups))
        for ell, chunk in enumerate(chunks):
            width = 2 * ell + 1
            # Grouped [path, m, channel] outputs go to [channel, path, m].
            block = chunk.swapaxes(-2, -1)
            if y.ndim == 4:
                block = jnp.moveaxis(block, 0, 1)
            result.append(block.reshape(n, -1, width))
        return result

    def contract(self, params, types, density):
        n, channels = density.shape[:2]
        # Assemble inside the differentiable program. Never bake trainable
        # weights into descriptors, including when a species is absent.
        weights = [params[k].swapaxes(1, 2) for k in self.names]
        w = jnp.concatenate(weights, axis=1).reshape(len(weights[0]), -1)
        x = density.swapaxes(1, 2).reshape(n, -1)
        y = apply_polynomial(self.symmetric, [w, x], n, [types, None, None], "mace_symmetric")
        return jnp.split(y.reshape(n, -1, channels).swapaxes(1, 2), self.splits, axis=2)


def _can_share(hidden):
    from curator.native import _cuda_build

    return (hidden.dtype in (jnp.float32, jnp.float64)
            and _cuda_build.jax_cuda_array(hidden) and _cuda_build.available())


def _on_cuda():
    # The trainer can explicitly select a CPU even on a CUDA host.
    device = jax.config.jax_default_device
    if device is None or isinstance(device, str):
        device = jax.local_devices(backend=device)[0]
    return device.platform == "gpu" and "cuda" in device.client.platform_version.lower()


def _load_cueq(*, cuda):
    import cuequivariance as cue
    from cuequivariance_jax import Repeats, segmented_polynomial  # noqa: F401
    if cuda:
        # The JAX frontend defers these imports until lowering. Load the FFI
        # bindings now so a missing shared library is caught before tracing.
        from cuequivariance_ops_jax import indexed_linear, uniform_1d  # noqa: F401
    return cue


def kernels(model):
    """Prefer cuEq on CUDA. A pinned backend is required even for CPU reference runs."""
    pinned = model.backend == "cueq"
    cuda = _on_cuda()
    if not cuda and not pinned:
        return None
    try:
        cue = _load_cueq(cuda=cuda)
    except (ImportError, OSError, AttributeError, RuntimeError) as exc:
        if pinned:
            raise ImportError("JAX wrapper.backend=cueq needs cuequivariance-jax and matching CUDA ops") from exc
        logging.getLogger(__name__).warning("JAX MACE cuEq unavailable, falling back to e3nn (%s)", exc)
        return None

    # Errors in the requested model or its coefficient tables must propagate.
    result = []
    for layer in model._layers():
        _, inputs, _, _ = layer
        paths = _coupling_paths(model.lmax, model.parity, inputs)
        edge, groups, splits = _edge(cue, model.num_features, inputs, model.lmax, paths, grouped=True)
        result.append(_Kernels(edge, groups, *_symmetric(cue, model, layer), splits))
    return tuple(result)
