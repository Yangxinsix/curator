"""Use an indexed cache for the *value* of a channelwise radial projection.

The Clebsch--Gordan contraction is trilinear in filters, node features and
angular features. Its filter adjoint depends on the latter two only. Reading
the same filter twice therefore does not require tying the two adjoints.
"""
from functools import lru_cache, partial

import jax
from jax.extend import core
from jax.interpreters import ad, batching, mlir


def apply_polynomial(poly, args, rows, indices, name):
    import cuequivariance_jax as cuex

    out, = cuex.segmented_polynomial(
        poly, args, [jax.ShapeDtypeStruct((rows, -1), args[0].dtype)], indices,
        method="uniform_1d", name=name,
    )
    return out


def edge_product(edge, filters, x, sh, src, dst, index=None):
    return apply_polynomial(edge, [filters, x, sh], len(x), [index, src, None, dst], "mace_edges")


@lru_cache(maxsize=32)
def _reverse(edge):
    return edge.backward([True, True, True], [True])[0]


def _adjoints(edge, filters, x, sh, src, dst, index, bar):
    """Read cached filter rows, write separate full-length filter gradients."""
    import cuequivariance_jax as cuex

    shapes = [jax.ShapeDtypeStruct((n, -1), a.dtype)
              for n, a in ((len(src), filters), (len(x), x), (len(sh), sh))]
    return cuex.segmented_polynomial(
        _reverse(edge), [filters, x, sh, bar], shapes,
        [index, src, None, dst, None, src, None],
        method="uniform_1d", name="mace_edges_pullback",
    )


def _plain(h, w, x, sh, src, dst, *, edge, project):
    return edge_product(edge, project(h, w), x, sh, src, dst)


# Only the first pullback uses the value cache. For a second derivative,
# each edge can leave its equality class independently. Differentiate the
# ordinary tiled polynomial, including its radial projection, in that case.
@partial(jax.custom_jvp, nondiff_argnums=(0, 1))
def _pullback(edge, project, h, w, x, sh, src, dst, filters, index, bar):
    df, dx, ds = _adjoints(edge, filters, x, sh, src, dst, index, bar)
    _, back = jax.vjp(project, h, w)
    return (*back(df), dx, ds)


@_pullback.defjvp
def _pullback_jvp(edge, project, primals, tangents):
    h, w, x, sh, src, dst, _, _, bar = primals

    def untied(a, b, c, d, g):
        def apply(*xs):
            return _plain(*xs, src, dst, edge=edge, project=project)
        return jax.vjp(apply, a, b, c, d)[1](g)

    _, derivative = jax.jvp(untied, (h, w, x, sh, bar), (*tangents[:4], tangents[-1]))
    return _pullback(edge, project, *primals), derivative


def _linear(h, w, x, sh, src, dst, filters, index, *vectors, edge, project):
    def apply(*xs):
        return _plain(*xs, src, dst, edge=edge, project=project)
    return jax.jvp(apply, (h, w, x, sh), vectors)[1]


def _transpose(bar, *args, edge, project):
    if isinstance(bar, ad.Zero):
        return (None,) * len(args)
    gradients = _pullback(edge, project, *args[:-4], bar)
    return (None,) * 8 + tuple(g if ad.is_undefined_primal(t) else None
                              for g, t in zip(gradients, args[-4:], strict=True))


_direction = core.Primitive("curator_mace_projected_direction")
_direction.def_impl(_linear)
_direction.def_abstract_eval(
    lambda h, w, x, sh, src, dst, table, *_, edge, **kw:
    jax.core.ShapedArray((x.shape[0], edge.outputs[0].size), table.dtype))
mlir.register_lowering(_direction, mlir.lower_fun(_linear, multiple_results=False))
ad.primitive_transposes[_direction] = _transpose
ad.primitive_jvps[_direction] = lambda p, t, **kw: jax.jvp(
    partial(_linear, **kw), p, tuple(map(ad.instantiate_zeros, t)))
batching.primitive_batchers[_direction] = lambda xs, dims, **kw: (
    jax.vmap(partial(_linear, **kw), in_axes=dims)(*xs), 0)


@partial(jax.custom_jvp, nondiff_argnums=(0, 1))
def cached(edge, project, h, w, x, sh, src, dst, table, index):
    """Read projection values from a shared table, differentiating h and w."""
    return edge_product(edge, table, x, sh, src, dst, index)


@cached.defjvp
def _cached_jvp(edge, project, primals, tangents):
    y = cached(edge, project, *primals)
    derivative = _direction.bind(*primals, *tangents[:4], edge=edge, project=project)
    return y, derivative
