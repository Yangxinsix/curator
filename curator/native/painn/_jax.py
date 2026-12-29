"""CUDA PaiNN messages with explicit directional and transposed derivatives."""

from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
from jax.extend import core
from jax.interpreters import ad, batching, mlir

from .. import _cuda_build
from . import _supported_shape
from ._cuda import HEADERS, SOURCES


def supported(scalar, vector, weight, unit, center, neighbor):
    n, width = scalar.shape
    e = center.size
    return (
        _cuda_build.jax_cuda_array(scalar)
        and _supported_shape(n, e, width)
        and vector.shape == (n, 3, width // 3)
        and weight.shape == (e, width)
        and unit.shape == (e, 3)
        and center.shape == neighbor.shape == (e,)
        and center.dtype == neighbor.dtype
        and center.dtype in (jnp.int32, jnp.int64)
        and all(x.dtype == jnp.float32 for x in (scalar, vector, weight, unit))
        and _cuda_build.available()
    )


def _run(args, outputs, mask=0):
    _, target = _cuda_build.jax_library("painn", SOURCES, HEADERS)
    op = jax.ffi.ffi_call(target, outputs, vmap_method="sequential")
    return op(*args, mask=np.int32(mask))


@partial(jax.custom_jvp, nondiff_argnums=(0,))
def _pullback(indices, *inputs):
    shapes = tuple(jax.ShapeDtypeStruct(inputs[i].shape, inputs[i].dtype) for i in indices)
    return tuple(_run(inputs, shapes, sum(1 << i for i in indices)))


def _vectors(y):
    """Project off the scalar output, which is independent of v and u."""
    f = y.shape[1] // 4
    return jnp.concatenate((jnp.zeros_like(y[:, :f]), y[:, f:]), axis=1)


def _tangent(s, v, w, u, edges, ds, dv, dw, du):
    # Scalar messages are bilinear in s and w. Vector messages are
    # trilinear in s, w and the pair (v, u). Keep all reductions native.
    return (
        _forward(ds, v, w, u, edges) + _forward(s, v, dw, u, edges) + _vectors(_forward(s, dv, w, du, edges))
    )


def _hessian(indices, primals, direction):
    """Derivative of the pullback with the output cotangent held fixed.

    Differentiate the three terms in _tangent with respect to the original
    inputs. An input replaced by a tangent contributes no partial in that
    term. Project the cotangent in the third term by self-adjointness.
    """
    s, v, w, u, edges, bar = primals
    ds, dv, dw, du = direction
    terms = (
        ((1, 2, 3), (ds, v, w, u, edges, bar)),
        ((0, 1, 3), (s, v, dw, u, edges, bar)),
        ((0, 2), (s, dv, w, du, edges, _vectors(bar))),
    )
    result = {}
    for active, args in terms:
        requested = tuple(i for i in indices if i in active)
        if requested:
            for i, value in zip(requested, _pullback(requested, *args), strict=True):
                result[i] = result[i] + value if i in result else value
    return result


def _mixed_map(*args, indices):
    parts = _hessian(indices, args[:6], args[6:10])
    changed_bar = _pullback(indices, *args[:5], args[-1])
    return tuple(parts[i] + v for i, v in zip(indices, changed_bar, strict=True))


def _mixed_transpose(bars, *args, indices):
    # H is symmetric. The transpose of changing the cotangent is J.
    z = [jnp.zeros_like(x) for x in args[:4]]
    for i, value in zip(indices, bars, strict=True):
        z[i] = ad.instantiate_zeros(value)
    requested = tuple(i for i, x in enumerate(args[6:10]) if ad.is_undefined_primal(x))
    parts = _hessian(requested, args[:6], z)
    dbar = _direction.bind(*args[:5], *z) if ad.is_undefined_primal(args[-1]) else None
    return (None,) * 6 + tuple(parts.get(i) for i in range(4)) + (dbar,)


_mixed_direction = core.Primitive("curator_painn_mixed_direction")
_mixed_direction.multiple_results = True
_mixed_direction.def_impl(_mixed_map)
_mixed_direction.def_abstract_eval(lambda *args, indices: tuple(args[i] for i in indices))
mlir.register_lowering(_mixed_direction, mlir.lower_fun(_mixed_map, multiple_results=True))
ad.primitive_transposes[_mixed_direction] = _mixed_transpose
ad.primitive_jvps[_mixed_direction] = lambda p, t, **kw: jax.jvp(
    partial(_mixed_map, **kw), p, tuple(map(ad.instantiate_zeros, t))
)
batching.primitive_batchers[_mixed_direction] = lambda xs, dims, indices: (
    jax.vmap(partial(_mixed_map, indices=indices), in_axes=dims)(*xs),
    (0,) * len(indices),
)


@_pullback.defjvp
def _mixed(indices, primals, tangents):
    variation = _mixed_direction.bind(*primals, *tangents[:4], tangents[-1], indices=indices)
    return _pullback(indices, *primals), tuple(variation)


_direction = core.Primitive("curator_painn_direction")


def _transpose(bar, *args):
    indices = tuple(i for i, t in enumerate(args[5:]) if ad.is_undefined_primal(t))
    if isinstance(bar, ad.Zero) or not indices:
        return (None,) * len(args)
    grads = dict(zip(indices, _pullback(indices, *args[:5], bar), strict=True))
    return (None,) * 5 + tuple(grads.get(i) for i in range(4))


_direction.def_impl(_tangent)
_direction.def_abstract_eval(lambda s, *_: jax.core.ShapedArray((s.shape[0], 4 * (s.shape[1] // 3)), s.dtype))
mlir.register_lowering(_direction, mlir.lower_fun(_tangent, multiple_results=False))
ad.primitive_transposes[_direction] = _transpose
ad.primitive_jvps[_direction] = lambda p, t: jax.jvp(_tangent, p, tuple(map(ad.instantiate_zeros, t)))
batching.primitive_batchers[_direction] = lambda xs, dims: (jax.vmap(_tangent, in_axes=dims)(*xs), 0)


@jax.custom_jvp
def _forward(s, v, w, u, edges):
    return _run((s, v, w, u, edges), jax.ShapeDtypeStruct((len(s), 4 * (s.shape[1] // 3)), s.dtype))


@_forward.defjvp
def _linearize(primals, tangents):
    return _forward(*primals), _direction.bind(*primals, *tangents[:4])


def messages(scalar, vector, weight, unit, center, neighbor):
    edges = jnp.stack((center, neighbor), axis=1)
    result = _forward(scalar, vector.reshape(scalar.shape), weight, unit, edges)
    f = vector.shape[2]
    return result[:, :f], result[:, f:].reshape(vector.shape)
