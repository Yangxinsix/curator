"""Indexed cuEq MACE edges with a bounded lifetime for radial filters."""
from functools import lru_cache

import torch

from curator.layer.wrappers.scalar import (
    ELoRAScalarLinearLayer,
    ScalarLinearLayer,
    ScalarMLP,
)
from curator.native.mace.tiles import ProjectionPlan, channel_polynomial, projection_plan


@lru_cache(maxsize=32)
def _tiled_op(polynomial, width, dtype):
    """Reuse the actual descriptor, including the archived CG convention."""
    import cuequivariance_torch as cuet

    flat = polynomial.flatten_coefficient_modes().squeeze_modes()
    op = channel_polynomial(flat, width)
    # The uniform_1d descriptor has no parameters or device buffers. Device,
    # stream, edge counts and indices are supplied by this call's inputs.
    return cuet.SegmentedPolynomial(op, method="uniform_1d", math_dtype=dtype,
                                    name="mace_edges")


def _aggregate(op, nodes, sh, filters, src, dst):
    # cuEq reads only shape[0] of the output shape tensor. Reuse nodes
    # instead of copying an empty shape placeholder from CPU.
    result, = op([filters, nodes, sh], input_indices={1: src},
                 output_shapes={0: nodes}, output_indices={0: dst})
    return result


@lru_cache(maxsize=1)
def _compact_operator():
    """Check the optional CUDA build toolchain only once during repeated MD calls."""
    from curator.native import _cuda_build
    from curator.native.mace import compact

    return compact if _cuda_build.available() else None


def _group_rows(hidden, capacity):
    """Group exact values once per projection, outside the differentiable path."""
    if not hidden.is_cuda or hidden.dtype not in (torch.float32, torch.float64):
        return None
    with torch.cuda.device(hidden.device):
        # Deciding whether the table fits needs one host scalar. Capture must
        # instead use the existing unconditional, rematerialized tile loop.
        if torch.cuda.is_current_stream_capturing():
            return None
        compact = _compact_operator()
        return compact(hidden.detach().contiguous(), capacity) if compact is not None else None


@lru_cache(maxsize=32)
def _edge_vjp(op):
    """Derivative of the unindexed polynomial, before any row sharing."""
    import cuequivariance_torch as cuet

    poly, _ = op._polynomial_orig.backward([True, True, True], [True])
    return cuet.SegmentedPolynomial(poly, method="uniform_1d", math_dtype=op._math_dtype_orig,
                                    output_dtype_map=[0, 1, 2], name="mace_edges_vjp")


def _projection_vjp(op, nodes, sh, hidden, weight, src, dst, bar, need_hidden, need_weight,
                    filters=None, indices=None):
    inputs = {1: src, 3: dst}
    if indices is None:
        filters = hidden @ weight
    else:
        inputs[0] = indices
    # Equal radial features can have unrelated tangents and cotangents. Only
    # read filters through their shared index. Write dF in full edge order,
    # reducing only the node gradient at shared sources.
    df, dx, dsh = op([filters, nodes, sh, bar], input_indices=inputs,
                     output_shapes={1: nodes}, output_indices={1: src})
    dh = df @ weight.T if need_hidden else None
    dw = hidden.T @ df if need_weight else None
    return dx, dsh, dh, dw


class _CompactProjection(torch.autograd.Function):
    """Cache one projected row per distinct value, differentiating every edge."""

    @staticmethod
    def forward(ctx, op, nodes, sh, hidden, weight, src, dst, selected, indices):
        filters = selected @ weight
        result, = op([filters, nodes, sh], input_indices={0: indices, 1: src},
                     output_shapes={0: nodes}, output_indices={0: dst})
        ctx.op = op
        ctx.save_for_backward(nodes, sh, hidden, weight, src, dst, filters, indices)
        return result

    @staticmethod
    def backward(ctx, bar):
        nodes, sh, hidden, weight, src, dst, filters, indices = ctx.saved_tensors
        args = (_edge_vjp(ctx.op), nodes, sh, hidden, weight, src, dst, bar,
                ctx.needs_input_grad[3], ctx.needs_input_grad[4])
        if torch.is_grad_enabled():
            # A cached primal has no edge-specific derivative. For force
            # training differentiate the ordinary projection at each edge,
            # and avoid saving full filters for all tiles in the second graph.
            from torch.utils.checkpoint import checkpoint

            grads = checkpoint(_projection_vjp, *args, use_reentrant=False, preserve_rng_state=False)
        else:
            grads = _projection_vjp(*args, filters, indices)
        return None, *grads, None, None, None, None


def _tiled(op, nodes, sh, hidden, weight, src, dst, plan: ProjectionPlan):
    """Evaluate and differentiate one uniform channel block at a time."""
    from torch.utils.checkpoint import checkpoint

    def convolve(x, features, w, angular):
        filters = features @ w.flatten(1)
        return _aggregate(op, x.flatten(1).contiguous(), angular, filters, src, dst)

    width, parts, capacity = plan
    channels = width * parts
    features = nodes.reshape(len(nodes), -1, channels).split(width, -1)
    columns = weight.reshape(len(weight), -1, channels).split(width, -1)
    rows = _group_rows(hidden, capacity) if capacity else None
    selected = None
    if rows is not None:
        representatives, indices, fits = rows
        if fits:
            selected = hidden.detach().index_select(0, representatives)
    remat = torch.is_grad_enabled() and any(t.requires_grad for t in (nodes, sh, hidden, weight))
    results = []
    for x, w in zip(features, columns, strict=True):
        if selected is not None:
            y = _CompactProjection.apply(op, x.flatten(1).contiguous(), sh, hidden, w.flatten(1),
                                         src, dst, selected, indices)
        elif remat:
            y = checkpoint(convolve, x, hidden, w, sh, use_reentrant=False, preserve_rng_state=False)
        else:
            y = convolve(x, hidden, w, sh)
        results.append(y.view(len(nodes), -1, width))
    return torch.cat(results, -1).flatten(1)


def _has_hooks(module):
    return bool(module._forward_hooks or module._forward_pre_hooks or module._backward_hooks
                or getattr(module, "_backward_pre_hooks", None))


def indexed_messages(tp, mlp, nodes, edges, radial, sh):
    """Return a reduced message when the installed cuEq op supports indexing.

    Older wrappers, adapters overriding the product, and unusual multiplicities
    retain the original operation. Never interpret a saved weight in another
    path order. The channel axis of each flattened cuEq segment is contiguous.
    """
    if hasattr(getattr(torch, "compiler", None), "is_compiling") and torch.compiler.is_compiling():
        return None
    if (not len(edges) or getattr(tp, "method", None) != "uniform_1d"
            or torch.is_autocast_enabled() or torch.are_deterministic_algorithms_enabled()
            or getattr(torch.autograd.forward_ad, "_current_level", -1) >= 0
            or (hasattr(torch._C, "_are_functorch_transforms_active")
                and torch._C._are_functorch_transforms_active())):
        return None
    import cuequivariance_torch as cuet

    if (type(tp) is not cuet.ChannelWiseTensorProduct or tp.internal_weights or tp.shared_weights
            or _has_hooks(tp)):
        return None
    poly = getattr(getattr(tp, "f", None), "_polynomial_orig", None)
    if poly is None or _has_hooks(tp.f):
        return None
    channels = tp.irreps_in1[0].mul
    if (any(m != channels for m, _ in tp.irreps_in1) or any(m != 1 for m, _ in tp.irreps_in2)
            or any(m != channels for m, _ in tp.irreps_out)):
        return None
    paths = tp.weight_numel // channels
    plan = projection_plan(len(edges), paths, channels, radial.element_size())
    src, dst = edges.T.contiguous().unbind(0)
    x = tp.transpose_in1(nodes)
    angular = tp.transpose_in2(sh)
    cacheable = nodes.is_cuda and plan.capacity
    if (plan.parts > 1 or cacheable) and type(mlp) is ScalarMLP and hasattr(tp.f, "_math_dtype_orig"):
        *trunk, last = mlp.children()
        if (type(last) in (ScalarLinearLayer, ELoRAScalarLinearLayer)
                and last.bias is None and last.activation is None and last.output_multiplier == 1.
                and not _has_hooks(mlp) and not _has_hooks(last)):
            op = _tiled_op(poly, plan.width, tp.f._math_dtype_orig)
            for layer in trunk:
                radial = layer(radial)
            output = _tiled(op, x, angular, radial, last._scaled_weight(), src, dst, plan)
            return tp.transpose_out(output)
    return tp.transpose_out(_aggregate(tp.f, x, angular, mlp(radial), src, dst))
