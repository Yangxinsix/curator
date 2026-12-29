"""Shared scheduling for channelwise MACE edge products."""

from dataclasses import replace
from functools import lru_cache
from typing import NamedTuple

# A cuEq channel segment should occupy whole CUDA warps. Avoid padding or
# uneven final tiles: they would require a second descriptor and compilation.
_WARP = 32
_FILTER_WORKSPACE = 512 * 1024**2


class ProjectionPlan(NamedTuple):
    width: int
    parts: int
    capacity: int


def projection_plan(edges: int, paths: int, channels: int, itemsize: int) -> ProjectionPlan:
    """Size tiles and optional shared rows in the radial projection's dtype."""
    width = channel_tile(edges, paths, channels, itemsize)
    capacity = projection_capacity(edges, paths, channels, itemsize, width)
    return ProjectionPlan(width, channels // width, capacity)


def channel_tile(edges: int, paths: int, channels: int, itemsize: int) -> int:
    """Pick the widest evenly dividing channel tile for one filter and its VJP.

    During force evaluation the indexed contraction can need both the projected
    edge filters and their cotangents. Their combined size at width w is
    2 * edges * paths * w * itemsize. Small problems keep one GEMM and one
    contraction. Above the workspace target, trade another projection during
    the pullback for shorter-lived buffers. The target is a scheduling hint,
    not an allocation limit: even one warp may exceed it on a very large graph.
    No features, paths or edges are dropped.
    """
    if channels % _WARP or channels <= _WARP:
        return channels
    per_channel = 2 * edges * paths * itemsize
    warps = channels // _WARP
    for count in range(1, warps + 1):
        if warps % count == 0 and per_channel * (channels // count) <= _FILTER_WORKSPACE:
            return channels // count
    return _WARP


def projection_capacity(edges: int, paths: int, channels: int, itemsize: int, width: int) -> int:
    """Limit retained projections to the space of two ordinary channel tiles.

    Reverse edges normally have the same radial inputs. Reserve a slot
    for padding when space permits, without relying on symmetry or order.
    A projection that fits in one tile can also live across the entire
    forward pass. Budget for two resident values and one active filter
    adjoint. Consecutive message blocks run their pullbacks in sequence,
    so budgeting for a second simultaneous adjoint would trigger lookup
    even when a plain projection already fits.
    """
    if edges < 2 or channels % _WARP or channels > 4 * width:
        return 0
    stride = itemsize * paths * channels
    if not stride or (width == channels and 3 * edges * stride <= _FILTER_WORKSPACE):
        return 0
    # Permit one last warp even when a single tile crosses the target.
    target = max(_FILTER_WORKSPACE, 2 * edges * paths * _WARP * itemsize)
    return min((edges + 1) // 2 + 1, target // stride)


@lru_cache(maxsize=32)
def channel_polynomial(polynomial, width: int):
    """Narrow a flattened channelwise cuEq polynomial without duplicating paths.

    Each channel has the same scalar Wigner coefficients. Resize the channel
    operands, preserving all segment indices and all unchannelled harmonics.
    This also works when the output was permuted to group angular degrees.
    """
    import cuequivariance as cue

    def resize(operation, tensor):
        modes = tensor.subscripts.modes()
        if width <= 0 or len(modes) != 1 or tensor.coefficient_subscripts:
            raise ValueError("Expected a flattened channelwise edge tensor product")
        dims = tensor.get_dims(modes[0])
        if len(dims) != 1 or next(iter(dims)) % width:
            raise ValueError("Channel tiles must evenly divide the original uniform width")
        operands = []
        for operand, subscript in tensor.operands_and_subscripts:
            if subscript:
                operand = cue.SegmentedOperand(segments=[(width,)] * operand.num_segments)
            operands.append((operand, subscript))
        return operation, replace(tensor, operands_and_subscripts=operands)

    return polynomial.apply_fn(resize)
