"""Optional PaiNN message fusion for eager inference.

With CURATOR_PAINN_FUSED=1, eligible FP32 CUDA inputs use Triton for the
message sum and first derivatives. A differentiable Torch pullback supports
higher derivatives. Training and TorchScript bypass this module.
"""

import os
from functools import lru_cache

import torch


def reference_painn_messages(scalar, vector, weight, unit, edges):
    features = scalar.shape[1] // 3
    center, neighbor = edges[:, 0], edges[:, 1]
    state_gate, edge_gate, scalar_message = (
        weight * scalar[neighbor]
    ).split(features, dim=1)
    vector_message = (
        vector[neighbor].reshape(-1, 3, features) * state_gate[:, None, :]
        + unit[:, :, None] * edge_gate[:, None, :]
    ).reshape(-1, 3 * features)
    scalar_sum = scalar_message.new_zeros((scalar.shape[0], features)).index_add(
        0, center, scalar_message
    )
    vector_sum = vector_message.new_zeros(vector.shape).index_add(0, center, vector_message)
    return torch.cat((scalar_sum, vector_sum), dim=1)


def _reference_backward(scalar, vector, weight, unit, edges, gradient, needed):
    features = scalar.shape[1] // 3
    center, neighbor = edges[:, 0], edges[:, 1]
    scalar_gradient = gradient[center, :features]
    vector_gradient = gradient[center, features:].reshape(-1, 3, features)
    neighbor_scalar = scalar[neighbor]
    neighbor_vector = vector[neighbor].reshape(-1, 3, features)
    vector_pullback = (vector_gradient * neighbor_vector).sum(dim=1)
    unit_pullback = (vector_gradient * unit[:, :, None]).sum(dim=1)
    state_gate = weight[:, :features] * neighbor_scalar[:, :features]
    edge_gate = weight[:, features:2 * features] * neighbor_scalar[:, features:2 * features]
    grad_scalar = grad_vector = grad_weight = grad_unit = None
    if needed[0]:
        edge_scalar_gradient = torch.cat((
            vector_pullback * weight[:, :features],
            unit_pullback * weight[:, features:2 * features],
            scalar_gradient * weight[:, 2 * features:],
        ), dim=1)
        grad_scalar = torch.zeros_like(scalar).index_add(0, neighbor, edge_scalar_gradient)
    if needed[1]:
        edge_vector_gradient = (vector_gradient * state_gate[:, None, :]).reshape(-1, 3 * features)
        grad_vector = torch.zeros_like(vector).index_add(0, neighbor, edge_vector_gradient)
    if needed[2]:
        grad_weight = torch.cat((
            vector_pullback * neighbor_scalar[:, :features],
            unit_pullback * neighbor_scalar[:, features:2 * features],
            scalar_gradient * neighbor_scalar[:, 2 * features:],
        ), dim=1)
    if needed[3]:
        grad_unit = (vector_gradient * edge_gate[:, None, :]).sum(dim=2)
    return grad_scalar, grad_vector, grad_weight, grad_unit, None


@lru_cache(maxsize=1)
def _kernels():
    try:
        from . import _triton
    except ImportError:
        return None
    return _triton


def can_fuse_painn_messages(scalar, vector, weight, unit, edges):
    """Only launch the optional kernels on supported eager CUDA inputs."""
    if os.environ.get("CURATOR_PAINN_FUSED") != "1" or not scalar.is_cuda or torch.version.cuda is None:
        return False
    if torch.jit.is_tracing() or torch.are_deterministic_algorithms_enabled() or torch.is_autocast_enabled():
        return False
    if hasattr(getattr(torch, "compiler", None), "is_compiling") and torch.compiler.is_compiling():
        return False
    if hasattr(torch, "_are_functorch_transforms_active") and torch._are_functorch_transforms_active():
        return False
    if getattr(getattr(torch.autograd, "forward_ad", None), "_current_level", -1) >= 0:
        return False
    if not edges.shape[0] or not scalar.shape[0] or not 0 < scalar.shape[1] // 3 <= 256:
        return False
    if edges.dtype not in (torch.int32, torch.int64) or edges.device != scalar.device or edges.layout != torch.strided:
        return False
    for tensor in (scalar, vector, weight, unit):
        if tensor.device != scalar.device or tensor.dtype != torch.float32 or tensor.layout != torch.strided:
            return False
    with torch.cuda.device(scalar.device):
        return (
            torch.cuda.get_device_capability()[0] >= 8
            and hasattr(torch.cuda, "is_current_stream_capturing")
            and not torch.cuda.is_current_stream_capturing()
            and _kernels() is not None
        )


class _FusedMessages(torch.autograd.Function):
    @staticmethod
    def forward(ctx, scalar, vector, weight, unit, edges):
        ctx.save_for_backward(scalar, vector, weight, unit, edges)
        output = scalar.new_zeros((scalar.shape[0], 4 * (scalar.shape[1] // 3)))
        with torch.cuda.device(scalar.device):
            _kernels().forward(scalar, vector, weight, unit, edges, output)
        return output

    @staticmethod
    def backward(ctx, gradient):
        inputs = ctx.saved_tensors
        if torch.is_grad_enabled():
            return _reference_backward(*inputs, gradient, ctx.needs_input_grad)
        with torch.cuda.device(gradient.device):
            return _kernels().backward(*inputs, gradient, ctx.needs_input_grad)


def fused_painn_messages(scalar, vector, weight, unit, edges, *, fallback=reference_painn_messages):
    """Return the unchanged PaiNN message sum, fusing supported CUDA inputs.

    Edges must contain valid (center, neighbor) pairs. Their values stay
    on device. Contiguous copies outside the custom autograd function keep
    strided views connected to the higher-order graph.
    """
    if (scalar.ndim != 2 or not scalar.shape[1] or scalar.shape[1] % 3 or vector.shape != scalar.shape
            or edges.ndim != 2 or edges.shape[1] != 2
            or weight.shape != (edges.shape[0], scalar.shape[1])
            or unit.shape != (edges.shape[0], 3)):
        raise ValueError("PaiNN fusion expects node (N,3F), edge weights (E,3F), unit vectors (E,3), and indices (E,2).")
    if not can_fuse_painn_messages(scalar, vector, weight, unit, edges):
        return fallback(scalar, vector, weight, unit, edges)
    return _FusedMessages.apply(
        scalar.contiguous(), vector.contiguous(), weight.contiguous(),
        unit.contiguous(), edges.contiguous(),
    )
