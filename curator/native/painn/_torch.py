"""Keep Torch and its CUDA runtime out of the JAX import path."""

import torch

from . import _cuda, _kernels, _reference_backward


class _FusedMessages(torch.autograd.Function):
    @staticmethod
    def forward(ctx, scalar, vector, weight, unit, edges):
        ctx.save_for_backward(scalar, vector, weight, unit, edges)
        ctx.backend = _kernels()
        shape = (scalar.shape[0], 4 * (scalar.shape[1] // 3))
        output = scalar.new_empty(shape) if ctx.backend is _cuda else scalar.new_zeros(shape)
        with torch.cuda.device(scalar.device):
            ctx.backend.forward(scalar, vector, weight, unit, edges, output)
        return output

    @staticmethod
    def backward(ctx, gradient):
        inputs = ctx.saved_tensors
        if torch.is_grad_enabled():
            return _reference_backward(*inputs, gradient, ctx.needs_input_grad)
        with torch.cuda.device(gradient.device):
            return ctx.backend.backward(*inputs, gradient, ctx.needs_input_grad)
