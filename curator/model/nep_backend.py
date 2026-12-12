"""NEP CUDA dispatch. Training uses one directional derivative per backward."""
from __future__ import annotations

import warnings

import torch

from curator.data import properties as p
from curator.model.descriptor.native import build_csr, restore_edge_order
from curator.model.descriptor.outputs import descriptor_edges, descriptor_outputs
from curator.model.nep import NEP


def _compile_extension():
    from curator.native.extension import load_cuda_extension

    return load_cuda_extension("nep", version=1)


def _weights(model: NEP):
    return (
        model.radial_coefficients, model.angular_coefficients,
        model.hidden_weight, model.hidden_bias, model.type_hidden_bias,
        model.output_weight, model.atomic_bias, model.q_222_coefficients,
    )


def _support_reason(model: NEP, data: p.Type) -> str:
    edges, diff = data.get(p.edge_idx), data.get(p.edge_diff)
    if edges is None or diff is None:
        return "edge_idx and edge_diff are required"
    if edges.ndim != 2 or edges.shape[1] != 2 or diff.shape != (len(edges), 3):
        return "edge_idx and edge_diff must have shapes [edges, 2] and [edges, 3]"
    if not 1 <= model.l_max <= 4:
        return "native NEP requires 1 <= l_max <= 4"
    if max(model.basis_size_radial, model.basis_size_angular) >= 16:
        return "native NEP supports at most 16 Chebyshev basis functions per expansion"
    if model.num_neurons > 128:
        return "native NEP supports at most 128 hidden neurons"
    if not diff.is_cuda or diff.dtype != torch.float32:
        return "native NEP requires CUDA float32 inputs"
    types = data[p.atomic_types]
    if types.ndim != 1 or any(t.device != diff.device or t.dtype != torch.long for t in (types, edges)):
        return "atom types and edge indices must be int64 on the edge device"
    if any(t.device != diff.device or t.dtype != diff.dtype
           for t in (*_weights(model), model.avg_num_neighbors)):
        return "parameters and buffers must match the edge dtype and device"
    if model.avg_num_neighbors.requires_grad or model.q_222_coefficients.requires_grad:
        return "average neighbors and q_222 coefficients must be fixed"
    size = model.n_max_radial + 1 + (model.n_max_angular + 1) * model.l_max * (model.l_max + 2)
    lanes = 2 if torch.is_grad_enabled() else 1
    if lanes * size * 4 > torch.cuda.get_device_properties(diff.device).shared_memory_per_block:
        return "descriptor exceeds shared memory per block"
    return ""


def _differentiable_backward(model, config, centers, neighbors, diff, types, weights, avg, upstream):
    """Replay with the original inputs for create_graph and higher derivatives."""
    ga, ge, gf, gh = upstream
    x = diff if diff.requires_grad else diff.detach().requires_grad_()
    atomic, hidden = model._reference_atomic_outputs(
        torch.stack((centers, neighbors), dim=1), x, types, config[0], *weights, avg
    )
    outputs = [(atomic, ga), (hidden, gh)]
    if ge is not None or gf is not None:
        edge_grad, = torch.autograd.grad(atomic.sum(), x, create_graph=True)
        if gf is not None:
            direction = gf[centers] - gf[neighbors]
            ge = direction if ge is None else ge + direction
        outputs.append((edge_grad, ge))

    inputs = (diff, *weights[:-1])
    active = [(value, grad) for value, grad in outputs if grad is not None and value.requires_grad]
    if not active:
        return (None,) * len(inputs)
    gradients = iter(torch.autograd.grad(
        [value for value, _ in active], [t for t in inputs if t.requires_grad],
        [grad for _, grad in active], create_graph=True, allow_unused=True,
    ))
    return tuple(next(gradients) if t.requires_grad else None for t in inputs)


class _NativeNEP(torch.autograd.Function):
    @staticmethod
    def forward(ctx, extension, model, config, rows, centers, neighbors, types, diff, *weights):
        ctx.extension, ctx.model, ctx.config = extension, model, config
        ctx.set_materialize_grads(False)
        ctx.save_for_backward(rows, centers, neighbors, types, diff, *weights, model.avg_num_neighbors)
        outputs = extension.evaluate(
            rows, centers, neighbors, diff, types, weights, *config, (), model.compute_edge_derivatives,
        )
        return tuple(outputs[:4])

    @staticmethod
    def backward(ctx, grad_atomic, grad_edge, grad_forces, grad_hidden):
        rows, centers, neighbors, types, diff, *weights, avg = ctx.saved_tensors
        upstream = (grad_atomic, grad_edge, grad_forces, grad_hidden)
        if torch.is_grad_enabled():
            grads = _differentiable_backward(
                ctx.model, ctx.config, centers, neighbors, diff, types, weights, avg, upstream
            )
        else:
            # Recompute primal descriptors alongside their directional derivatives.
            # No per-edge Jacobian or hidden activation tape is retained.
            empty = diff.new_empty(0)
            grads = ctx.extension.evaluate(
                rows, centers, neighbors, diff, types, weights, *ctx.config,
                [g.contiguous() if g is not None else empty for g in upstream],
                ctx.needs_input_grad[7],
            )
            # Force-only losses do not depend on the offset. Feature-only losses
            # are independent of the output layer as well. Keep AdamW from
            # applying decay to these unused parameters.
            if grad_atomic is None:
                grads[-1] = None
                if grad_edge is None and grad_forces is None:
                    grads[-2] = None
        needed = ctx.needs_input_grad[7:-1]
        return (None,) * 7 + tuple(g if use else None for use, g in zip(needed, grads)) + (None,)


def _evaluate(extension, model: NEP, data: p.Type, num_local: int) -> p.Type:
    types = data[p.atomic_types].contiguous()
    rows, centers, neighbors, order = build_csr(
        data[p.edge_idx], num_local, len(types), data.get(p.edge_ptr)
    )
    diff = descriptor_edges(data)
    if order is not None:
        diff = diff.index_select(0, order)
    if "node_mask" in data:
        diff = torch.where(data["node_mask"][centers, None], diff, 0.)
    config = (num_local, model.cutoff, model.angular_cutoff, model.avg_num_neighbors.item(),
              model.l_max, model.include_q_222, model.include_q_1111, model.typewise_network)
    atomic, gradient, forces, hidden = _NativeNEP.apply(
        extension, model, config, rows, centers, neighbors, types, diff.contiguous(),
        *(t.contiguous() for t in _weights(model)),
    )
    if model.compute_edge_derivatives:
        data[p.precomputed_edge_energy_gradient] = restore_edge_order(gradient, order)
        data[p.precomputed_forces] = forces
    return descriptor_outputs(data, atomic, hidden)


def evaluate_with_backend(model: NEP, data: p.Type, num_local: int) -> p.Type | None:
    reason = _support_reason(model, data)
    if not reason:
        try:
            extension = _compile_extension()
        except (ImportError, OSError, RuntimeError) as error:
            reason = f"extension could not be loaded: {error}"
        else:
            # Input validation and kernel failures must surface even in auto mode.
            return _evaluate(extension, model, data, num_local)
    if model.inference_backend == "auto":
        warnings.warn(f"Native NEP is unavailable ({reason}), using Torch reference",
                      RuntimeWarning, stacklevel=2)
        return None
    raise RuntimeError(f"Native NEP is unavailable: {reason}")
