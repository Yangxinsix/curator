"""One-hop Torch halo exchange and its adjoint."""

from math import prod
from numbers import Integral

import torch


def _communicate(rows, data, *, reverse):
    if rows.ndim != 2 or rows.shape[1] == 0:
        raise ValueError("Halo exchange requires a (n_local + n_ghost, width) buffer with width > 0.")
    if rows.dtype not in (torch.float32, torch.float64):
        raise TypeError("Halo exchange requires float32 or float64 node features.")
    rows = rows.contiguous()
    output = torch.empty_like(rows)
    exchange = data.reverse_exchange if reverse else data.forward_exchange
    exchange(rows, output, rows.shape[1])
    return output


class HaloExchange(torch.autograd.Function):
    """Exchange a padded 2-D buffer, summing ghost gradients into their owners.

    Use `HaloExchange.apply(rows, data)` for already packed features, or
    `halo_exchange` for ordinary node tensors. The optional empty tensor is an
    autograd dependency between layers, never part of the communication buffer.
    """

    @staticmethod
    def forward(ctx, rows, data, *chain):
        ctx.data = data
        output = _communicate(rows, data, reverse=False)
        return (output, *chain) if chain else output

    @staticmethod
    def backward(ctx, grad, *chain):
        return _ReverseExchange.apply(grad, ctx.data), None, *chain


class _ReverseExchange(torch.autograd.Function):
    """The adjoint of reverse exchange is forward exchange, e.g. for force losses."""

    @staticmethod
    def forward(ctx, grad, data):
        ctx.data = data
        return _communicate(grad, data, reverse=True)

    @staticmethod
    def backward(ctx, grad):
        return HaloExchange.apply(grad, ctx.data), None


def _validate_partition(n_local, n_ghost):
    for name, count in (("n_local", n_local), ("n_ghost", n_ghost)):
        if not isinstance(count, Integral) or isinstance(count, bool) or count < 0:
            raise ValueError(f"{name} must be a nonnegative integer.")


def _exchange_fields(fields, data, n_local, n_ghost, chain):
    if not fields:
        raise ValueError("At least one node tensor is required for halo exchange.")
    total = n_local + n_ghost
    rows, widths = [], []
    for field in fields:
        if not isinstance(field, torch.Tensor):
            raise TypeError("Each declared node input must be a tensor.")
        if not field.ndim or field.shape[0] not in (n_local, total):
            raise ValueError(f"Expected {n_local} owned or {total} total node rows, got {tuple(field.shape)}.")
        if field.device != fields[0].device or field.dtype != fields[0].dtype:
            raise ValueError("Exchanged node fields must share a device and dtype.")
        # Explicit widths keep empty ranks well defined (reshape(0, -1) is ambiguous).
        width = prod(field.shape[1:])
        widths.append(width)
        rows.append(field[:n_local].reshape(n_local, width))

    packed = rows[0] if len(rows) == 1 else torch.cat(rows, dim=1)
    if n_ghost:
        packed = torch.nn.functional.pad(packed, (0, 0, 0, n_ghost))
    if chain is None:
        chain = packed.new_empty(0)
    received, chain = HaloExchange.apply(packed, data, chain)
    parts = received.split(widths, dim=1)
    return tuple(part.reshape(total, *field.shape[1:]) for field, part in zip(fields, parts)), chain


def halo_exchange(fields, data, n_local: int, n_ghost: int):
    """Exchange one tensor or a tuple of node tensors in one call to `data`.

    Each tensor has a leading node dimension and any number of feature axes.
    Existing ghost rows are ignored. For example, pass `(node_feat, node_attr)`
    to communicate both fields together. Without a communicator this is identity.
    """
    if data is None:
        return fields
    _validate_partition(n_local, n_ghost)
    single = isinstance(fields, torch.Tensor)
    values, _ = _exchange_fields((fields,) if single else tuple(fields), data, n_local, n_ghost, None)
    return values[0] if single else values
