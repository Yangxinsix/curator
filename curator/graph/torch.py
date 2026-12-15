"""Declarative one-hop message passing for ordinary Torch modules.

Register a layer once, then scope communication to one distributed evaluation::

    register_message_passing(MyLayer, inputs=("node_feat", "node_attr"))
    with parallelize_model(model, data, n_local, n_ghost, anchor=edge_diff) as graph:
        energy = graph.connect(model(batch).sum())
    forces, = torch.autograd.grad(energy, edge_diff)

No layer is replaced and no communicator is saved on the model. Normal training,
scripting, compilation and serialization use the original, unhooked modules.
"""

from contextlib import ExitStack, contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from functools import cache
from inspect import signature
from weakref import WeakKeyDictionary

import torch

from ._halo import HaloExchange, _exchange_fields, _validate_partition, halo_exchange

__all__ = [
    "HaloExchange", "halo_exchange", "register_message_passing",
    "has_message_passing", "requires_reverse_edges", "parallelize_model", "freeze_message_passing",
]


def _paths(selectors):
    if isinstance(selectors, (int, str)):
        selectors = (selectors,)
    paths = tuple(key if isinstance(key, tuple) else (key,) for key in selectors)
    for path in paths:
        if not path or any(not (isinstance(k, str) or type(k) is int and k >= 0) for k in path):
            raise ValueError("Use names or nonnegative indices for node tensor paths.")
    if len(set(paths)) != len(paths):
        raise ValueError("Duplicate node tensor paths.")
    return paths


def _get(tree, path):
    for key in path:
        tree = tree[key]
    return tree


def _replace(tree, path, value):
    """Copy only the containers on a selected path, preserving caller-owned inputs."""
    if not path:
        return value
    key, *rest = path
    result = list(tree) if isinstance(tree, tuple) else tree.copy()
    result[key] = _replace(tree[key], rest, value)
    if isinstance(tree, tuple):
        return type(tree)(*result) if hasattr(tree, "_fields") else tuple(result)
    return result


def _location(module, args, kwargs, path):
    """Resolve both positional and keyword calls, even when registration used the other form."""
    key, *rest = path
    if isinstance(key, int) and key < len(args):
        return (0, *path)
    if key in kwargs:
        return (1, *path)
    parameters = signature(module.forward).parameters
    names = tuple(parameters)
    if isinstance(key, int) and key < len(names):
        key = names[key]
    if key in kwargs:
        return (1, key, *rest)
    if key in parameters:
        index = names.index(key)
        if index < len(args):
            return (0, index, *rest)
        if parameters[key].default is None:
            return None
    raise ValueError(f"{type(module).__name__}.forward is missing declared node input {path[0]!r}.")


@dataclass(frozen=True)
class _MessagePassing:
    inputs: tuple
    outputs: tuple | None
    reverse_edges: bool

    def install(self, module, graph, stack):
        def before(layer, args, kwargs):
            if _active.get() is not graph:
                return
            call = args, kwargs
            fields = {}
            for path in self.inputs:
                location = _location(layer, args, kwargs, path)
                if location is not None:
                    field = _get(call, location)
                    if field is not None:
                        fields[location] = field
            values = graph.exchange(tuple(fields.values()))
            for location, value in zip(fields, values):
                call = _replace(call, location, value)
            return call

        def after(layer, args, output):
            if _active.get() is not graph:
                return
            if self.outputs is None:
                return graph.truncate(output)
            for path in self.outputs:
                output = _replace(output, path, graph.truncate(_get(output, path)))
            return output

        try:
            handle = module.register_forward_pre_hook(before, with_kwargs=True)
        except TypeError as exc:
            if "with_kwargs" not in str(exc):
                raise
            raise RuntimeError(
                "Distributed message passing requires register_forward_pre_hook(with_kwargs=True). "
                "Upgrade PyTorch to use this API."
            ) from exc
        stack.enter_context(handle)
        stack.enter_context(module.register_forward_hook(after))


_registry = WeakKeyDictionary()
_active = ContextVar("curator_parallel_graph", default=None)


def register_message_passing(module_cls=None, *, inputs=(0,), outputs=None, node_attr=False, reverse_edges=False):
    """Declare a message layer, directly or as a class decorator.

    Inputs use positional indices or parameter names. `node_attr=True` adds the
    optional field named `node_attr`. By default all node tensor leaves in the
    output are truncated. Select only specific outputs to leave edge data intact,
    e.g. `outputs=(0, (1, "skip"))` for `(nodes, {"skip": sc, "edges": e})`.
    The same nested tuple paths work for inputs. A layer receiving messages at
    the second endpoint declares `reverse_edges=True` for the model adapter.
    """
    paths = _paths(inputs)
    if node_attr and ("node_attr",) not in paths:
        paths += (("node_attr",),)
    if not paths:
        raise ValueError("A message layer must declare at least one node input.")
    binding = _MessagePassing(paths, None if outputs is None else _paths(outputs), reverse_edges)

    def register(cls):
        if not isinstance(cls, type) or not issubclass(cls, torch.nn.Module):
            raise TypeError("Register a torch.nn.Module class as a message layer.")
        if _registry.setdefault(cls, binding) != binding:
            raise ValueError(f"Conflicting message passing declaration for {cls.__name__}.")
        return cls

    return register if module_cls is None else register(module_cls)


@cache
def _register_builtins():
    from .builtins import register_builtins

    register_builtins()


def _bindings(model):
    for layer in model.modules():
        frozen = vars(layer).get("_curator_message_passing")
        if frozen is not None:
            yield layer, _MessagePassing(*frozen)
            continue
        for cls in type(layer).__mro__:
            if cls.__module__.startswith("curator.layer."):
                _register_builtins()
            binding = _registry.get(cls)
            if binding is not None:
                yield layer, binding
                break


def freeze_message_passing(model):
    """Persist declarations on a deployment copy, independently of process-local registration.

    This modifies the supplied model in place and returns it. Only immutable
    selectors and the edge direction are stored, never hooks or a communicator.
    """
    for layer, binding in _bindings(model):
        layer._curator_message_passing = (binding.inputs, binding.outputs, binding.reverse_edges)
    return model


def has_message_passing(model):
    """Whether the model contains a registered layer (including subclasses)."""
    return next(_bindings(model), None) is not None


def requires_reverse_edges(model):
    """True for models whose message layers all accumulate at the second endpoint."""
    directions = {binding.reverse_edges for _, binding in _bindings(model)}
    if len(directions) > 1:
        raise ValueError("Cannot use conflicting message passing edge directions in one model.")
    return True in directions


class _Connect(torch.autograd.Function):
    """Keep exchange in the edge derivative graph even when a layer skips all edges."""

    @staticmethod
    def forward(ctx, value, chain):
        return value

    @staticmethod
    def backward(ctx, grad):
        return grad, grad.new_empty(0)


class _ParallelGraph:
    def __init__(self, model, data, n_local, n_ghost, anchor):
        self.model = model
        self.data = data
        self.n_local = n_local
        self.n_ghost = n_ghost
        self.chain = None
        if data is not None and anchor is not None and anchor.requires_grad:
            # An empty view keeps a dependency on edge_diff without reading any values.
            self.chain = anchor.unsqueeze(0)[:0].reshape(0)

    def exchange(self, fields):
        values, self.chain = _exchange_fields(fields, self.data, self.n_local, self.n_ghost, self.chain)
        return values

    def connect(self, value):
        """Keep even an independently constructed empty-rank energy in the collective backward."""
        if self.chain is not None and self.chain.requires_grad and value.is_floating_point():
            return _Connect.apply(value, self.chain)
        return value

    def truncate(self, output):
        if isinstance(output, torch.Tensor):
            if not output.ndim or output.shape[0] not in (self.n_local, self.n_local + self.n_ghost):
                raise ValueError("Expected a node output. Declare outputs=... to exclude edge or graph data.")
            return self.connect(output[:self.n_local])
        if isinstance(output, tuple):
            items = tuple(self.truncate(item) for item in output)
            return type(output)(*items) if hasattr(output, "_fields") else items
        if isinstance(output, list):
            return [self.truncate(item) for item in output]
        if isinstance(output, dict):
            return {key: self.truncate(item) for key, item in output.items()}
        return output


@contextmanager
def parallelize_model(model, data=None, n_local=None, n_ghost=None, *, anchor=None):
    """Temporarily exchange one halo per registered layer invocation.

    `data` supplies forward_exchange and reverse_exchange. Without it, calls are
    ordinary model calls. Pass the differentiable edge displacement as `anchor`
    when taking edge derivatives: every rank then executes the same reverse
    sequence, even if a layer has no edges or only constant input features.
    Ranks must invoke the same layers in the same order, with matching widths
    and dtypes. Only the numbers of owned and ghost rows may differ.
    """
    if data is not None:
        _validate_partition(n_local, n_ghost)
    graph = _ParallelGraph(model, data, n_local, n_ghost, anchor)
    current = _active.get()
    if current is not None and current.model is model and current.data is data:
        if (current.n_local, current.n_ghost) != (n_local, n_ghost):
            raise ValueError("Nested message passing must use the same partition.")
        yield current
        return
    token = _active.set(graph)
    try:
        with ExitStack() as stack:
            if data is not None:
                for module, binding in _bindings(model):
                    binding.install(module, graph, stack)
            yield graph
    finally:
        _active.reset(token)
