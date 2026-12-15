"""A single-process owner map exercises the same interface as ML-IAP collectives."""

import copy
import pickle
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from typing import NamedTuple

import pytest
import torch
from torch import nn

from curator.graph.torch import (
    HaloExchange,
    halo_exchange,
    has_message_passing,
    parallelize_model,
    register_message_passing,
    requires_reverse_edges,
)


class _Exchange:
    def __init__(self, owners):
        self.owners = torch.tensor(owners, dtype=torch.long)
        self.calls = []

    def record(self, direction, src, dst, width):
        assert src.is_contiguous() and dst.is_contiguous()
        assert src.shape == dst.shape == (len(self.owners), width)
        self.calls.append((direction, width))

    def forward_exchange(self, src, dst, width):
        self.record("forward", src, dst, width)
        dst.copy_(src.index_select(0, self.owners))

    def reverse_exchange(self, src, dst, width):
        self.record("reverse", src, dst, width)
        dst.zero_().index_add_(0, self.owners, src)


@register_message_passing
class _Message(nn.Module):
    def __init__(self):
        super().__init__()
        self.scale = nn.Parameter(torch.tensor(0.5))
        self.resnet = True

    def geometry(self, differences):
        return differences.square().sum(dim=-1, keepdim=True)

    def forward(self, nodes, edges, weight):
        message = nodes[edges[:, 1]] * self.scale * weight
        return nodes + torch.zeros_like(nodes).index_add(0, edges[:, 0], message)


def test_graph_namespace_has_no_torch_dependency():
    subprocess.run([sys.executable, "-c", "import sys, curator.graph; assert 'torch' not in sys.modules"], check=True)


@pytest.mark.parametrize("padded", [False, True])
def test_repeated_message_layer_matches_folded_graph_and_edge_gradients(padded):
    model = _Message().double()
    data = _Exchange([0, 1, 1, 0, 1])
    edges = torch.tensor([[0, 1], [0, 4], [1, 3], [1, 2]])
    nodes = torch.randn(2, 4, dtype=torch.double, requires_grad=True)
    diff = torch.randn(len(edges), 3, dtype=torch.double, requires_grad=True)

    def run(x, idx):
        geometry = model.geometry(diff)
        first = model(nodes=x, edges=idx, weight=geometry)
        assert first.shape == nodes.shape
        return model(first, idx, geometry).square().sum()

    def derivatives(energy):
        inputs = nodes, diff, model.scale
        gradients = torch.autograd.grad(energy, inputs, create_graph=True)
        mixed = torch.autograd.grad(gradients[1].square().sum(), inputs)
        return gradients, mixed

    reference = run(nodes, data.owners[edges])
    expected = derivatives(reference)
    initial = torch.cat((nodes, nodes.new_full((3, 4), float("nan")))) if padded else nodes
    with parallelize_model(model, data, 2, 3, anchor=diff) as graph:
        actual = graph.connect(run(initial, edges))
    torch.testing.assert_close(actual, reference)
    torch.testing.assert_close(derivatives(actual), expected)
    assert data.calls[:4] == [("forward", 4)] * 2 + [("reverse", 4)] * 2


def test_packed_fields_and_raw_padded_exchange_support_strides():
    data = _Exchange([0, 1, 1, 0, 1])
    x = torch.randn(2, 3, 2, dtype=torch.double).transpose(1, 2).requires_grad_()
    a = torch.randn(2, dtype=torch.double, requires_grad=True)
    assert not x.is_contiguous()
    nodes, attrs = halo_exchange((x, a), data, 2, 3)
    torch.testing.assert_close(nodes, x[data.owners])
    torch.testing.assert_close(attrs, a[data.owners])
    dx, da = torch.autograd.grad(nodes.sum() + attrs.sum(), (x, a))
    counts = torch.tensor([2., 3.], dtype=a.dtype)
    torch.testing.assert_close(dx, counts[:, None, None].expand_as(x))
    torch.testing.assert_close(da, counts)
    assert data.calls == [("forward", 7), ("reverse", 7)]
    assert halo_exchange(x, None, 2, 0) is x

    padded = torch.randn(5, 6)[:, ::2].requires_grad_()
    received = HaloExchange.apply(padded, data)
    grad, = torch.autograd.grad(received.sum(), padded)
    torch.testing.assert_close(grad, padded.new_tensor([2, 3, 0, 0, 0])[:, None].expand_as(padded))


def test_node_attr_helper_and_optional_nested_outputs():
    @register_message_passing(inputs="features", node_attr=True)
    class Message(nn.Module):
        def forward(self, features, node_attr=None):
            return features, ({"skip": node_attr}, None)

    model = Message()
    data = _Exchange([0, 1, 0])
    nodes = torch.randn(2, 3)
    attrs = torch.randn(2, 4)
    with parallelize_model(model, data, 2, 1):
        torch.testing.assert_close(model(nodes, node_attr=attrs), (nodes, ({"skip": attrs}, None)))
        torch.testing.assert_close(model(features=nodes), (nodes, ({"skip": None}, None)))
    assert data.calls == [("forward", 7), ("forward", 3)]


def test_nested_paths_copy_only_selected_inputs_and_preserve_edge_outputs():
    class Result(NamedTuple):
        nodes: torch.Tensor
        auxiliary: dict

    @register_message_passing(inputs=(("batch", "x"), ("batch", "values", 0)), outputs=(0, (1, "skip")))
    class Message(nn.Module):
        def forward(self, *, batch):
            x, v = batch["x"], batch["values"][0]
            assert len(x) == len(v) == 3
            return Result(x, {"skip": [v, None], "edge": batch["edge"]})

    data = _Exchange([0, 1, 0])
    model = Message()
    x, v = torch.randn(2, 3), torch.randn(2, 3, 2)
    batch = {"x": x, "values": [v], "edge": torch.randn(5, 1)}
    with parallelize_model(model, data, 2, 1):
        output = model(batch=batch)
    assert batch["x"] is x and batch["values"][0] is v
    assert isinstance(output, Result) and output.auxiliary["edge"] is batch["edge"]
    torch.testing.assert_close(output.nodes, x)
    torch.testing.assert_close(output.auxiliary["skip"], [v, None])
    assert data.calls == [("forward", 9)]


@pytest.mark.parametrize("n_local,n_ghost", [(0, 0), (0, 3), (2, 0)])
@pytest.mark.parametrize("independent_energy", [False, True])
def test_ranks_without_edges_run_every_collective_in_reverse_order(n_local, n_ghost, independent_energy):
    @register_message_passing
    class NoEdges(nn.Module):
        def forward(self, x):
            # An empty scatter implementation may skip the input altogether.
            return x.new_zeros((len(x), 5))

    model = nn.Sequential(NoEdges(), NoEdges())
    data = _Exchange(range(n_local + n_ghost))
    diff = torch.empty(0, 3, requires_grad=True)
    with parallelize_model(model, data, n_local, n_ghost, anchor=diff) as graph:
        output = model(torch.empty(n_local, 2))
        energy = graph.connect(torch.tensor(0.)) if independent_energy else output.sum()
    assert output.shape == (n_local, 5)
    grad, = torch.autograd.grad(energy, diff)
    assert grad.shape == diff.shape
    assert data.calls == [("forward", 2), ("forward", 5), ("reverse", 5), ("reverse", 2)]


def test_context_is_scoped_thread_local_and_restored_after_errors():
    model = _Message().eval()
    data = _Exchange([0, 1, 0])
    nodes, edges, weight = torch.randn(2, 2), torch.tensor([[0, 1]]), torch.ones(1, 1)
    args = nodes, edges, weight
    expected = model(*args)
    state = copy.deepcopy(model.state_dict())
    with pytest.raises(RuntimeError, match="deliberate"):
        with parallelize_model(model, data, 2, 1) as outer:
            with parallelize_model(model, data, 2, 1) as inner:
                assert outer is inner
                assert model.resnet and not model.training
                assert callable(model.geometry)
                torch.testing.assert_close(model(*args), expected)
            with parallelize_model(model):
                torch.testing.assert_close(model(*args), expected)
            with ThreadPoolExecutor(max_workers=1) as pool:
                torch.testing.assert_close(pool.submit(model, *args).result(), expected)
            raise RuntimeError("deliberate")
    assert data.calls == [("forward", 2)]
    assert not model._forward_hooks and not model._forward_pre_hooks
    torch.testing.assert_close(model.state_dict(), state)
    torch.testing.assert_close(copy.deepcopy(model).train()(*args), expected)
    torch.testing.assert_close(torch.jit.script(model)(*args), expected)
    if hasattr(torch, "compile"):
        torch.testing.assert_close(torch.compile(model, backend="eager", fullgraph=True)(*args), expected)


def test_frozen_deployment_rules_survive_a_fresh_process(tmp_path):
    target = tmp_path / "deployment.pkl"
    script = """
import pickle, sys
from torch import nn
from curator.graph.torch import freeze_message_passing, register_message_passing

register_message_passing(nn.Identity, reverse_edges=True)
with open(sys.argv[1], "wb") as file:
    pickle.dump(freeze_message_passing(nn.Identity()), file)
"""
    subprocess.run([sys.executable, "-c", script, str(target)], check=True)
    assert not has_message_passing(nn.Identity())
    restored = pickle.loads(target.read_bytes())
    assert has_message_passing(restored) and requires_reverse_edges(restored)
    data = _Exchange([0, 1, 0])
    nodes = torch.randn(2, 5)
    with parallelize_model(restored, data, 2, 1):
        torch.testing.assert_close(restored(nodes), nodes)
    assert data.calls == [("forward", 5)]


def test_missing_hook_support_only_affects_distributed_calls():
    @register_message_passing
    class LegacyLayer(nn.Identity):
        def register_forward_pre_hook(self, hook):
            return super().register_forward_pre_hook(hook)

    layer = LegacyLayer()
    with parallelize_model(layer):
        assert layer(42) == 42
    first = _Message()
    with pytest.raises(RuntimeError, match="Upgrade PyTorch"):
        with parallelize_model(nn.Sequential(first, layer), _Exchange([0]), 1, 0):
            pass
    assert not first._forward_hooks and not first._forward_pre_hooks


def test_subclasses_duplicate_registration_and_conflicting_directions():
    @register_message_passing(reverse_edges=True)
    class Base(nn.Identity):
        pass

    class Derived(Base):
        pass

    assert register_message_passing(Base, reverse_edges=True) is Base
    assert requires_reverse_edges(Derived())
    assert not has_message_passing(nn.Identity())
    with pytest.raises(ValueError, match="Conflicting"):
        register_message_passing(Base)
    with pytest.raises(ValueError, match="directions"):
        requires_reverse_edges(nn.Sequential(_Message(), Derived()))


def test_invalid_buffers_fail_before_communication():
    data = _Exchange([0, 1, 0])
    x = torch.ones(2, 3)
    with pytest.raises(ValueError, match="n_ghost"):
        halo_exchange(x, data, 2, -1)
    with pytest.raises(ValueError, match="node rows"):
        halo_exchange(torch.ones(4, 3), data, 2, 1)
    with pytest.raises(ValueError, match="dtype"):
        halo_exchange((x, x.double()), data, 2, 1)
    with pytest.raises(TypeError, match="float32"):
        halo_exchange(x.long(), data, 2, 1)
    assert not data.calls
