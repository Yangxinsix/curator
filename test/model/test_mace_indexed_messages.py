"""Torch cuEq indexed MACE messages, including parameter/force mixed derivatives."""
import os

import pytest
import torch

from curator.native.mace import tiles as mace_tiles
from curator.layer.interaction import mace_cueq
from curator.layer.wrappers.mlp import build_fully_connected_net


def _derivatives(run, args):
    y = run()
    grad = torch.autograd.grad(y.sin().sum(), args, create_graph=True)
    hv = torch.autograd.grad(grad, args, tuple(x.detach().cos() for x in args))
    return tuple(x.detach().cpu() for x in (y, *grad, *hv))


@pytest.mark.parametrize("tiled", [False, True])
@pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
def test_message_projection_gradients_and_mixed_hvp(monkeypatch, request, tiled, dtype):
    cue = pytest.importorskip("cuequivariance")
    cuet = pytest.importorskip("cuequivariance_torch", minversion="0.14.1")
    pytest.importorskip("cuequivariance_ops_torch")
    device = "cuda" if os.getenv("CURATOR_TEST_CUDA") == "1" else "cpu"
    if device == "cuda":
        request.getfixturevalue("cuda_guard")
    channels = 96
    irreps = cue.Irreps(cue.O3, "96x0e + 96x1o")
    harmonics = cue.Irreps(cue.O3, "0e + 1o + 2e")
    tp = cuet.ChannelWiseTensorProduct(irreps, harmonics, layout=cue.mul_ir, shared_weights=False,
                                        internal_weights=False, dtype=dtype, math_dtype=dtype,
                                        method="uniform_1d").to(device)
    edges = torch.tensor([[1, 0], [1, 2], [2, 2], [0, 2], [3, 2], [2, 1], [2, 0]], device=device)
    rng = torch.Generator().manual_seed(160)

    def random(n, k):
        x = torch.randn(n, k, dtype=dtype, generator=rng) * .25
        return x.to(device).requires_grad_()

    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(131)
        mlp = build_fully_connected_net([6, 7, tp.weight_numel], torch.nn.functional.silu)
    mlp = mlp.to(device, dtype)
    nodes, radial, sh = random(5, irreps.dim), random(len(edges), 6), random(len(edges), harmonics.dim)

    def original():
        messages = tp(nodes[edges[:, 0]], sh, mlp(radial))
        return nodes.new_zeros((len(nodes), messages.shape[1])).index_add(0, edges[:, 1], messages)

    def indexed():
        return mace_cueq.indexed_messages(tp, mlp, nodes, edges, radial, sh)

    args = (nodes, radial, sh, *mlp.parameters())
    expected = _derivatives(original, args)
    width = 32 if tiled else channels
    if tiled:
        monkeypatch.setattr(mace_tiles, "_FILTER_WORKSPACE", 1)
    calls = []
    aggregate = mace_cueq._aggregate

    def inspect(op, x, angular, filters, src, dst):
        calls.append(filters.shape)
        return aggregate(op, x, angular, filters, src, dst)

    monkeypatch.setattr(mace_cueq, "_aggregate", inspect)
    observed = _derivatives(indexed, args)
    assert calls and all(shape == (len(edges), tp.weight_numel * width // channels) for shape in calls)
    tol = 1.e-10 if dtype == torch.float64 else 8.e-5
    for y, ref in zip(observed, expected, strict=True):
        torch.testing.assert_close(y, ref, rtol=tol, atol=tol)
    with torch.no_grad():
        torch.testing.assert_close(indexed().cpu(), expected[0], rtol=tol, atol=tol)
    assert mace_cueq.indexed_messages(tp, mlp, nodes, edges[:0], radial[:0], sh[:0]) is None
    with tp.register_forward_hook(lambda *args: None):
        assert indexed() is None
    with mlp[-1].register_forward_hook(lambda _layer, _args, y: y * 2):
        with torch.no_grad():
            torch.testing.assert_close(indexed(), original(), rtol=tol, atol=tol)


@pytest.mark.skipif(os.getenv("CURATOR_TEST_CUDA") != "1", reason="requires an allocated CUDA device")
def test_native_backend_routes_the_archived_message_block(monkeypatch, cuda_guard):
    """Exercise the actual wrapper layout and check the residual bypass."""
    from contextvars import copy_context

    pytest.importorskip("cuequivariance_torch", minversion="0.14.1")
    pytest.importorskip("cuequivariance_ops_torch")
    from curator.data import properties as p
    from curator.layer.interaction import mace
    from curator.layer.wrappers.config import set_wrapper_config
    from e3nn import o3

    nodes = o3.Irreps("64x0e + 64x1o")
    harmonics = o3.Irreps("0e + 1o + 2e")

    def build():
        set_wrapper_config(backend="cueq")
        inputs = {
            p.node_feat: nodes, p.node_attr: o3.Irreps("2x0e"), p.edge_diff_embedding: harmonics,
            p.edge_dist_embedding: o3.Irreps("6x0e"),
        }
        return mace.RealAgnosticResidualInteractionBlock(inputs, nodes, nodes, [8], avg_num_neighbors=2.)

    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(142)
        layer = copy_context().run(build).cuda()
        x, r, sh = (torch.randn(4, width).cuda() for width in (nodes.dim, 6, harmonics.dim))
    edges = torch.tensor([[0, 1], [1, 2], [2, 1], [0, 0]], device="cuda")
    attr = torch.eye(2, device="cuda").repeat(2, 1)
    keys = tuple(layer.state_dict())
    seen = []
    original = mace_cueq._aggregate

    def record(*args):
        seen.append(args[3].shape)
        return original(*args)

    with torch.no_grad():
        monkeypatch.setattr(mace_tiles, "_FILTER_WORKSPACE", 1)
        monkeypatch.setattr(mace_cueq, "_aggregate", record)
        actual = layer(x, attr, edges, r, sh)
        assert seen == [(len(edges), layer.conv_tp.weight_numel // 2)] * 2
        assert tuple(layer.state_dict()) == keys
        monkeypatch.setattr(mace, "indexed_messages", lambda *args: None)
        expected = layer(x, attr, edges, r, sh)
    torch.testing.assert_close(actual, expected, atol=5.e-5, rtol=5.e-5)


def test_scripted_e3nn_messages_keep_existing_state_and_output(monkeypatch):
    from contextvars import copy_context

    from e3nn import o3
    from curator.data import properties as p
    from curator.layer.interaction import mace
    from curator.layer.wrappers.config import set_wrapper_config

    nodes = o3.Irreps("4x0e + 4x1o")
    harmonics = o3.Irreps("0e + 1o")

    def build():
        set_wrapper_config(backend="e3nn")
        inputs = {
            p.node_feat: nodes, p.node_attr: o3.Irreps("2x0e"), p.edge_diff_embedding: harmonics,
            p.edge_dist_embedding: o3.Irreps("6x0e"),
        }
        return mace.RealAgnosticResidualInteractionBlock(inputs, nodes, nodes, [8], avg_num_neighbors=2.)

    monkeypatch.setattr(mace, "indexed_messages", lambda *a: pytest.fail("unexpected indexed operation"))
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(142)
        layer = copy_context().run(build)
        x, r, sh = (torch.randn(4, width) for width in (nodes.dim, 6, harmonics.dim))
    edges = torch.tensor([[0, 1], [1, 2], [2, 1], [0, 0]])
    args = x, torch.eye(2).repeat(2, 1), edges, r, sh
    scripted = torch.jit.script(layer)
    torch.testing.assert_close(layer(*args), scripted(*args))
    assert set(layer.state_dict()) == set(scripted.state_dict())
