"""Inference-only PaiNN messages. CUDA tests require CURATOR_TEST_CUDA=1."""

import gc
import os
import pickle

import pytest
import torch

from curator.data import properties as p
from curator.graph.torch import parallelize_model
from curator.layer import GradientOutput, PairwiseDistance, PainnMessage
from curator.model import NeuralNetworkPotential, Painn
from curator.native import painn


def inputs(width=5, count=11, *, device="cpu", dtype=torch.float64):
    rng = torch.Generator(device=device).manual_seed(217)

    def strided(rows, columns):
        x = torch.randn(rows, 2 * columns, device=device, dtype=dtype, generator=rng)
        return (x * .2)[:, ::2].requires_grad_()

    edges = torch.randint(7, (2, count), generator=rng, device=device).T
    return strided(7, 3 * width), strided(7, 3 * width), strided(count, 3 * width), strided(count, 3), edges


@pytest.mark.parametrize("count", [0, 1, 11])
def test_cpu_fallback_and_differentiable_pullback(monkeypatch, count):
    monkeypatch.setenv("CURATOR_PAINN_FUSED", "1")
    monkeypatch.setattr(painn, "_kernels", lambda: pytest.fail("CPU attempted Triton import"))
    values = inputs(count=count)
    assert not painn.can_fuse_painn_messages(*values)
    result = painn.fused_painn_messages(*values)
    torch.testing.assert_close(result, PainnMessage(5, 3, 4.)._sum_messages(*values))
    probe = torch.randn_like(result, requires_grad=True)
    expected = torch.autograd.grad(result, values[:4], probe, create_graph=True)
    actual = painn._reference_backward(*values, probe, (True,) * 4)[:4]
    torch.testing.assert_close(actual, expected)

    def mixed(first):
        return torch.autograd.grad(sum(g.square().sum() for g in first), (*values[:4], probe))

    torch.testing.assert_close(mixed(actual), mixed(expected))


def test_unsupported_dispatch_uses_the_existing_layer_reduction(monkeypatch):
    layer = PainnMessage(5, 3, 4.).eval()
    values = inputs()
    monkeypatch.delenv("CURATOR_PAINN_FUSED", raising=False)
    assert layer._fused_messages(*values) is None
    monkeypatch.setenv("CURATOR_PAINN_FUSED", "1")
    monkeypatch.setattr(layer, "_sum_messages", lambda *args: "original reduction")
    assert layer._fused_messages(*values) == "original reduction"


def test_mixed_dtypes_and_invalid_shapes():
    scalar, vector, weight, unit, edges = inputs()
    args = scalar.float(), vector.float(), weight, unit, edges
    assert painn.fused_painn_messages(*args).dtype == torch.float64
    with pytest.raises(ValueError, match="PaiNN fusion expects"):
        painn.fused_painn_messages(scalar, vector, weight[:, :-1], unit, edges)


class _NonzeroCutoff(torch.nn.Module):
    def forward(self, distance):
        return 1. + .25 * distance


@pytest.mark.parametrize("resnet", [False, True])
def test_mask_and_direction_survive_scripting_and_checkpoint(monkeypatch, resnet):
    model = PainnMessage(4, 3, 4., cutoff_fn=_NonzeroCutoff(), resnet=resnet).double()
    node = torch.randn(3, 16, dtype=torch.double)
    edges = torch.tensor([[0, 1], [2, 0], [0, 2], [1, 0]])
    diff = torch.tensor([[.3, -.6, .1], [-.8, .2, .1], [4., 0., 0.], [.1, .3, .7]],
                        dtype=torch.double, requires_grad=True)
    distance = diff.norm(dim=1)
    mask = torch.tensor([True, True, True, False])
    expected = model(node, edges[:2], distance[:2], diff[:2])
    monkeypatch.setenv("CURATOR_PAINN_FUSED", "1")
    restored = pickle.loads(pickle.dumps(model))
    assert restored.state_dict().keys() == model.state_dict().keys()
    scripted = torch.jit.script(restored.eval())
    monkeypatch.setattr(restored, "_fused_messages", lambda *a: pytest.fail("Unexpected fusion"))
    for layer in (restored.train(), scripted):
        actual = layer(node, edges, distance, diff, edge_mask=mask)
        torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(restored.eval()(node, edges, distance, diff, edge_mask=mask), expected)
    grad, = torch.autograd.grad(actual.square().sum(), diff)
    assert grad[:2].abs().sum() > 0 and not grad[2:].count_nonzero()


class _Halo:
    def forward_exchange(self, source, dest, width):
        assert source.shape == dest.shape == (4, width)
        dest.copy_(source[[0, 1, 1, 0]])

    def reverse_exchange(self, source, dest, width):
        assert source.shape == dest.shape == (4, width)
        dest.zero_()
        dest[:2].copy_(source[:2] + source[[3, 2]])


@pytest.mark.parametrize("initial_ghosts", [False, True])
def test_exchange_only_owned_rows_and_truncate_after_sum(initial_ghosts):
    model = PainnMessage(4, 3, 4.).double().eval()
    node = torch.randn(2, 16, dtype=torch.double, requires_grad=True)
    edges = torch.tensor([[0, 1], [0, 2], [1, 3]])
    owners = torch.tensor([0, 1, 1, 0])
    diff = torch.tensor([[1., .1, .2], [-2., .1, .2], [2., -.1, -.2]],
                        dtype=torch.double, requires_grad=True)

    def evaluate(features, indices):
        output = model(features, indices, diff.norm(dim=1), diff)
        return output, torch.autograd.grad(output.square().sum(), (node, diff))

    expected = evaluate(node, owners[edges])
    with parallelize_model(model, _Halo(), n_local=2, n_ghost=2, anchor=diff):
        actual = evaluate(node[owners] if initial_ghosts else node, edges)
    torch.testing.assert_close(actual, expected)


@pytest.fixture
def fused_cuda(cuda_guard, monkeypatch):
    if not painn._cuda_build.available():
        pytest.importorskip("triton")
    if torch.cuda.get_device_capability()[0] < 8:
        pytest.skip("PaiNN fusion requires compute capability 8.0 or newer")
    monkeypatch.setenv("CURATOR_PAINN_FUSED", "1")


cuda = pytest.mark.skipif(os.getenv("CURATOR_TEST_CUDA") != "1", reason="Set CURATOR_TEST_CUDA=1 on CUDA")


@cuda
@pytest.mark.parametrize("width,index_dtype,higher", [
    (1, torch.int32, False), (7, torch.int64, True), (64, torch.int64, False), (256, torch.int32, False),
])
def test_cuda_strided_messages_and_derivatives(fused_cuda, width, index_dtype, higher):
    values = inputs(width, device="cuda", dtype=torch.float32)
    values = (*values[:4], values[4].to(index_dtype))
    assert painn.can_fuse_painn_messages(*values)
    with torch.autocast("cuda"):
        assert not painn.can_fuse_painn_messages(*values)
    assert not painn.can_fuse_painn_messages(values[0].double(), *values[1:])
    probe = torch.randn(7, 8 * width, device="cuda")[:, ::2]

    def evaluate(function):
        result = function(*values)
        grad = torch.autograd.grad(result, values[:4], probe, create_graph=higher)
        mixed = torch.autograd.grad(sum(g.square().sum() for g in grad), values[:4]) if higher else ()
        return [t.detach().cpu() for t in (result, *grad, *mixed)]

    expected = evaluate(painn.reference_painn_messages)
    gc.collect()
    torch.cuda.empty_cache()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        actual = evaluate(painn.fused_painn_messages)
    torch.testing.assert_close(actual, expected, rtol=3e-5, atol=4e-6)


@cuda
def test_cuda_painn_forces_and_virial_use_fused_messages(fused_cuda, monkeypatch):
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(89)
        rep = Painn(3, 16, 4., 6, cutoff_fn=_NonzeroCutoff())
    model = NeuralNetworkPotential(
        rep, input_modules=[PairwiseDistance()],
        output_modules=[GradientOutput(model_outputs=[p.forces, p.virial])],
    ).cuda().eval().requires_grad_(False)
    edges = torch.tensor([[0, 1], [1, 0], [1, 2], [2, 1], [0, 2], [2, 0]], device="cuda")
    diff = torch.tensor([[1., .2, .1], [-1., -.2, -.1], [-.5, .75, -.15],
                         [.5, -.75, .15], [4., 0., 0.], [1., .1, 0.]], device="cuda")
    batch = {
        p.Z: torch.tensor([1, 8, 1], device="cuda"), p.n_atoms: torch.tensor([3], device="cuda"),
        p.image_idx: torch.zeros(3, dtype=torch.long, device="cuda"), p.edge_idx: edges,
        "edge_mask": torch.tensor([True] * 5 + [False], device="cuda"),
    }

    def evaluate():
        result = model({**batch, p.edge_diff: diff.clone()})
        return {k: result[k].detach().cpu() for k in (p.energy, p.forces, p.virial)}

    monkeypatch.setenv("CURATOR_PAINN_FUSED", "0")
    expected = evaluate()
    gc.collect()
    torch.cuda.empty_cache()
    monkeypatch.setenv("CURATOR_PAINN_FUSED", "1")
    kernels = painn._kernels()
    calls = []

    def record(kernel):
        def wrapped(*args):
            calls.append(kernel.__name__)
            return kernel(*args)
        return wrapped

    monkeypatch.setattr(kernels, "forward", record(kernels.forward))
    monkeypatch.setattr(kernels, "backward", record(kernels.backward))
    model.train()
    torch.testing.assert_close(evaluate(), expected, atol=5e-6, rtol=3e-5)
    assert calls == []
    gc.collect()
    torch.cuda.empty_cache()
    model.eval()
    torch.testing.assert_close(evaluate(), expected, atol=5e-6, rtol=3e-5)
    assert calls == ["forward"] * 3 + ["backward"] * 3
