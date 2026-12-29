"""Equal radial rows share projection values, never their edge derivatives."""
import os

import pytest
import torch

from curator.native.mace import tiles as mace_tiles
from curator.layer.interaction import mace_cueq
from curator.layer.wrappers.mlp import build_fully_connected_net


@pytest.mark.parametrize("dtype,width", [(torch.float64, 32), (torch.float32, 32), (torch.float32, 64)])
def test_compact_vjp_and_force_gradients_keep_individual_edges(monkeypatch, request, dtype, width):
    cue = pytest.importorskip("cuequivariance")
    cuet = pytest.importorskip("cuequivariance_torch", minversion="0.14.1")
    pytest.importorskip("cuequivariance_ops_torch")
    device = "cuda" if os.getenv("CURATOR_TEST_CUDA") == "1" else "cpu"
    if device == "cuda":
        request.getfixturevalue("cuda_guard")
    elif width == 64:
        pytest.skip("Untiled projections use the native cache only on CUDA")
    irreps = cue.Irreps(cue.O3, "64x0e + 64x1o")
    harmonics = cue.Irreps(cue.O3, "0e + 1o + 2e")
    tp = cuet.ChannelWiseTensorProduct(irreps, harmonics, layout=cue.mul_ir, shared_weights=False,
                                        internal_weights=False, dtype=dtype, math_dtype=dtype,
                                        method="uniform_1d").to(device)
    edges = torch.tensor([[1, 0], [2, 1], [1, 3], [2, 2], [2, 3], [0, 3], [3, 0], [2, 1]], device=device)
    ids = torch.tensor([2, 2, 0, 1, 0, 3, 1, 2], dtype=torch.int32, device=device)
    generator = torch.Generator().manual_seed(146)

    def random(*shape):
        return torch.randn(*shape, dtype=dtype, generator=generator).to(device) * .3

    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(957)
        # Control the exact rows at the final projection directly. An earlier
        # layer can round identical inputs differently across CPU vector lanes.
        mlp = build_fully_connected_net([7, tp.weight_numel])
    mlp = mlp.to(device, dtype)
    nodes = random(5, irreps.dim).requires_grad_()
    radial = random(4, 7).index_select(0, ids).requires_grad_()
    sh = random(len(edges), harmonics.dim).requires_grad_()
    args = (nodes, radial, sh, *mlp.parameters())
    # The input is a leaf. Rows 0, 1 and 7 have equal primals but independent
    # directions, which would expose differentiating only representatives.
    directions = tuple(random(*a.shape) for a in args)
    tile_bytes = len(edges) * (tp.weight_numel // 64) * width * radial.element_size()
    monkeypatch.setattr(mace_tiles, "_FILTER_WORKSPACE", 2 * tile_bytes)

    def run():
        return mace_cueq.indexed_messages(tp, mlp, nodes, edges, radial, sh)

    def derivatives():
        y = run()
        loss = y.sin().sum()
        ordinary = torch.autograd.grad(loss, args, retain_graph=True)
        first = torch.autograd.grad(loss, args, create_graph=True)
        second = torch.autograd.grad(first, args, directions)
        return tuple(v.detach().cpu() for v in (y, *ordinary, *first, *second))

    native = mace_cueq._group_rows
    monkeypatch.setattr(mace_cueq, "_group_rows", lambda *args: None)
    expected = derivatives()
    assert not torch.equal(expected[2][0], expected[2][1])
    calls = []

    def group(hidden, capacity):
        calls.append(capacity)
        if device == "cuda":
            return native(hidden, capacity)
        reps = torch.tensor([2, 3, 0, 5] + [0] * (capacity - 4), dtype=torch.int32)
        assert torch.equal(hidden.index_select(0, reps).index_select(0, ids), hidden)
        return reps, ids, torch.tensor(True)

    monkeypatch.setattr(mace_cueq, "_group_rows", group)
    # A fallback would pass numerical parity without exercising compaction.
    with monkeypatch.context() as check:
        check.setattr(mace_cueq, "_aggregate", lambda *a: pytest.fail("unexpected full projection"))
        actual = derivatives()
        with torch.no_grad():
            inference = run().cpu()
    assert len(calls) == 2
    tol = 2.e-10 if dtype == torch.float64 else 8.e-5
    for a, b in zip(actual, expected, strict=True):
        torch.testing.assert_close(a, b, atol=tol, rtol=tol)
    torch.testing.assert_close(inference, expected[0], atol=tol, rtol=tol)

    # Force-only inference must keep compact filters, with no weight gradient.
    mlp.requires_grad_(False)
    saved = []

    def record(tensor):
        saved.append(tuple(tensor.shape))
        return tensor

    with torch.autograd.graph.saved_tensors_hooks(record, lambda tensor: tensor):
        y = run()
    parts = 64 // width
    cols = tp.weight_numel // parts
    assert saved.count((calls[-1], cols)) == parts
    assert (len(edges), cols) not in saved
    dh, = torch.autograd.grad(y.sin().sum(), radial)
    torch.testing.assert_close(dh.cpu(), expected[2], atol=tol, rtol=tol)

    # An overflow can return arbitrary in-range indices, so never use them.
    monkeypatch.setattr(mace_cueq, "_group_rows", lambda *args: (None, None, torch.tensor(False)))
    with torch.no_grad():
        torch.testing.assert_close(run().cpu(), expected[0], atol=tol, rtol=tol)
