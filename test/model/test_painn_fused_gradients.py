"""Numerical and selective-gradient checks for the PaiNN reduction."""

import pytest
import torch

from curator.data import properties as p
from curator.layer import GradientOutput, PairwiseDistance
from curator.model import NeuralNetworkPotential, Painn
from curator.native import painn
from test_painn_fused import cuda, fused_cuda, inputs


@pytest.mark.parametrize("count", [0, 5])
def test_painn_float64_fallback_gradcheck(count):
    values = inputs(width=2, count=count)
    assert torch.autograd.gradcheck(painn.fused_painn_messages, values)
    assert torch.autograd.gradgradcheck(painn.fused_painn_messages, values)
    mixed = values[0].float(), values[1].float(), *values[2:]
    torch.testing.assert_close(painn.fused_painn_messages(*mixed), painn.reference_painn_messages(*mixed))


@cuda
def test_cuda_fusion_selective_gradient_and_determinism(fused_cuda):
    args = inputs(width=7, device="cuda", dtype=torch.float32)
    values = (*(x.detach() for x in args[:3]), *args[3:])
    assert painn.can_fuse_painn_messages(*values)
    reference, = torch.autograd.grad(painn.reference_painn_messages(*values).sum(), values[3])
    fused, = torch.autograd.grad(painn.fused_painn_messages(*values).sum(), values[3])
    torch.testing.assert_close(fused, reference, atol=2e-6, rtol=2e-5)
    previous = torch.get_deterministic_debug_mode()
    try:
        torch.set_deterministic_debug_mode("error")
        assert not painn.can_fuse_painn_messages(*values)
        torch.testing.assert_close(painn.fused_painn_messages(*values), painn.reference_painn_messages(*values))
    finally:
        torch.set_deterministic_debug_mode(previous)


@cuda
def test_cuda_painn_trainable_parameters_and_coordinates(fused_cuda, monkeypatch):
    torch.manual_seed(223)
    rep = Painn(3, 16, 4.5, 6)
    model = NeuralNetworkPotential(
        rep, [PairwiseDistance()], [GradientOutput()],
        model_outputs=[p.energy, p.forces],
    ).cuda().eval()
    node = torch.tensor([[0., 0., 0.], [1.3, .2, .1], [.1, 1.4, .2], [1.5, 1.5, .3]], device="cuda")
    edges = torch.tensor([(i, j) for i in range(4) for j in range(4) if i != j], device="cuda")

    def evaluate(enabled):
        monkeypatch.setenv("CURATOR_PAINN_FUSED", "1" if enabled else "0")
        diff = (node[edges[:, 1]] - node[edges[:, 0]]).requires_grad_()
        batch = {
            p.Z: torch.full((4,), 14, device="cuda"), p.positions: node, p.edge_idx: edges,
            p.edge_diff: diff, p.n_atoms: torch.tensor([4], device="cuda"),
            p.image_idx: torch.zeros(4, device="cuda", dtype=torch.long),
        }
        # Use the same trainable weights for the conservative-force and parameter pullbacks.
        out = model(batch)
        gradients = torch.autograd.grad(out[p.energy].square().sum(), (diff, *model.parameters()))
        return [v.detach().cpu() for v in (out[p.energy], out[p.forces], *gradients)]

    expected = evaluate(False)
    torch.testing.assert_close(evaluate(True), expected, atol=2e-6, rtol=2e-5)
