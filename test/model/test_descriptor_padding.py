import pytest
import torch

from curator.data import properties as p
from curator.layer import PairwiseDistance, GradientOutput
from curator.model.base import NeuralNetworkPotential
from curator.model import ACE, CACE
from curator.model.mtp import MTP
from curator.model.nep import NEP


@pytest.mark.parametrize("descriptor", [MTP, NEP, ACE, CACE])
def test_masked_descriptor_edges_features_and_bias(descriptor):
    torch.manual_seed(81)
    representation = descriptor(species=["Si"], avg_num_neighbors=2.)
    with torch.no_grad():
        representation.atomic_bias.fill_(1.5)
    model = NeuralNetworkPotential(
        representation, input_modules=[PairwiseDistance()],
        output_modules=[GradientOutput(compute_edge_forces=True)], model_outputs=["all"]
    )
    batch = {
        p.Z: torch.tensor([14, 14]), p.n_atoms: torch.tensor([2]),
        p.edge_idx: torch.tensor([[0, 1], [1, 0]]),
        p.edge_diff: torch.tensor([[1., 0., 0.], [-1., 0., 0.]]),
    }
    padded = {
        p.Z: torch.tensor([14, 14, 14]), p.n_atoms: torch.tensor([2, 0, 1]),
        p.image_idx: torch.tensor([0, 0, 2]),
        p.edge_idx: torch.tensor([[0, 1], [1, 0], [2, 2]]),
        p.edge_diff: torch.tensor([[1., 0., 0.], [-1., 0., 0.], [.2, .1, .3]]),
        "edge_mask": torch.tensor([True, True, False]),
        "node_mask": torch.tensor([True, True, False]),
    }
    baseline = model(batch)
    actual = model(padded)
    for key in (p.energy, p.atomic_energy, p.node_feat, p.node_embedding, p.edge_forces, p.forces):
        n = len(baseline[key])
        torch.testing.assert_close(actual[key][:n], baseline[key])
        assert torch.count_nonzero(actual[key][n:]) == 0
    def grad(out):
        loss = out[p.energy].sum() + out[p.forces].square().sum()
        return torch.autograd.grad(loss, tuple(model.parameters()))
    for a, b in zip(grad(baseline), grad(actual), strict=True):
        torch.testing.assert_close(a, b)
