import pytest
import torch

from curator.data import properties as p
from curator.layer import PairwiseDistance, Strain


def external_edges():
    return {
        p.positions: torch.tensor([[0.0, 0, 0], [0.75, 0, 0]]),
        p.cell: torch.eye(3),
        p.image_idx: torch.zeros(2, dtype=torch.long),
        p.edge_idx: torch.tensor([[0, 0], [0, 1]]),
        p.edge_diff: torch.tensor([[1.0, 0, 0], [-0.25, 0, 0]], requires_grad=True),
    }


@pytest.mark.parametrize("script", [False, True])
def test_vector_only_graph_keeps_images_and_position_gradients(script):
    pair = PairwiseDistance(compute_distance_from_R=True)
    if script:
        pair = torch.jit.script(pair)
    data = pair(external_edges())
    torch.testing.assert_close(data[p.edge_dist], torch.tensor([1.0, 0.25]))
    gradient, = torch.autograd.grad(data[p.edge_dist].sum(), data[p.positions])
    torch.testing.assert_close(gradient, torch.tensor([[1.0, 0, 0], [-1.0, 0, 0]]))
    data[p.positions] = torch.tensor([[0.0, 0, 0], [0.5, 0, 0]])
    torch.testing.assert_close(pair(data)[p.edge_dist], torch.tensor([1.0, 0.5]))


def test_vector_only_graph_translations_follow_strain():
    data = torch.jit.script(Strain())(external_edges())
    data = PairwiseDistance(compute_distance_from_R=True)(data)
    response, = torch.autograd.grad(data[p.edge_dist].sum(), data[p.strain])
    torch.testing.assert_close(response[0], torch.diag(torch.tensor([1.25, 0.0, 0.0])))
