"""Exercise the CPU fallback even when torch-scatter is installed."""

import pytest
import torch

from curator.utils import scatter_add


@pytest.mark.parametrize("scripted", [False, True])
def test_explicit_size_preserves_isolated_nodes_and_gradients(scripted):
    reduce = torch.jit.script(scatter_add) if scripted else scatter_add
    edges = torch.tensor([[1., 2.], [3., 4.], [5., 6.]], requires_grad=True)
    centers = torch.tensor([0, 2, 0])
    nodes = reduce(edges, centers, dim=0, dim_size=4)
    torch.testing.assert_close(nodes, torch.tensor([[6., 8.], [0., 0.], [3., 4.], [0., 0.]]))
    nodes.square().sum().backward()
    torch.testing.assert_close(edges.grad, 2 * nodes.detach()[centers])


@pytest.mark.parametrize("dim_size", [None, 0, 4])
def test_empty_edges_with_inferred_and_explicit_size(dim_size):
    src = torch.empty((2, 0), dtype=torch.float64)
    nodes = scatter_add(src, torch.empty(0, dtype=torch.long), dim=-1, dim_size=dim_size)
    torch.testing.assert_close(nodes, src.new_zeros((2, dim_size or 0)))


def test_scatter_add_accumulates_in_supplied_destination():
    out = torch.ones(4)
    result = scatter_add(torch.tensor([2., 3.]), torch.tensor([1, 1]), out=out)
    assert result is out
    torch.testing.assert_close(out, torch.tensor([1., 6., 1., 1.]))
