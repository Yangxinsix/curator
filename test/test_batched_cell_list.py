"""Native graph contract and opt-in batched search regression tests."""
import pytest
import torch

pytest.importorskip("curator.native._neighbors")

from curator.data import BatchNeighborList, NativeNeighborList, properties as p


@pytest.mark.parametrize("backend", ["Native", "Torch"])
def test_batch_csr_offsets_and_counts(backend):
    batch = {
        p.positions: torch.tensor([[0.1, 0., 0.], [11.9, 0., 0.], [0., 0., 0.],
                                   [0., 0., 0.], [0.4, 0., 0.]]),
        p.cell: torch.stack([4.0 * torch.eye(3), *[torch.zeros(3, 3)] * 3]),
        p.pbc: torch.tensor([[True, False, False], *[[False] * 3] * 3]),
        p.n_atoms: torch.tensor([2, 0, 1, 2]),
    }
    transform = BatchNeighborList(1., neighbor_list=backend, return_cell_displacements=True)
    if backend == "Torch":
        transform = torch.jit.script(transform)
    graph = transform(batch)
    assert graph[p.n_pairs].tolist() == [2, 0, 0, 2]
    assert graph["_edge_ptr"].tolist() == [0, 1, 2, 2, 3, 4]
    assert graph["_cell_shift"].dtype == torch.long
    assert graph["_cell_shift"].tolist() == [[-3, 0, 0], [3, 0, 0], [0] * 3, [0] * 3]
    torch.testing.assert_close(graph[p.cell_displacements], graph["_cell_shift"].float() * 4)


def test_native_returns_integer_images_even_without_displacements():
    cell = 2. * torch.eye(3)
    data = {p.positions: torch.zeros(1, 3), p.cell: cell}
    graph = NativeNeighborList(2.1)(data)
    assert p.cell_displacements not in graph
    assert graph["_cell_shift"].shape == (6, 3)
    torch.testing.assert_close(graph["_cell_shift"].float() @ cell, graph[p.edge_diff])


def test_empty_batch_has_csr_sentinel():
    graph = BatchNeighborList(1.)({p.positions: torch.empty(0, 3), p.n_atoms: torch.empty(0, dtype=torch.long)})
    assert graph[p.n_pairs].numel() == 0
    assert graph["_edge_ptr"].tolist() == [0]
    assert graph["_cell_shift"].shape == (0, 3)
