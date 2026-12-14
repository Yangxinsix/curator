from __future__ import annotations

import torch

from curator.data import EnsureBidirectionalEdges, properties


def _edge_key(pair, displacement):
    return (int(pair[0]), int(pair[1]), *map(float, displacement))


def test_adds_missing_reverse_and_preserves_edge_fields():
    data = {
        properties.edge_idx: torch.tensor([[0, 1]], dtype=torch.long),
        properties.edge_diff: torch.tensor([[0.4, -0.2, 0.1]]),
        properties.edge_dist: torch.tensor([0.4583]),
        properties.cell_displacements: torch.tensor([[1.0, 0.0, -2.0]]),
        properties.n_pairs: torch.tensor([1], dtype=torch.long),
    }

    output = EnsureBidirectionalEdges()(data)

    assert torch.equal(
        output[properties.edge_idx],
        torch.tensor([[0, 1], [1, 0]], dtype=torch.long),
    )
    assert torch.allclose(
        output[properties.edge_diff],
        torch.tensor([[0.4, -0.2, 0.1], [-0.4, 0.2, -0.1]]),
    )
    assert torch.allclose(output[properties.edge_dist], torch.tensor([0.4583, 0.4583]))
    assert torch.allclose(
        output[properties.cell_displacements],
        torch.tensor([[1.0, 0.0, -2.0], [-1.0, 0.0, 2.0]]),
    )
    assert torch.equal(output[properties.n_pairs], torch.tensor([2]))


def test_deduplicates_edges_without_overwriting_existing_reverse_values():
    data = {
        properties.edge_idx: torch.tensor(
            [[0, 1], [0, 1], [1, 0]], dtype=torch.long
        ),
        properties.edge_diff: torch.tensor(
            [[0.5, 0.0, 0.0], [0.5, 0.0, 0.0], [-0.5, 0.0, 0.0]]
        ),
        properties.edge_dist: torch.tensor([0.5, 9.0, 0.6]),
        properties.n_pairs: torch.tensor([3]),
    }

    output = EnsureBidirectionalEdges()(data)

    assert torch.equal(
        output[properties.edge_idx],
        torch.tensor([[0, 1], [1, 0]], dtype=torch.long),
    )
    assert torch.allclose(output[properties.edge_dist], torch.tensor([0.5, 0.6]))
    assert torch.equal(output[properties.n_pairs], torch.tensor([2]))


def test_periodic_self_edge_gets_distinct_reverse_image():
    data = {
        properties.edge_idx: torch.tensor([[0, 0]], dtype=torch.long),
        properties.edge_diff: torch.tensor([[2.0, 0.0, 0.0]]),
        properties.cell_displacements: torch.tensor([[2.0, 0.0, 0.0]]),
    }

    output = EnsureBidirectionalEdges()(data)

    keys = {
        _edge_key(pair, displacement)
        for pair, displacement in zip(
            output[properties.edge_idx].tolist(),
            output[properties.edge_diff].tolist(),
        )
    }
    assert keys == {
        (0, 0, 2.0, 0.0, 0.0),
        (0, 0, -2.0, 0.0, 0.0),
    }
    assert torch.allclose(
        output[properties.cell_displacements],
        torch.tensor([[2.0, 0.0, 0.0], [-2.0, 0.0, 0.0]]),
    )


def test_copies_registered_edge_fields_to_generated_reverse(monkeypatch):
    custom_edge_field = "_edge_payload"
    monkeypatch.setattr(
        properties,
        "_EDGE_FIELDS",
        properties._EDGE_FIELDS | {custom_edge_field},
    )
    data = {
        properties.edge_idx: torch.tensor([[0, 1]], dtype=torch.long),
        properties.edge_diff: torch.tensor([[0.2, 0.0, 0.0]]),
        custom_edge_field: torch.tensor([[2.0, 3.0]]),
    }

    output = EnsureBidirectionalEdges()(data)

    assert torch.equal(
        output[custom_edge_field],
        torch.tensor([[2.0, 3.0], [2.0, 3.0]]),
    )


def test_preserves_batch_edge_grouping_and_updates_each_pair_count():
    data = {
        properties.edge_idx: torch.tensor(
            [[0, 1], [1, 0], [2, 3]], dtype=torch.long
        ),
        properties.edge_diff: torch.tensor(
            [[0.3, 0.0, 0.0], [-0.3, 0.0, 0.0], [0.8, 0.0, 0.0]]
        ),
        properties.edge_dist: torch.tensor([0.3, 0.3, 0.8]),
        properties.n_pairs: torch.tensor([2, 1]),
    }

    output = EnsureBidirectionalEdges()(data)

    assert torch.equal(output[properties.n_pairs], torch.tensor([2, 2]))
    assert torch.equal(
        output[properties.edge_idx],
        torch.tensor([[0, 1], [1, 0], [2, 3], [3, 2]], dtype=torch.long),
    )
    assert torch.allclose(
        output[properties.edge_dist],
        torch.tensor([0.3, 0.3, 0.8, 0.8]),
    )


def test_accepts_an_empty_batch():
    data = {
        properties.edge_idx: torch.empty((0, 2), dtype=torch.long),
        properties.edge_diff: torch.empty((0, 3)),
        properties.n_pairs: torch.empty((0,), dtype=torch.long),
    }

    output = EnsureBidirectionalEdges()(data)

    assert output[properties.edge_idx].shape == (0, 2)
    assert output[properties.edge_diff].shape == (0, 3)
    assert output[properties.n_pairs].shape == (0,)


def test_integer_shifts_guide_completion_and_csr_rebuild():
    p = properties
    values = torch.randn(4, 3, requires_grad=True)
    data = {
        p.edge_idx: torch.tensor([[0, 1], [0, 1], [1, 0], [3, 3]]),
        p.edge_diff: values,
        p.cell_shift: torch.tensor([[0, 0, 1], [0, 0, 2], [0, 0, -1], [0, 0, 1]]),
        p.n_atoms: torch.tensor([3, 0, 1]),
        p.n_pairs: torch.tensor([3, 0, 1]),
        p.edge_ptr: torch.tensor([0, 2, 3, 3, 4]),
    }
    output = EnsureBidirectionalEdges()(data)
    assert output[p.edge_ptr].tolist() == [0, 2, 4, 4, 6]
    assert output[p.n_pairs].tolist() == [4, 0, 2]
    assert output[p.edge_idx][:, 0].tolist() == [0, 0, 1, 1, 3, 3]
    assert output[p.cell_shift][:, 2].tolist() == [1, 2, -1, -2, 1, -1]
    output[p.edge_diff].sum().backward()
    torch.testing.assert_close(values.grad[:, 0], torch.tensor([1., 0., 1., 0.]))
    again = EnsureBidirectionalEdges()(output.copy())
    for key, value in output.items():
        torch.testing.assert_close(again[key], value)


def test_rejects_cross_frame_edges_and_padded_input():
    import pytest
    p = properties
    data = {p.edge_idx: torch.tensor([[0, 1]]), p.edge_diff: torch.rand(1, 3)}
    with pytest.raises(ValueError, match="same structure"):
        EnsureBidirectionalEdges()({**data, p.n_atoms: torch.tensor([1, 1])})
    with pytest.raises(ValueError, match="padding"):
        EnsureBidirectionalEdges()({**data, "edge_mask": torch.tensor([False])})
    with pytest.raises(ValueError, match="partition"):
        EnsureBidirectionalEdges()({**data, p.n_pairs: torch.tensor([3])})


def test_completion_after_cap_does_not_depend_on_atom_numbering():
    from curator.data import BatchNeighborList

    p = properties
    for backend in ("Native", "Torch", "Batched"):
        search = BatchNeighborList(2., neighbor_list=backend, max_neighbors=1,
                                   symmetrize_edges=True, return_cell_displacements=True)
        if backend == "Torch":
            search = torch.jit.script(search)
        for x in ((0., 0.5, 1.2), (1.2, 0.5, 0.)):
            data = {
                p.positions: torch.tensor([[v, 0., 0.] for v in x]),
                p.n_atoms: torch.tensor([3, 1]),
            }
            data[p.positions] = torch.cat((data[p.positions], torch.zeros(1, 3)))
            graph = search(data)
            assert graph[p.n_pairs].tolist() == [4, 0]
            assert graph[p.edge_ptr].tolist() == [0, 1, 3, 4, 4]
            edges = graph[p.edge_idx]
            assert set(map(tuple, edges.tolist())) == {(0, 1), (1, 0), (1, 2), (2, 1)}
            pos = graph[p.positions]
            torch.testing.assert_close(graph[p.edge_diff], pos[edges[:, 1]] - pos[edges[:, 0]])


def test_symmetrization_on_singular_partial_cell_keeps_shift_sign():
    from curator.data import BatchNeighborList

    p = properties
    for backend in ("Native", "Torch", "Batched"):
        search = BatchNeighborList(2.1, neighbor_list=backend, max_neighbors=1,
                                   symmetrize_edges=True, return_cell_displacements=True)
        graph = search({
            p.positions: torch.zeros(1, 3),
            p.cell: torch.diag(torch.tensor([2., 0., 0.])),
            p.pbc: torch.tensor([True, False, False]),
            p.n_atoms: torch.tensor([1]),
        })
        assert graph[p.n_pairs].tolist() == [2]
        assert sorted(graph[p.cell_shift][:, 0].tolist()) == [-1, 1]
        torch.testing.assert_close(graph[p.cell_displacements], graph[p.cell_shift].float() * 2)
        torch.testing.assert_close(graph[p.edge_diff], graph[p.cell_displacements])
