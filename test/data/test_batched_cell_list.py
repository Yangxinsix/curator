"""Native graph contract and opt-in batched search regression tests."""
import os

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


def _compare(batch, cutoff, max_neighbors=None, *, device="cpu"):
    batch = {k: v.to(device) for k, v in batch.items()}
    kwargs = dict(cutoff=cutoff, max_neighbors=max_neighbors, return_distance=True, return_cell_displacements=True)
    reference = BatchNeighborList(**kwargs)(batch.copy())
    actual = BatchNeighborList(**kwargs, neighbor_list="Batched", strict=True)(batch.copy())
    for key in (p.edge_idx, "_cell_shift", "_edge_ptr", p.n_pairs, p.edge_diff, p.edge_dist, p.cell_displacements):
        torch.testing.assert_close(actual[key], reference[key], msg=lambda msg: f"{key}: {msg}")
    return actual


def _mixed(dtype=torch.float64):
    cell = torch.tensor([[2.7, 0.1, 0.3], [-0.4, 3.2, 0.8], [0.1, 0.5, 2.8]], dtype=dtype)
    axes = torch.tensor([[0, 0, 0], [1, 1, 1], [1, 0, 0], [1, 1, 0], [0, 0, 0]], dtype=torch.bool)
    counts = torch.tensor([5, 11, 3, 4, 0])
    xyz = torch.rand((23, 3), generator=torch.Generator().manual_seed(3407), dtype=dtype) * 4.
    xyz[7] += 301 * cell[0] - 148 * cell[1]
    return {p.positions: xyz, p.pbc: axes, p.cell: cell * axes[..., None], p.n_atoms: counts}


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("max_neighbors", [None, 4])
@pytest.mark.parametrize("cutoff", [1., 4.85])
def test_variable_frames_partial_slanted_multi_image_and_open_graphs(dtype, max_neighbors, cutoff):
    _compare(_mixed(dtype), cutoff, max_neighbors)


def test_cutoff_ties_coincident_and_nonzero_self_images():
    batch = {
        p.positions: torch.tensor([[0., 0., 0.], [0., 0., 0.], [1., 0., 0.],
                                   [1.+1e-8, 0., 0.], [1.-1e-8, 0., 0.], [0., 0., 0.]], dtype=torch.double),
        p.pbc: torch.tensor([[False] * 3, [True] * 3]),
        p.cell: torch.cat([torch.zeros(3, 3), torch.eye(3)]),
        p.n_atoms: torch.tensor([5, 1]),
    }
    for limit in (None, 1, 4):
        _compare(batch, 1., limit)


@pytest.mark.parametrize("counts", [[1, 0, 2], [0], []])
def test_zero_pairs(counts):
    _compare({p.n_atoms: torch.tensor(counts, dtype=torch.long),
              p.positions: torch.zeros(sum(counts), 3)}, 1.0)


@pytest.mark.parametrize("limit", [{"max_edges": 4}, {"max_candidates": 4}])
def test_capacity_is_never_a_neighbor_cap(limit):
    data = _mixed()
    search = BatchNeighborList(4., neighbor_list="Batched", **limit)
    with pytest.warns(RuntimeWarning, match="fell back to Native"):
        graph = search(data.copy())
    assert search.neighbor_list.overflow_count == 1
    assert search.neighbor_list.last_fallback_reason
    expected = BatchNeighborList(4.)(data.copy())
    for key in (p.edge_idx, p.n_pairs, "_cell_shift", p.edge_diff):
        torch.testing.assert_close(graph[key], expected[key])
    with pytest.raises(RuntimeError, match="max_"):
        BatchNeighborList(4., neighbor_list="Batched", strict=True, **limit)(data)
    assert p.edge_idx not in data


@pytest.mark.parametrize("max_neighbors", [2, 8])
def test_tilted_boundary_and_nearly_equal_distances(max_neighbors):
    # Symmetric sites from MP-20 frame 14. FP64 contraction can change
    # which neighbors make the cut at 2 and their ordering at 8.
    cell = [[8.51144998, 0., 0.], [4.255724990000001, 7.371131905720552, 0.],
            [4.255724990000001, 2.457043968573518, 6.949569807407361]]
    xyz = [
        [12.76717497, 7.371131905720552, 5.212177355555521],
        [4.255724990000001, 2.4570439685735175, 1.7373924518518402],
        [8.511449980000002, 4.914087937147035, 3.4747849037036804],
        [0., 0., 0.],
        [8.51144998, 2.3073805063597677, 1.631564402824641],
        [6.253975124704561, 3.6107342217534018, 5.31800540458272],
        [8.511449980000002, 7.520795367934303, 5.31800540458272],
        [6.253975124704561, 6.217441652540669, 1.631564402824641],
        [10.768924835295442, 3.6107342217534018, 5.31800540458272],
        [10.76892483529544, 6.217441652540669, 1.631564402824641],
    ]
    _compare({p.n_atoms: torch.tensor([10]), p.positions: torch.tensor(xyz, dtype=torch.double),
              p.cell: torch.tensor(cell, dtype=torch.double)}, 5., max_neighbors)


def test_position_and_cell_gradients_include_periodic_images():
    def differentiate(backend):
        batch = _mixed()
        pos, cell = batch[p.positions].requires_grad_(), batch[p.cell].requires_grad_()
        graph = BatchNeighborList(4., neighbor_list=backend, requires_grad=True, return_distance=True)(batch)
        energy = graph[p.edge_dist].square().sum()
        return torch.autograd.grad(energy, (pos, cell))

    reference = differentiate("Native")
    actual = differentiate("Batched")
    torch.testing.assert_close(actual, reference, rtol=1e-9, atol=1e-9)


def _painn_comparison(device):
    from curator.layer import GradientOutput, PairwiseDistance
    from curator.model.base import NeuralNetworkPotential
    from curator.model.painn import Painn

    torch.manual_seed(3407)
    model = NeuralNetworkPotential(
        Painn(num_interactions=2, num_features=12, cutoff=4.85),
        input_modules=[PairwiseDistance()],
        output_modules=[GradientOutput()],
    ).double().to(device).eval()
    batch = _mixed()
    batch[p.n_atoms] = batch[p.n_atoms][:-1]
    batch[p.pbc] = batch[p.pbc][:-1]
    batch[p.cell] = batch[p.cell][:-1].reshape(-1, 3)
    batch[p.Z] = torch.ones(len(batch[p.positions]), dtype=torch.long)
    batch[p.image_idx] = torch.repeat_interleave(torch.arange(4), batch[p.n_atoms])
    batch = {k: v.to(device) for k, v in batch.items()}
    result = []
    for backend in ("Native", "Batched"):
        graph = BatchNeighborList(4.85, neighbor_list=backend, strict=backend == "Batched")(batch.copy())
        output = model(graph)
        result.append({key: output[key].detach().cpu() for key in (p.energy, p.forces)})
        del graph, output
        if device == "cuda":
            import gc
            gc.collect()
            torch.cuda.empty_cache()
    torch.testing.assert_close(result[0], result[1], rtol=1e-7, atol=1e-8)


def test_painn_energy_and_forces():
    _painn_comparison("cpu")


@pytest.mark.skipif(os.environ.get("CURATOR_TEST_CUDA") != "1", reason="explicit CUDA test only")
def test_cuda_directed_order_geometry_and_painn(cuda_guard):
    for dtype in (torch.float32, torch.float64):
        for limit in (None, 4):
            _compare(_mixed(dtype), 4.85, limit, device="cuda")
    _painn_comparison("cuda")


def test_verlet_reuse_restores_coincident_and_newly_closest_neighbors():
    nl = BatchNeighborList(1., neighbor_list="Batched", skin=0.4, max_neighbors=1, strict=True)
    ref = BatchNeighborList(1., max_neighbors=1)
    positions = torch.tensor([[0., 0., 0.], [0., 0., 0.], [1.05, 0., 0.], [2.04, 0., 0.]])
    data = {p.positions: positions, p.n_atoms: torch.tensor([4])}
    for step in range(4):
        if step:
            positions[1, 0] += 0.05
            positions[2, 0] -= 0.03
        graph, expected = nl(data.copy()), ref(data.copy())
        for key in (p.edge_idx, p.n_pairs, "_cell_shift", p.edge_diff):
            torch.testing.assert_close(graph[key], expected[key])
    assert nl.neighbor_list.rebuilds == 1
    assert nl.neighbor_list.cache_hits == 3
    positions[1, 0] += 0.1
    nl(data)
    assert nl.neighbor_list.rebuilds == 2


def test_verlet_rebuild_conditions_and_new_autograd_graph():
    from curator.data._neighborlist import BatchedCellList

    nl = BatchedCellList(1., skin=.4, return_distance=True, strict=True)
    data = {p.cell: torch.eye(3) * 2., p.pbc: torch.tensor([True] * 3)}
    for x, rebuilds in ((.2, 1), (.21, 1), (-.01, 2), (.01, 3)):
        pos = torch.tensor([[x, 0., 0.], [1.7, 0., 0.]], requires_grad=True)
        graph = nl({**data, p.positions: pos})
        grad, = torch.autograd.grad(graph[p.edge_dist].sum(), pos)
        torch.testing.assert_close(grad[:, 0], torch.tensor([2., -2.]))
        assert nl.rebuilds == rebuilds
    data[p.cell][0, 0] += 0.1
    nl({**data, p.positions: pos})
    data[p.pbc][1] = False
    nl({**data, p.positions: pos})
    assert nl.rebuilds == 5
    assert nl.__getstate__()["_cache"] is None
    nl.clear_cache()
    nl({**data, p.positions: pos})
    assert nl.rebuilds == 6


def test_ase_reader_can_reuse_verlet_candidates():
    from ase import Atoms
    from curator.data import AseDataReader
    from curator.data._neighborlist import BatchedCellList

    atoms = Atoms("HH", positions=[[.25, .25, .25], [1.72, .25, .25]], pbc=True, cell=[2] * 3)
    graph = BatchedCellList(1., skin=.2, strict=True)
    reader = AseDataReader(cutoff=1., transforms=[graph])
    for _ in range(3):
        output = reader(atoms)
        expected = AseDataReader(cutoff=1.)(atoms)
        torch.testing.assert_close(output[p.edge_diff], expected[p.edge_diff])
        atoms.positions[0, 0] += .02
    assert graph.cache_hits == 2
    assert len(reader.transforms) == 1


def test_scripted_torch_with_neighbor_cap_preserves_image_alignment():
    transform = torch.jit.script(BatchNeighborList(
        2.1, neighbor_list="Torch", max_neighbors=3, return_cell_displacements=True
    ))
    graph = transform({p.positions: torch.zeros(1, 3), p.n_atoms: torch.tensor([1]), p.cell: 2. * torch.eye(3)})
    assert graph[p.n_pairs].tolist() == [3]
    torch.testing.assert_close(graph["_cell_shift"].float() * 2, graph[p.edge_diff])


def test_custom_edge_order_becomes_valid_csr():
    class Reversed(NativeNeighborList):
        def forward(self, data):
            graph = super().forward(data)
            for key in (p.edge_idx, p.edge_diff, "_cell_shift"):
                graph[key] = graph[key].flip(0)
            return graph

    graph = BatchNeighborList(1., neighbor_list=Reversed(1.))({
        p.n_atoms: torch.tensor([2]), p.positions: torch.tensor([[0., 0., 0.], [.1, 0., 0.]])
    })
    assert graph["_edge_ptr"].tolist() == [0, 1, 2]
    assert graph[p.edge_idx].tolist() == [[0, 1], [1, 0]]
    torch.testing.assert_close(graph[p.edge_diff][:, 0], torch.tensor([.1, -.1]))


def test_empty_periodic_frame_can_supply_a_zero_cell():
    _compare({p.n_atoms: torch.tensor([0, 1]), p.positions: torch.zeros(1, 3),
              p.cell: torch.stack([torch.zeros(3, 3), torch.eye(3)])}, 1.1)


@pytest.mark.parametrize("backend", ["Native", "Batched"])
@pytest.mark.parametrize("with_frame_indices", [False, True])
def test_recompute_from_positions_and_integer_images(backend, with_frame_indices):
    from curator.layer import PairwiseDistance

    batch = _mixed(dtype=torch.float32)
    batch[p.cell].requires_grad_()
    if with_frame_indices:
        batch[p.image_idx] = torch.repeat_interleave(torch.arange(5), batch[p.n_atoms])
    nl = BatchNeighborList(4.85, neighbor_list=backend)
    expected = nl(batch.copy())
    assert p.cell_displacements not in expected
    layer = PairwiseDistance(
        compute_neighbor_list=True, compute_distance_from_R=True, cutoff=4.85, batch_neighbor_list=nl
    )
    actual = layer(batch.copy())
    torch.testing.assert_close(actual[p.edge_diff], expected[p.edge_diff], rtol=0., atol=1e-6)
    grads = torch.autograd.grad(actual[p.edge_dist].sum(), (batch[p.positions], batch[p.cell]))
    assert all(torch.isfinite(grad).all() and grad.abs().max() > 0 for grad in grads)


def test_scripted_pairwise_distance_uses_current_cell():
    from curator.layer import PairwiseDistance

    graph = NativeNeighborList(1.)({
        p.positions: torch.tensor([[.1, 0., 0.], [3.9, 0., 0.]]), p.cell: 4. * torch.eye(3),
    })
    graph[p.cell][0, 0] += .1
    layer = torch.jit.script(PairwiseDistance(compute_distance_from_R=True))
    torch.testing.assert_close(layer(graph)[p.edge_dist], torch.tensor([.3, .3]))


@pytest.mark.parametrize("store_cartesian", [False, True])
def test_strain_derivative_consistent_for_integer_or_cartesian_offsets(store_cartesian):
    from curator.layer import PairwiseDistance, Strain

    graph = NativeNeighborList(1., return_cell_displacements=store_cartesian)({
        p.positions: torch.tensor([[.1, 0., 0.], [3.9, 0., 0.]], dtype=torch.double),
        p.cell: 4. * torch.eye(3, dtype=torch.double),
        p.image_idx: torch.zeros(2, dtype=torch.long),
    })
    strained = torch.jit.script(Strain())(graph)
    actual = PairwiseDistance(compute_distance_from_R=True)(strained)
    energy = .5 * actual[p.edge_dist].square().sum()
    grad, = torch.autograd.grad(energy, actual[p.strain])
    torch.testing.assert_close(grad[0], torch.diag(torch.tensor([.08, 0., 0.], dtype=torch.double)))
