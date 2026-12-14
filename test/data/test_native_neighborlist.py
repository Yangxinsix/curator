from __future__ import annotations

import numpy as np
import pytest
import torch
from ase import Atoms
from ase.neighborlist import neighbor_list

pytest.importorskip("curator.native._neighbors")

from curator.data import AseDataReader, BatchNeighborList, NativeNeighborList, TorchNeighborList, properties
from curator.layer import GradientOutput, PairwiseDistance
from curator.model.base import NeuralNetworkPotential
from curator.model.painn import Painn
from curator.native import neighbor_pairs


def _edge_keys(edge_idx: torch.Tensor, edge_diff: torch.Tensor) -> set[tuple[int, int, tuple[float, float, float]]]:
    return {
        (int(i), int(j), tuple(np.round(diff.detach().cpu().numpy(), 8)))
        for (i, j), diff in zip(edge_idx.detach().cpu().numpy(), edge_diff, strict=True)
    }


def test_native_neighbor_list_returns_directed_edges_without_pbc():
    positions = torch.tensor(
        [
            [0.0, 0.0, 0.0],
            [0.4, 0.0, 0.0],
            [1.2, 0.0, 0.0],
        ],
        dtype=torch.float64,
    )
    data = {properties.positions: positions}

    output = NativeNeighborList(0.85, return_distance=True)(data)

    assert set(map(tuple, output[properties.edge_idx].tolist())) == {
        (0, 1),
        (1, 0),
        (1, 2),
        (2, 1),
    }
    assert torch.allclose(output[properties.edge_dist], torch.linalg.norm(output[properties.edge_diff], dim=1))
    assert torch.all(output[properties.edge_idx][1:, 0] >= output[properties.edge_idx][:-1, 0])


def test_native_neighbor_list_matches_ase_with_cell_displacements():
    cell = np.diag([4.0, 4.0, 4.0])
    positions = np.array(
        [
            [0.15, 2.0, 2.0],
            [3.85, 2.0, 2.0],
            [2.0, 0.2, 2.0],
            [2.0, 3.7, 2.0],
        ],
        dtype=np.float64,
    )
    atoms = Atoms("OOOO", positions=positions, cell=cell, pbc=True)
    ase_i, ase_j, ase_diff = neighbor_list("ijD", atoms, 0.55, self_interaction=False)
    expected = {
        (int(i), int(j), tuple(np.round(diff, 8)))
        for i, j, diff in zip(ase_i, ase_j, ase_diff, strict=True)
    }
    data = {
        properties.positions: torch.tensor(positions, dtype=torch.float64),
        properties.cell: torch.tensor(cell, dtype=torch.float64),
    }

    output = NativeNeighborList(
        0.55,
        return_distance=True,
        return_cell_displacements=True,
        num_threads=2,
    )(data)

    reconstructed = (
        data[properties.positions][output[properties.edge_idx][:, 1]]
        - data[properties.positions][output[properties.edge_idx][:, 0]]
        + output[properties.cell_displacements]
    )
    assert torch.allclose(output[properties.edge_diff], reconstructed)
    assert _edge_keys(output[properties.edge_idx], output[properties.edge_diff]) == expected


def test_native_neighbor_list_includes_periodic_self_images():
    atoms = Atoms("H", positions=[[0.0, 0.0, 0.0]], cell=np.eye(3) * 2.0, pbc=True)
    ase_i, ase_j, ase_diff = neighbor_list("ijD", atoms, 2.1, self_interaction=False)
    expected = {
        (int(i), int(j), tuple(np.round(diff, 8)))
        for i, j, diff in zip(ase_i, ase_j, ase_diff, strict=True)
    }
    data = {
        properties.positions: torch.tensor(atoms.positions, dtype=torch.float64),
        properties.cell: torch.tensor(atoms.cell.array, dtype=torch.float64),
    }

    output = NativeNeighborList(2.1)(data)

    assert len(expected) == 6
    assert _edge_keys(output[properties.edge_idx], output[properties.edge_diff]) == expected


def test_batch_neighbor_list_accepts_native_option():
    data = {
        properties.positions: torch.tensor(
            [
                [0.0, 0.0, 0.0],
                [0.4, 0.0, 0.0],
                [3.0, 0.0, 0.0],
                [3.4, 0.0, 0.0],
            ],
            dtype=torch.float64,
        ),
        properties.n_atoms: torch.tensor([2, 2], dtype=torch.long),
    }

    output = BatchNeighborList(0.85, neighbor_list="Native")(data)

    assert set(map(tuple, output[properties.edge_idx].tolist())) == {
        (0, 1),
        (1, 0),
        (2, 3),
        (3, 2),
    }


def test_native_neighbor_list_is_the_default_backend():
    assert isinstance(BatchNeighborList(1.0).neighbor_list, NativeNeighborList)
    assert isinstance(AseDataReader(1.0).transforms[-1], NativeNeighborList)


def test_native_neighbor_list_rejects_negative_thread_count():
    with pytest.raises(ValueError, match="num_threads must be non-negative"):
        NativeNeighborList(1.0, num_threads=-1)

    with pytest.raises(ValueError, match="num_threads must be non-negative"):
        neighbor_pairs(np.zeros((1, 3)), 1.0, num_threads=-1)


def _assert_periodic_graph(data, atoms, cutoff):
    i, j = data[properties.edge_idx].T
    positions = data[properties.positions]
    shifts = data[properties.cell_displacements]
    edge_diff = data[properties.edge_diff]
    torch.testing.assert_close(edge_diff, positions[j] - positions[i] + shifts, rtol=0, atol=3e-6)
    distances = torch.linalg.vector_norm(edge_diff, dim=1)
    torch.testing.assert_close(distances, data[properties.edge_dist], rtol=0, atol=2e-6)
    assert float(distances.max()) <= cutoff + 2e-6

    ref_i, ref_j, ref_offsets = neighbor_list("ijS", atoms, cutoff, self_interaction=False)
    inverse = torch.linalg.inv(data[properties.cell].double())
    integer_shifts = (shifts.double() @ inverse).round().to(torch.long)
    torch.testing.assert_close(data[properties.cell_shift], integer_shifts)
    edges = sorted(zip(i.tolist(), j.tolist(), map(tuple, integer_shifts.tolist())))
    assert edges == sorted(zip(ref_i.tolist(), ref_j.tolist(), map(tuple, ref_offsets.tolist())))
    return edges


@pytest.mark.parametrize("backend", [NativeNeighborList, TorchNeighborList])
def test_original_coordinate_shifts_across_tilted_periodic_boundary(backend):
    cell = np.array([[4.2, 0.2, 0.11], [0.4, 4.7, -0.27], [0.5, -0.15, 5.2]])
    atoms = Atoms(
        "C5",
        cell=cell,
        pbc=True,
        scaled_positions=[
            [0.0, 0.17, 0.23],
            [-1e-7, 0.21, 0.28],
            [1.0 - 1e-7, 0.28, 0.21],
            [2.15, 0.22, 0.18],
            [-1.45, 0.20, 0.25],
        ],
    )
    cutoff = 4.9
    graph = backend(cutoff, return_distance=True, return_cell_displacements=True)
    if backend is TorchNeighborList:
        graph = torch.jit.script(graph)
    data = AseDataReader(compute_neighbor_list=False, default_dtype=torch.float32)(atoms)
    _assert_periodic_graph(graph(data), atoms, cutoff)


@pytest.mark.parametrize("periodic", [[True, False, False], [True, True, False]])
def test_native_offsets_cover_far_unwrapped_coordinates_and_partial_cells(periodic):
    cell = np.array([[2.7, 0.1, 0.3], [-0.4, 3.2, 0.8], [0.0, 0.0, 0.0]])
    cell[~np.array(periodic)] = 0.0
    positions = np.array([[0.0, 0.0, 0.0], [0.4, 0.3, -0.2], [0.8, -0.1, 1.85]])
    positions[1] += 301 * cell[0] - 148 * cell[1]
    result = neighbor_pairs(positions, 1.0, cell=cell, pbc=periodic)
    assert result.count == 1
    assert result.offsets.dtype == np.int64
    assert np.abs(result.offsets).max() > 127
    assert not result.offsets[:, ~np.array(periodic)].any()
    displacement = positions[result.j] - positions[result.i] + result.offsets @ cell
    np.testing.assert_allclose(np.linalg.norm(displacement, axis=1), result.distance, rtol=0, atol=2e-12)

    atoms = Atoms("C3", positions=positions, cell=cell, pbc=periodic)
    ase_i, ase_j, ase_diff = neighbor_list("ijD", atoms, 1.0, self_interaction=False)
    expected = {
        (int(i), int(j), tuple(np.round(diff, 8)))
        for i, j, diff in zip(ase_i, ase_j, ase_diff, strict=True)
    }
    for backend in (NativeNeighborList, TorchNeighborList):
        transform = backend(1.0, return_cell_displacements=True)
        reader = AseDataReader(cutoff=1.0, transforms=[transform], default_dtype=torch.float64)
        graph = reader(atoms)
        assert graph[properties.edge_idx].shape[0] == len(ase_i) == 2
        assert _edge_keys(graph[properties.edge_idx], graph[properties.edge_diff]) == expected


def test_recompute_from_positions_preserves_periodic_shifts_in_batch():
    data = {
        properties.positions: torch.tensor([[0.1, 0., 0.], [3.9, 0., 0.], [0., 0., 0.], [0.4, 0., 0.]]),
        properties.cell: torch.cat([4.0 * torch.eye(3), torch.zeros(3, 3)]),
        properties.pbc: torch.tensor([[True, False, False], [False, False, False]]),
        properties.n_atoms: torch.tensor([2, 2]),
    }
    result = PairwiseDistance(
        compute_neighbor_list=True, compute_distance_from_R=True, cutoff=1.0
    )(data)
    torch.testing.assert_close(result[properties.edge_dist], torch.tensor([0.2, 0.2, 0.4, 0.4]))
    torch.testing.assert_close(
        result[properties.edge_diff][:, 0], torch.tensor([-0.2, 0.2, 0.4, -0.4])
    )
    torch.testing.assert_close(
        result[properties.cell_displacements][:, 0], torch.tensor([-4., 4., 0., 0.])
    )
    gradient, = torch.autograd.grad(result[properties.edge_dist].sum(), result[properties.positions])
    torch.testing.assert_close(gradient[:, 0], torch.tensor([2., -2., -2., 2.]))


# Coordinates from C-GAP-20U validation 149/224 and training 46, respectively.
@pytest.mark.parametrize(
    "dtype,energy_atol,energy_rtol,force_tol",
    [
        # Rounding rotated coordinates and summing FP32 messages can shift
        # the extensive energy by several ulps even with identical images.
        pytest.param(torch.float32, 0., 4 * torch.finfo(torch.float32).eps, 8e-5, id="fp32"),
        pytest.param(torch.float64, 1e-12, 0., 1e-11, id="fp64"),
    ],
)
@pytest.mark.parametrize(
    "positions,cell",
    [
        (
            [[0., .12967, 1.71354], [0., .389, 5.14063],
             [0., 1.58342, 1.71354], [1.25899, 1.11588, 5.14063]],
            [[2.517979, 0., 0.], [-1.258989, 2.180634, 0.], [0., .518666, 6.854169]],
        ),
        (
            [[0., 3.4215, 0.], [.81099, .86129, .85617], [1.67364, 1.70838, 0.],
             [2.48463, 2.57441, .85617], [1.62198, 3.4215, 1.71234],
             [2.43297, .86129, 2.56851], [-.05166, 1.70838, 1.71234], [.75934, 2.57441, 2.56851]],
            [[3.347277, 0., 0.], [0., 3.426239, 0.], [-.103312, 0., 3.424681]],
        ),
        (
            [[0., 0., 0.], [.83988, .84549, .86826], [1.67977, 1.69098, 0.],
             [2.51965, 2.53646, .86826], [1.66014, 0., 1.73651],
             [2.50002, .84549, 2.60477], [.01963, 1.69098, 1.73651],
             [.85951, 2.53646, 2.60477]],
            [[3.320273, 0., 0.], [.03926, 3.381953, 0.], [0., 0., 3.473028]],
        ),
    ],
    ids=["4-atom", "8-atom", "training-frame-46"],
)
def test_painn_small_periodic_cells_rotate_with_their_edges(
    positions, cell, dtype, energy_atol, energy_rtol, force_tol,
):
    cutoff = 5.0
    native = NativeNeighborList(cutoff, return_distance=True, return_cell_displacements=True)
    reader = AseDataReader(cutoff=cutoff, transforms=[native], default_dtype=dtype)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(71)
        model = NeuralNetworkPotential(
            Painn(num_interactions=3, num_features=12, cutoff=cutoff),
            input_modules=[PairwiseDistance()],
            output_modules=[GradientOutput()],
        ).to(dtype).eval()
    atoms = Atoms("C" * len(positions), positions=positions, cell=cell, pbc=True)
    unrotated = reader(atoms)
    original_edges = _assert_periodic_graph(unrotated, atoms, cutoff)
    original = model(unrotated)

    for axis, angle in [(np.array([1., 2., 3.]), .83), (np.array([-2., 1., 4.]), 1.21)]:
        rotated_atoms = atoms.copy()
        rotated_atoms.rotate(np.degrees(angle), axis, rotate_cell=True)
        basis = Atoms("C3", positions=np.eye(3))
        basis.rotate(np.degrees(angle), axis)
        rotation = torch.tensor(basis.positions, dtype=dtype)
        rotated = reader(rotated_atoms)
        assert _assert_periodic_graph(rotated, rotated_atoms, cutoff) == original_edges
        prediction = model(rotated)
        torch.testing.assert_close(
            prediction[properties.energy], original[properties.energy], rtol=energy_rtol, atol=energy_atol
        )
        # FP32 accumulation on these nearly symmetric cells is cancellation-sensitive.
        torch.testing.assert_close(
            prediction[properties.forces], original[properties.forces] @ rotation, rtol=0, atol=force_tol
        )
