"""Physical-prefix and autodiff checks for padded PaiNN batches."""

import pytest
import torch

from curator.data import properties as p
from curator.data.collate_atoms_data import collate_atoms_data
from curator.data.padding import PaddedCollate, micro_pad, physical_batch
from curator.layer import GlobalRescaleShift, GradientOutput, PairwiseDistance
from curator.model.base import NeuralNetworkPotential
from curator.model.painn import Painn


def _frame(n, periodic=False):
    gen = torch.Generator().manual_seed(n)
    x = torch.rand(n, 3, generator=gen, dtype=torch.double) * 2
    edges = (~torch.eye(n, dtype=torch.bool)).nonzero()
    shifts = torch.zeros((len(edges), 3), dtype=torch.long)
    if periodic and n > 1:
        shifts[0, 0] = 1
        shifts[n - 1, 0] = -1
    cell = torch.eye(3, dtype=x.dtype) * 3
    diff = x[edges[:, 1]] - x[edges[:, 0]] + shifts.to(x) @ cell
    return {
        p.Z: torch.tensor(([11, 17] * n)[:n]), p.positions: x, p.n_atoms: torch.tensor([n]),
        p.pbc: torch.full((1, 3), periodic), p.cell: cell, "_cell_shift": shifts,
        p.edge_idx: edges, p.edge_diff: diff, p.n_pairs: torch.tensor([len(edges)]),
        p.energy: torch.tensor([0.3], dtype=x.dtype), p.forces: 0.01 * x,
    }


def test_micro_padding_reserves_a_safe_dummy_endpoint_and_pads_labels():
    source = [_frame(3), _frame(5)]
    del source[1][p.energy]
    batch = collate_atoms_data(source)
    batch["domain_weight"] = torch.tensor([0.5, 0.5])
    batch[p.domain] = torch.tensor([2, 2])
    batch["_edge_ptr"] = torch.cat((torch.tensor([0]), batch[p.edge_idx][:, 0].bincount().cumsum(0)))
    padded = micro_pad(batch, atom_multiple=8, edge_multiple=32)
    assert padded[p.n_atoms].tolist() == [3, 5, 8]
    assert padded[p.n_pairs].tolist() == [6, 20, 6]
    assert padded["graph_mask"].tolist() == [True, True, False]
    assert padded["masks"][p.energy].tolist() == [True, False, False]
    assert padded["masks"][p.forces].tolist() == [True, True, False]
    assert padded["node_mask"].sum() == 8 and not padded["node_mask"][8:].any()
    assert (padded[p.image_idx][8:] == 2).all()
    assert (padded[p.edge_idx][~padded["edge_mask"]] == 8).all()
    assert padded["_edge_ptr"][8:].tolist() == [26] + [32] * 8
    assert padded["_cell_shift"].shape == (32, 3)
    assert padded[p.edge_diff][26:].norm(dim=-1).min() > 5
    assert padded["weight"][-1] == padded["domain_weight"][-1] == 0
    assert padded[p.domain][-1] == 2
    for key in batch["targets"]:
        assert padded["targets"][key] is padded[key]
    original = physical_batch(padded)
    for key in batch:
        if torch.is_tensor(batch[key]):
            assert torch.equal(batch[key], original[key]), key
    # The model may replace a top-level target with its prediction.
    prediction = dict(padded, energy=padded[p.energy] + 5)
    torch.testing.assert_close(physical_batch(prediction)[p.energy], batch[p.energy] + 5)
    exact = micro_pad(batch, atom_multiple=8, edge_multiple=26)
    assert "node_mask" not in exact
    with pytest.raises(ValueError, match="already"):
        micro_pad(padded)


def test_static_shapes_empty_edges_and_overflow():
    collate = PaddedCollate(collate_atoms_data, buckets=[dict(graphs=5, atoms=10, edges=24)])
    for frames in [[_frame(1)], [_frame(4), _frame(4)], [_frame(3), _frame(2), _frame(1)]]:
        padded = collate(frames)
        assert padded["graph_mask"].shape == padded[p.energy].shape == (5,)
        assert padded[p.positions].shape == padded[p.forces].shape == (10, 3)
        assert padded[p.edge_idx].shape == (24, 2)
        assert torch.equal(padded[p.n_atoms], padded[p.image_idx].bincount())
        assert torch.equal(padded[p.n_pairs], padded[p.image_idx][padded[p.edge_idx][:, 0]].bincount(minlength=5))
        assert padded[p.cell].reshape(5, 3, 3).det().min() > 0
        assert len(padded["meta"]) == len(padded["task"]) == 5
        assert padded[p.edge_diff].norm(dim=-1).min() > 0
    with pytest.raises(ValueError, match="No bucket"):
        collate([_frame(5), _frame(3)])


def test_integer_shifts_and_replica_isolation():
    batch = collate_atoms_data([_frame(3, True)])
    diff = batch.pop(p.edge_diff)
    padded = micro_pad(batch, atom_multiple=4, edge_multiple=8)
    torch.testing.assert_close(padded[p.edge_diff][:len(diff)], diff)
    batch["graph_mask"] = torch.tensor([False])
    batch[p.positions][1] = batch[p.positions][0] - batch[p.positions].new_tensor([6.0, 0.0, 0.0])
    replica = micro_pad(batch, atom_multiple=4, edge_multiple=8)
    rebuilt = PairwiseDistance(compute_distance_from_R=True)(replica.copy())
    torch.testing.assert_close(replica[p.edge_diff], rebuilt[p.edge_diff])
    for name in ("graph_mask", "node_mask", "edge_mask"):
        assert not replica[name].any()
    assert replica[p.edge_diff].norm(dim=-1).min() > 5


@pytest.mark.parametrize("use_positions", [False, True])
@pytest.mark.parametrize("periodic", [False, True])
def test_padded_painn_energy_force_and_parameter_gradient_parity(use_positions, periodic):
    torch.manual_seed(926)
    model = NeuralNetworkPotential(
        Painn(num_interactions=2, num_features=8, num_basis=4, cutoff=5.0),
        [PairwiseDistance(compute_distance_from_R=use_positions)],
        [GradientOutput(grad_on_edge_diff=not use_positions, grad_on_positions=use_positions)],
    ).double()
    batch = collate_atoms_data([_frame(3, periodic), _frame(5, periodic)])
    if use_positions:
        cell = batch[p.cell].view(-1, 3, 3)[batch[p.image_idx][batch[p.edge_idx][:, 0]]]
        batch[p.cell_displacements] = torch.einsum("ei,eij->ej", batch["_cell_shift"].to(cell), cell)
    padded = micro_pad(batch, buckets=[dict(graphs=5, atoms=12, edges=32)])

    def evaluate(data):
        out = model(data)
        energy = out[p.energy][:2]
        forces = out[p.forces][:8]
        loss = ((energy - batch[p.energy]) / batch[p.n_atoms]).square().mean()
        loss = loss + 100 * (forces - batch[p.forces]).square().mean()
        return energy, forces, loss, *torch.autograd.grad(loss, list(model.parameters()))

    for actual, expected in zip(evaluate(padded), evaluate(batch), strict=True):
        torch.testing.assert_close(actual, expected, atol=1e-11, rtol=1e-10)


@pytest.mark.parametrize("per_atom", [False, True])
def test_shifted_painn_keeps_padded_outputs_zero_in_physical_units(per_atom):
    """A graph-level bias must not turn masked predictions back into observations."""
    torch.manual_seed(171)
    heads = [dict(key="energy", scale_by=1.7, shift_by=-2.5, atomwise_normalization=per_atom)]
    model = NeuralNetworkPotential(
        Painn(num_interactions=1, num_features=8, num_basis=4, cutoff=5.0, heads=heads),
        [PairwiseDistance()], [GradientOutput(), GlobalRescaleShift(heads=heads)],
    ).double().eval()
    batch = collate_atoms_data([_frame(3, True)])
    padded = micro_pad(batch, buckets=[dict(graphs=4, atoms=8, edges=16)])
    baseline, actual = model(batch), model(padded)
    for key, mask in [(p.energy, "graph_mask"), (p.forces, "node_mask")]:
        torch.testing.assert_close(actual[key][padded[mask]], baseline[key])
        assert torch.count_nonzero(actual[key][~padded[mask]]) == 0


def test_padding_reconstructs_unwrapped_float32_images_before_rounding():
    frame = _frame(2, periodic=True)
    frame.pop(p.edge_diff)
    frame[p.positions] = torch.tensor([[370000., 0., 0.], [0.125, 0., 0.]])
    frame[p.cell] = torch.eye(3) * 3.7
    frame["_cell_shift"] *= 100000
    padded = micro_pad(collate_atoms_data([frame]), buckets=[dict(graphs=3, atoms=8, edges=16)])
    # Float32 coordinate differences plus rounded cell translations give
    # +/-0.125 here. Preserve the cancellation in float64 until the final cast.
    cell = frame[p.cell][0, 0].double()
    displacement = (0.125 - 370000. + 100000 * cell).float()
    expected = torch.stack([displacement, -displacement])
    torch.testing.assert_close(padded[p.edge_diff][:2, 0], expected, atol=0, rtol=0)
    rebuilt = PairwiseDistance(compute_distance_from_R=True)(padded.copy())
    torch.testing.assert_close(rebuilt[p.edge_diff], padded[p.edge_diff], atol=0, rtol=0)
    assert rebuilt[p.edge_dist][2:].min() > 5.0
