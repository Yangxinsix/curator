"""Padded systems must not contribute to charge, electrostatics or gradients."""

import pytest
import torch

from curator.data import collate_atoms_data, properties as p
from curator.data.padding import micro_pad
from curator.layer import ChargeEquilibration, EwaldSummation, GradientOutput, PairwiseDistance
from curator.model.base import NeuralNetworkPotential
from curator.model.painn import Painn


def _frame(n):
    pos = torch.tensor([[0., 0., 0.], [1., .3, 0.], [2.1, .4, .5]], dtype=torch.double)[:n]
    edges = (~torch.eye(n, dtype=torch.bool)).nonzero()
    return {
        p.positions: pos, p.Z: torch.tensor([1, 8, 1])[:n], p.n_atoms: torch.tensor([n]),
        p.edge_idx: edges, p.edge_diff: pos[edges[:, 1]] - pos[edges[:, 0]],
        p.n_pairs: torch.tensor([len(edges)]), p.cell: torch.eye(3, dtype=pos.dtype) * (n + 4.),
    }


def _batch(padded, charged=True):
    # Include an inactive DDP replica between physical graphs, an empty
    # graph slot, and a final dummy structure with atoms and self edges.
    sizes = [2, 2, 3] if padded else [2, 3]
    data = collate_atoms_data([_frame(n) for n in sizes])
    if charged:
        data[p.total_charge] = data[p.positions].new_tensor([1., 7., -1.] if padded else [1., -1.])
    if padded:
        data["graph_mask"] = torch.tensor([True, False, True])
        data = micro_pad(data, buckets=[dict(graphs=5, atoms=10, edges=16)], cutoff=3.)
        data[p.cell].reshape(-1, 3, 3)[~data["graph_mask"]] = 0.
    return data


@pytest.mark.parametrize("charged", [False, True])
def test_padded_painn_qeq_preserves_charges_forces_and_training_gradients(charged):
    torch.manual_seed(412)
    model = NeuralNetworkPotential(
        Painn(num_interactions=2, num_features=4, num_basis=3, cutoff=2.,
              readout=dict(out_features=2),
              heads=[p.energy, dict(key=p.atomic_charge, reduction=None, write_atomwise=False)]),
        [PairwiseDistance(compute_distance_from_R=True)],
        [GradientOutput(grad_on_positions=True, grad_on_edge_diff=False),
         ChargeEquilibration(4, cutoff=3., k_cutoff=2.)],
        model_outputs=["all"],
    ).double()

    def evaluate(data):
        result = model(data)
        loss = sum(result[key].square().sum() for key in
                   (p.energy, p.forces, p.residual_forces, p.atomic_charge))
        grads = torch.autograd.grad(loss, (data[p.positions], *model.parameters()))
        return result, grads

    expected, (grad_pos, *grads) = evaluate(_batch(False, charged))
    batch = _batch(True, charged)
    actual, (padded_grad_pos, *padded_grads) = evaluate(batch)
    graph, node = batch["graph_mask"], batch["node_mask"]
    for key in (p.energy, p.ewald_energy, p.forces, p.ewald_forces, p.residual_forces, p.atomic_charge):
        mask = graph if key in (p.energy, p.ewald_energy) else node
        torch.testing.assert_close(actual[key][mask], expected[key], rtol=1e-9, atol=1e-11)
        assert not actual[key][~mask].count_nonzero()
    totals = actual[p.energy].new_zeros(graph.numel()).index_add_(
        0, batch[p.image_idx], actual[p.atomic_charge]
    )
    target = torch.zeros_like(totals)
    if charged:
        target[graph] = batch[p.total_charge][graph]
    torch.testing.assert_close(totals, target)
    torch.testing.assert_close(padded_grads, grads, rtol=1e-9, atol=1e-11)
    torch.testing.assert_close(padded_grad_pos[node], grad_pos, rtol=1e-9, atol=1e-11)
    assert not padded_grad_pos[~node].count_nonzero()


def test_float32_charge_projection_cancels_graph_offsets_in_both_directions():
    data = {k: v.float() if torch.is_tensor(v) and v.is_floating_point() else v
            for k, v in _batch(True).items()}
    data = PairwiseDistance(compute_distance_from_R=True)(data)
    active = data["node_mask"]
    raw = torch.full(active.shape, float("nan"), dtype=torch.float32)
    raw[active] = torch.tensor([2., 3., 4., 5., 6.])
    data[p.atomic_charge] = raw.requires_grad_()
    data[p.node_embedding] = raw.new_ones((len(raw), 4))
    data[p.energy] = torch.zeros_like(data[p.total_charge])
    module = ChargeEquilibration(4, cutoff=3., k_cutoff=2., compute_forces=False).float()
    charge = module(data)[p.atomic_charge]
    # The two physical systems have total charges +1 and -1. In the
    # backward pass the projection subtracts each system's mean gradient.
    weights = raw.new_tensor([2., 4., 5., 6., 8.])
    grad, = torch.autograd.grad(charge[active] @ weights, raw)
    for result, values in ((charge, [0., 1., -4/3, -1/3, 2/3]),
                           (grad, [-1., 1., -4/3, -1/3, 5/3])):
        torch.testing.assert_close(result[active], raw.new_tensor(values),
                                   rtol=torch.finfo(raw.dtype).eps, atol=0)
        assert not result[~active].count_nonzero()


def test_ewald_masks_charges_and_zero_distance_edges_before_division():
    module = EwaldSummation(cutoff=3., k_cutoff=2.)
    data = PairwiseDistance(compute_distance_from_R=True)(_batch(True))
    mask = data["edge_mask"]
    # The extra edge points to real atoms, so node masking alone is insufficient.
    data[p.edge_idx] = data[p.edge_idx].clone()
    data[p.edge_idx][-1] = data[p.edge_idx][0]
    data[p.edge_dist] = data[p.edge_dist].masked_fill(~mask, 0.)
    data[p.atomic_charge] = data[p.positions][:, 0].masked_fill(~data["node_mask"], float("nan"))
    energy = module(data)
    assert not energy[~data["graph_mask"]].count_nonzero()
    kernels = module.get_ewald_kernel(
        data[p.cell], data[p.n_atoms], data[p.positions], data[p.edge_dist],
        data[p.edge_idx], data["graph_mask"], mask,
    )
    for i, kernel in enumerate(kernels):
        charge = data[p.atomic_charge][data[p.image_idx] == i]
        if data["graph_mask"][i]:
            torch.testing.assert_close(.5 * charge @ kernel @ charge, energy[i])
        else:
            assert not kernel.count_nonzero()
    gradient = torch.autograd.grad(energy.sum(), data[p.positions])[0]
    assert gradient.isfinite().all()
    assert not gradient[~data["node_mask"]].count_nonzero()


def test_scripted_qeq_handles_empty_replica_and_shared_charge_graph():
    module = ChargeEquilibration(4, cutoff=3., k_cutoff=2.).double()
    scripted = torch.jit.script(module)
    for empty in (False, True):
        data = _batch(True)
        if empty:
            data["graph_mask"].zero_()
            data["node_mask"].zero_()
            data["edge_mask"].zero_()
            data[p.cell].zero_()
        data = PairwiseDistance(compute_distance_from_R=True)(data)
        pos = data[p.positions]
        data[p.node_embedding] = torch.cat((pos, pos[:, :1].square()), dim=-1)
        data[p.atomic_charge] = pos[:, 0] - pos[:, 1]
        data[p.energy] = torch.ones_like(data[p.total_charge])
        data[p.forces] = torch.ones_like(pos)
        actual = scripted({k: v for k, v in data.items() if torch.is_tensor(v)}, False)
        expected = module(data.copy(), False)
        if empty:
            grads = torch.autograd.grad(actual[p.energy].sum(), (pos, *module.parameters()))
            assert all(not g.count_nonzero() for g in grads)
        for key in (p.atomic_charge, p.energy, p.forces, p.residual_forces, p.ewald_energy):
            torch.testing.assert_close(actual[key], expected[key])
            if empty:
                assert not actual[key].count_nonzero()


def test_singular_cell_on_physical_graph_is_invalid():
    data = PairwiseDistance(compute_distance_from_R=True)(_batch(True))
    data[p.cell].reshape(-1, 3, 3)[0].zero_()
    data[p.atomic_charge] = data[p.positions][:, 0]
    with pytest.raises(ValueError, match="nonsingular periodic cell"):
        EwaldSummation()(data)


def test_isolated_charge_has_no_position_force_with_empty_reciprocal_grid():
    data = PairwiseDistance(compute_distance_from_R=True)(collate_atoms_data([_frame(1)]))
    pos = data[p.positions]
    data[p.atomic_charge] = pos.new_tensor([.3])
    data[p.total_charge] = pos.new_tensor([1.])
    data[p.energy] = pos.new_zeros(1)
    data[p.forces] = torch.zeros_like(pos)
    data[p.node_embedding] = pos.new_ones((1, 4))
    module = ChargeEquilibration(4, k_cutoff=.1).double()
    out = module(data.copy())
    torch.testing.assert_close(out[p.atomic_charge], data[p.total_charge])
    torch.testing.assert_close(out[p.ewald_energy], module.ewald.self_energy(data[p.total_charge]))
    for key in (p.forces, p.ewald_forces, p.residual_forces):
        assert not out[key].count_nonzero()
    with torch.no_grad(), pytest.raises(RuntimeError, match="gradient tracking"):
        module(data)
