"""Torch graph capacities must not change the physical training objective."""

import pytest
import torch
from ase import Atoms
from ase.io import write

from curator.data import AtomsDataModule, BatchNeighborList, collate_atoms_data, properties as p
from curator.data.padding import micro_pad
from curator.layer import (
    GlobalRescaleShift,
    GradientOutput,
    MACEReadoutAdapter,
    MultiDomainAtomwiseNN,
    PairwiseDistance,
    PerSpeciesRescaleShift,
)
from curator.layer.interaction import (
    RealAgnosticDensityInteractionBlock,
    RealAgnosticDensityResidualInteractionBlock,
)
from curator.model.base import NeuralNetworkPotential, Representation
from curator.model.mace import MACE
from curator.model.mtp import MTP
from curator.model.nep import NEP
from curator.model.nequip import Nequip
from curator.model.painn import Painn
from curator.train import ModelOutput
from curator.train.reduction import loss_fn


def _representation(name):
    options = dict(cutoff=2.0, species=["H", "O"])
    if name == "mtp":
        return MTP(**options, n_max=2)
    if name == "nep":
        return NEP(**options, l_max=2, num_neurons=4)
    layers = dict(num_interactions=2, num_features=4, num_basis=3)
    if name == "painn":
        return Painn(cutoff=options["cutoff"], **layers)
    if name == "nequip":
        return Nequip(**options, **layers, lmax=1, radial_mlp_width=6)
    if name == "mace-density":
        options.update(interaction_cls_first=RealAgnosticDensityInteractionBlock,
                       interaction_cls=RealAgnosticDensityResidualInteractionBlock)
    return MACE(**options, **layers, lmax=1, correlation=2, radial_MLP=[6])


def _frame(n):
    # The neighbor list deliberately extends beyond the representation cutoff.
    x = torch.tensor([[0., 0., 0.], [1.1, .1, 0.], [2.1, .4, .5]], dtype=torch.double)[:n]
    edges = (~torch.eye(n, dtype=torch.bool)).nonzero()
    return {
        p.positions: x, p.Z: torch.tensor([1, 8, 1])[:n], p.n_atoms: torch.tensor([n]),
        p.edge_idx: edges, p.edge_diff: x[edges[:, 1]] - x[edges[:, 0]],
        p.n_pairs: torch.tensor([len(edges)]), p.cell: torch.eye(3, dtype=x.dtype) * 4.,
        p.energy: x.new_tensor([.15]), p.forces: .01 * x,
    }


@pytest.mark.parametrize("name", ["mace", "mace-density", "nequip", "painn", "mtp", "nep"])
def test_fixed_graphs_preserve_energies_forces_losses_and_gradients(name):
    torch.manual_seed(643)
    representation = _representation(name)
    if isinstance(representation, (MACE, Nequip)):
        # Default radial networks are bias-free. A nonzero bias makes a
        # radial-only mask leak into the tensor product at inactive edges.
        for interaction in representation.interactions:
            radial = interaction.conv.fc if name == "nequip" else interaction.conv_tp_weights
            radial[-1].bias = torch.nn.Parameter(torch.full((radial[-1].out_features,), .25))
    model = NeuralNetworkPotential(
        representation, [PairwiseDistance()],
        [GradientOutput(model_outputs=[p.forces, p.stress, p.edge_forces])],
        model_outputs=["all"],
    ).double()
    batch = collate_atoms_data([_frame(3), _frame(2)])
    padded = micro_pad(batch, buckets=[dict(graphs=4, atoms=8, edges=16)])
    # A masked edge can also join two real atoms inside the cutoff. Ignoring
    # the mask just because ordinary dummy loops are far away is incorrect.
    padded[p.edge_idx][-1] = batch[p.edge_idx][0]
    padded[p.edge_diff][-1] = batch[p.edge_diff][0]

    def evaluate(data):
        result = model(data)
        outputs = [
            ModelOutput(p.energy, torch.nn.MSELoss(), per_atom_loss=True),
            ModelOutput(p.forces, torch.nn.MSELoss(), loss_weight=100.),
        ]
        losses, counts = loss_fn(outputs, result, data, "train")
        gradients = torch.autograd.grad(losses["train_total_loss"], tuple(model.parameters()))
        return result, (losses, counts, gradients)

    physical, expected = evaluate(batch)
    fixed, actual = evaluate(padded)
    torch.testing.assert_close(actual, expected, rtol=1e-9, atol=1e-11)
    for key, mask in [(p.energy, "graph_mask"), (p.stress, "graph_mask"),
                      (p.forces, "node_mask"), (p.edge_forces, "edge_mask")]:
        torch.testing.assert_close(fixed[key][padded[mask]], physical[key], rtol=1e-9, atol=1e-11)
        assert not fixed[key][~padded[mask]].count_nonzero()
    if name in ("mace", "mace-density", "nequip"):
        active = padded["edge_mask"] & (fixed[p.edge_dist] < 2.)
        for key in (p.edge_dist_embedding, p.edge_diff_embedding):
            assert len(fixed[key]) == len(active)
            assert not fixed[key][~active].count_nonzero()
            torch.testing.assert_close(fixed[key][active], physical[key])

    # A fully masked DDP tail must still participate in backward.
    replica = micro_pad(dict(batch, graph_mask=torch.zeros(2, dtype=torch.bool)),
                        buckets=[dict(graphs=4, atoms=8, edges=16)])
    empty, (_, counts, gradients) = evaluate(replica)
    assert all(count == 0 for count in counts.values())
    assert not any(grad.count_nonzero() for grad in gradients)
    for key in (p.energy, p.forces, p.stress, p.edge_forces):
        assert not empty[key].count_nonzero()


def test_cutoff_helpers_are_scriptable():
    torch.jit.script(Representation._apply_cutoff_mask)
    torch.jit.script(Representation._mask_edge_embeddings)


@pytest.mark.parametrize("dummy_domain", [0, 9])
def test_domain_readout_masks_bias_in_selected_and_fallback_branches(dummy_domain):
    readout = MultiDomainAtomwiseNN(
        domains=[0, 1], in_features=3, n_hidden_layers=0,
        heads=[dict(key=p.energy, write_atomwise=True), "atomic_charge"],
    ).double()
    with torch.no_grad():
        for i, module in enumerate(readout.domain_modules.values()):
            module.readout_mlp[0].linear.bias.fill_(i + .5)
    batch = collate_atoms_data([_frame(3), _frame(2)])
    batch[p.node_feat] = batch[p.positions].clone()
    batch[p.domain_atom] = torch.tensor([0, 0, 0, 1, 1])
    padded = micro_pad(batch, buckets=[dict(graphs=4, atoms=8, edges=16)])
    padded[p.domain_atom][~padded["node_mask"]] = dummy_domain

    baseline = readout(batch)
    actual = readout(padded)
    for key in (p.energy, p.atomic_energy, p.atomic_charge):
        mask = padded["graph_mask" if key == p.energy else "node_mask"]
        torch.testing.assert_close(actual[key][mask], baseline[key])
        assert not actual[key][~mask].count_nonzero()
    params = tuple(readout.parameters())
    gradients = torch.autograd.grad(actual[p.energy].sum() + actual[p.atomic_charge].sum(), params)
    expected = torch.autograd.grad(baseline[p.energy].sum() + baseline[p.atomic_charge].sum(), params)
    torch.testing.assert_close(gradients, expected)


def test_position_derivatives_reuse_padded_neighbors_with_internal_search_enabled():
    # Same PairwiseDistance settings as the built-in charge equilibration model.
    distances = PairwiseDistance(compute_neighbor_list=True, compute_distance_from_R=True, cutoff=2.0)
    batch = collate_atoms_data([_frame(3)])
    padded = micro_pad(batch, buckets=[dict(graphs=3, atoms=6, edges=12)])
    padded[p.positions][1, 0] += .1
    expected = PairwiseDistance(compute_distance_from_R=True)(padded.copy())
    actual = distances(padded.copy())
    for key in (p.edge_idx, p.edge_diff, p.edge_dist):
        torch.testing.assert_close(actual[key], expected[key])
    grad = torch.autograd.grad(actual[p.edge_dist].sum(), actual[p.positions])[0]
    assert grad[padded["node_mask"]].abs().sum() > 0
    assert not grad[~padded["node_mask"]].count_nonzero()

    custom = PairwiseDistance(compute_neighbor_list=True, cutoff=2.,
                              batch_neighbor_list=BatchNeighborList(2., max_neighbors=1))
    with pytest.raises(ValueError, match="custom neighbor list"):
        custom(padded.copy())
    padded.pop(p.edge_idx)
    with pytest.raises(ValueError, match="precomputed"):
        distances(padded)


@pytest.mark.parametrize("from_positions", [False, True])
def test_internal_search_respects_loader_neighbor_cap(tmp_path, from_positions):
    path = tmp_path / "water.traj"
    water = Atoms("HOH", positions=[[0., 0., 0.], [1.1, .1, 0.], [2.1, .4, .5]],
                  cell=[10.] * 3, pbc=True)
    write(path, [water, water])
    dm = AtomsDataModule(datapath=str(path), cutoff=3., max_neighbors=1, batch_size=1,
                         num_train=1, num_val=1, num_workers=0, shuffle=False)
    dm.setup()
    batch = dm.transfer_batch_to_device(next(iter(dm.train_dataloader())), torch.device("cpu"), 0)
    assert batch["targets"] == batch["masks"] == {}
    padded = micro_pad(batch, buckets=[dict(graphs=2, atoms=5, edges=8)], cutoff=3.)
    transform = PairwiseDistance(compute_neighbor_list=True, compute_distance_from_R=from_positions,
                                 cutoff=3.)
    regular = transform(batch.copy())
    fixed = transform(padded.copy())
    assert len(regular[p.edge_idx]) == 3
    for key in (p.edge_idx, p.edge_diff, p.edge_dist):
        torch.testing.assert_close(regular[key], fixed[key][padded["edge_mask"]])

    # An explicitly supplied search can have a different cap and stays authoritative.
    custom = PairwiseDistance(compute_neighbor_list=True, cutoff=3.,
                              batch_neighbor_list=BatchNeighborList(3., neighbor_list="Torch"))
    assert len(custom(batch.copy())[p.edge_idx]) == 6
    tensors = {key: value for key, value in batch.items() if torch.is_tensor(value)}
    assert len(torch.jit.script(custom)(tensors)[p.edge_idx]) == 6


def test_internal_search_recovers_periodic_offsets_from_collated_edge_vectors():
    # Readers such as ASAP3 may supply image-corrected vectors without offsets.
    frame = _frame(2)
    frame[p.pbc] = torch.ones(1, 3, dtype=torch.bool)
    frame[p.positions][:] = frame[p.positions].new_tensor([[.1, 0., 0.], [3.9, 0., 0.]])
    frame[p.edge_diff] = frame[p.positions].new_tensor([[-.2, 0., 0.], [.2, 0., 0.]])
    batch = collate_atoms_data([frame])
    padded = micro_pad(batch, buckets=[dict(graphs=2, atoms=5, edges=8)], cutoff=1.)
    transform = PairwiseDistance(compute_neighbor_list=True, compute_distance_from_R=True, cutoff=1.)
    for inputs in (batch, padded):
        output = transform(inputs)
        torch.testing.assert_close(output[p.edge_diff][:2], frame[p.edge_diff])
        grad = torch.autograd.grad(output[p.edge_dist].sum(), output[p.positions])[0]
        torch.testing.assert_close(grad[:2, 0], grad.new_tensor([2., -2.]))


def test_default_internal_search_rebuilds_after_md_positions_change():
    transform = PairwiseDistance(compute_neighbor_list=True, compute_distance_from_R=True,
                                 compute_forces=False, cutoff=1.).eval()
    system = {p.positions: torch.tensor([[0., 0., 0.], [.5, 0., 0.]]), p.n_atoms: torch.tensor([2])}
    assert len(transform(system)[p.edge_idx]) == 2
    system[p.positions][1, 0] = 1.5
    assert not len(transform(system)[p.edge_idx])


def test_shifted_readouts_keep_dummy_rows_zero():
    batch = collate_atoms_data([_frame(3), _frame(2)])
    batch[p.node_feat] = batch[p.positions].clone()
    padded = micro_pad(batch, buckets=[dict(graphs=4, atoms=8, edges=16)])
    layer = torch.nn.Linear(3, 1).double()
    with torch.no_grad():
        layer.bias.fill_(.25)
    readout = MACEReadoutAdapter(torch.nn.ModuleList([layer]), 1, "3x0e")
    real = readout(batch)[p.energy]
    result = readout(padded)
    torch.testing.assert_close(result[p.energy][padded["graph_mask"]], real)
    assert not result[p.energy][~padded["graph_mask"]].count_nonzero()

    scale = torch.jit.script(GlobalRescaleShift(heads=[
        dict(key="atomic_charge", shift_by=1., atomwise_shift=True),
        dict(key="total_charge", shift_by=1.5, atomwise_normalization=False),
        dict(key="dipole", shift_by=.5, atomwise_normalization=False),
    ]).double().eval())
    tensors = {k: v for k, v in padded.items() if torch.is_tensor(v)}
    tensors[p.atomic_charge] = torch.zeros(8, dtype=torch.double)
    tensors[p.total_charge] = torch.zeros(4, dtype=torch.double)
    tensors[p.dipole] = torch.zeros(4, 3, dtype=torch.double)
    shifted = scale(tensors)
    torch.testing.assert_close(shifted[p.atomic_charge], padded["node_mask"].double())
    torch.testing.assert_close(shifted[p.total_charge], 1.5 * padded["graph_mask"].double())
    torch.testing.assert_close(shifted[p.dipole], .5 * padded["graph_mask"][:, None].expand(-1, 3).double())
    tensors[p.atomic_energy] = torch.zeros(8, dtype=torch.double)
    per_species = PerSpeciesRescaleShift(shifts={"H": .5, "O": .5}).double()
    torch.testing.assert_close(per_species(tensors)[p.atomic_energy], .5 * padded["node_mask"].double())
