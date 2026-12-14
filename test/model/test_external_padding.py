"""Padded external representations must expose only physical graphs to third-party code."""

import pytest
import torch
from torch import nn

from curator.data import properties as p
from curator.data.collate_atoms_data import collate_atoms_data
from curator.data.padding import micro_pad, physical_batch
from curator.layer import GradientOutput, PairwiseDistance
from curator.model import AllegroRepresentation, ESENRepresentation, NeuralNetworkPotential
from curator.model.adapter import ASECalculatorAdapter
from curator.model.utils import split_batch_structures


def _frame(n):
    positions = torch.arange(n * 3, dtype=torch.double).view(n, 3) / 5
    edges = (~torch.eye(n, dtype=torch.bool)).nonzero()
    shifts = torch.zeros(len(edges), 3, dtype=torch.double)
    shifts[0, 0] = 3
    shifts[n - 1, 0] = -3
    return {
        p.Z: torch.ones(n, dtype=torch.long), p.n_atoms: torch.tensor([n]),
        p.positions: positions, p.cell: 3 * torch.eye(3, dtype=torch.double),
        p.pbc: torch.ones(1, 3, dtype=torch.bool),
        p.edge_idx: edges, p.n_pairs: torch.tensor([len(edges)]),
        p.cell_displacements: shifts,
        p.edge_diff: positions[edges[:, 1]] - positions[edges[:, 0]] + shifts,
    }


class _Backbone(nn.Module):
    """Its global mean makes leakage visible even for isolated dummy graphs."""

    def __init__(self):
        super().__init__()
        self.scale = nn.Parameter(torch.tensor(0.7))
        self.energy_block = nn.Identity()
        self.calls = 0

    def forward(self, graph):
        self.calls += 1
        assert graph["ptr"].tolist() == [0, 2, 5]
        assert graph["batch"].tolist() == [0, 0, 1, 1, 1]
        assert graph["cell"].shape == (2, 3, 3)
        assert graph["pbc"].all()
        assert graph["edge_index"].shape == (2, 8)
        assert graph["pos"].shape == (5, 3)
        edge = graph["edge_vectors"]
        features = self.scale * (edge.square() + graph["edge_lengths"].mean())
        if "atom_types" in graph:  # Allegro output
            assert graph["num_atoms"].tolist() == [2, 3]
            return {"edge_features": features}
        assert graph["natoms"].tolist() == [2, 3]
        assert graph["nedges"].tolist() == [2, 6]
        assert graph["cell_offsets"].abs().sum() == 4
        nodes = edge.new_zeros((5, 3)).index_add(0, graph["edge_index"][0], features)
        return self.energy_block(nodes)  # eSEN feature hook


def _potential(kind, positions=False):
    options = {"species": ["H"]} if kind is AllegroRepresentation else {"use_fairchem_batch": False}
    rep = kind(backbone=_Backbone(), cutoff=5., feature_dim=4, **options)
    return NeuralNetworkPotential(
        rep, [PairwiseDistance(compute_distance_from_R=positions)],
        [GradientOutput(grad_on_positions=positions, grad_on_edge_diff=not positions,
                        compute_edge_forces=not positions,
                        model_outputs=[p.forces] if positions else [p.forces, p.stress])],
        model_outputs=["all"],
    ).double()


@pytest.mark.parametrize("kind", [AllegroRepresentation, ESENRepresentation])
@pytest.mark.parametrize("positions", [True, False])
def test_external_padded_matches_ragged_outputs_and_gradients(kind, positions):
    torch.manual_seed(592)
    model = _potential(kind, positions)
    batch = collate_atoms_data([_frame(2), _frame(3)])

    def gradients(result):
        loss = result[p.energy].square().sum() + result[p.forces].square().sum()
        if p.stress in result:
            loss = loss + result[p.stress].square().sum()
        return torch.autograd.grad(loss, tuple(model.parameters()))

    baseline = model(batch)
    expected = gradients(baseline)
    for capacity in (8, 16):
        padded = micro_pad(batch, buckets=[dict(graphs=5, atoms=capacity, edges=2 * capacity)])
        padded[p.Z][~padded["node_mask"]] = 99  # Outside the backbone's type table.
        actual = model(padded)
        for key in (p.energy, p.atomic_energy, p.node_embedding, p.node_feat, p.forces, p.edge_forces, p.stress, p.virial):
            if key not in baseline:
                continue
            count = len(baseline[key])
            torch.testing.assert_close(actual[key][:count], baseline[key])
            assert torch.count_nonzero(actual[key][count:]) == 0
        assert actual[p.node_feat].shape == (capacity, 4)
        assert actual[p.energy].shape == (5,)
        for value, reference in zip(gradients(actual), expected, strict=True):
            torch.testing.assert_close(value, reference)


@pytest.mark.parametrize("kind", [AllegroRepresentation, ESENRepresentation])
@pytest.mark.parametrize("positions", [True, False])
def test_masked_replica_keeps_zero_gradients_without_empty_backbone_call(kind, positions):
    # The adapter may convert FP64 coordinates to the backbone's FP32 dtype.
    model = _potential(kind, positions).float()
    batch = collate_atoms_data([_frame(2), _frame(3)])
    model(batch)  # Materialize lazy parameters before DDP.
    batch["graph_mask"] = torch.tensor([False, False])
    replica = micro_pad(batch, buckets=[dict(graphs=4, atoms=9, edges=16)])
    result = model(replica)
    assert model.representation.backbone.calls == 1
    for key in (p.energy, p.atomic_energy, p.node_feat, p.forces):
        assert torch.count_nonzero(result[key]) == 0
    loss = result[p.energy].sum() + result[p.forces].square().sum()
    for gradient in torch.autograd.grad(loss, tuple(model.parameters())):
        assert torch.count_nonzero(gradient) == 0


def test_external_validation_and_standalone_adapter_boundary():
    batch = collate_atoms_data([_frame(2), _frame(3)])
    # A graph-only DDP availability mask does not change the adapter input layout.
    batch["graph_mask"] = torch.tensor([True, False])
    assert [s.num_atoms for s in split_batch_structures(batch)] == [2, 3]
    padded = micro_pad(batch, buckets=[dict(graphs=5, atoms=12, edges=24)])
    with pytest.raises(ValueError, match="Disable micro_padding"):
        ASECalculatorAdapter(None)(padded)
    assert [s.num_atoms for s in split_batch_structures(physical_batch(padded))] == [2]
    model = _potential(AllegroRepresentation)
    with pytest.raises(ValueError, match="atom counts"):
        model(dict(padded, node_mask=torch.zeros_like(padded["node_mask"])))
    with pytest.raises(ValueError, match="edge counts"):
        model(dict(padded, edge_mask=torch.zeros_like(padded["edge_mask"])))
    padded["graph_mask"] = torch.tensor([False, True, False, False, False])
    with pytest.raises(ValueError, match="prefix-packed"):
        model(padded)
    padded.pop("node_mask")
    with pytest.raises(ValueError, match="node_mask"):
        model(padded)


def test_fairchem_batch_requires_only_keys_and_indexing(monkeypatch):
    class AtomicBatch:
        def __init__(self, data):
            self.keys = data.keys
            self.data = data

        def __getitem__(self, key):
            return self.data[key]

        def __setitem__(self, key, value):
            self.data[key] = value

        def __contains__(self, key):
            return key in self.data

    model = _potential(ESENRepresentation).float()
    convert = model.representation._build_native_batch
    monkeypatch.setattr(model.representation, "_build_native_batch", lambda data: AtomicBatch(convert(data)))
    batch = collate_atoms_data([_frame(2), _frame(3)])
    padded = micro_pad(batch, buckets=[dict(graphs=4, atoms=9, edges=16)])
    expected = model(batch)
    result = model(padded)
    torch.testing.assert_close(result[p.energy][:2], expected[p.energy])
    torch.testing.assert_close(result[p.forces][:5], expected[p.forces])


def test_edge_features_still_reduce_when_batch_has_equal_node_and_edge_counts():
    class EdgeModel(nn.Module):
        def forward(self, batch):
            return {"edge_features": batch["edge_vectors"].square()}

    rep = AllegroRepresentation(backbone=EdgeModel(), species=["H"], cutoff=5., feature_dim=4).double()
    frame = _frame(3)  # Six directed edges.
    isolated = _frame(3)
    for key in (p.edge_idx, p.edge_diff, p.cell_displacements):
        isolated[key] = isolated[key][:0]
    isolated[p.n_pairs] = torch.tensor([0])
    alone = rep(collate_atoms_data([frame]))
    batch = collate_atoms_data([frame, isolated])  # Six nodes, still six edges.
    padded = micro_pad(batch, buckets=[dict(graphs=4, atoms=9, edges=16)])
    for data in (batch, padded):
        actual = rep(data)
        torch.testing.assert_close(actual[p.node_feat][:3], alone[p.node_feat])
        torch.testing.assert_close(actual[p.energy][:1], alone[p.energy])
