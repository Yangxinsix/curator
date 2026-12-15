"""A folded single-domain graph is the oracle for each distributed backbone."""

from copy import deepcopy

import pytest
import torch

from curator.data import properties as p
from curator.graph.torch import requires_reverse_edges
from curator.layer import GradientOutput, PairwiseDistance
from curator.layer.interaction import (
    RealAgnosticDensityInteractionBlock,
    RealAgnosticDensityResidualInteractionBlock,
)
from curator.model import NeuralNetworkPotential, Painn
from curator.model.mace import MACE
from curator.model.nequip import Nequip


def _representation(name):
    options = dict(
        num_interactions=3, num_features=4, num_basis=3, cutoff=3.0,
        heads=[dict(key=p.energy, write_atomwise=True)],
    )
    if name == "painn":
        return Painn(**options)
    if name == "painn-scaled":
        return Painn(**options, message_residual_scale=0.75, state_vector_scale=0.5,
                     message_vector_scale=0.8, layer_scales=[1.1, 1.2, 0.9])
    options.update(species=["H", "O"], lmax=1)
    if name == "nequip":
        return Nequip(**options, radial_mlp_width=6, resnet=True, parity=False)
    if name == "mace-density":
        options.update(interaction_cls_first=RealAgnosticDensityInteractionBlock,
                       interaction_cls=RealAgnosticDensityResidualInteractionBlock)
    return MACE(**options, correlation=2, radial_MLP=[6])


@pytest.fixture(scope="module", params=["painn", "painn-scaled", "mace", "mace-density", "nequip"])
def model(request):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(445)
        return NeuralNetworkPotential(
            _representation(request.param), [PairwiseDistance()],
            [GradientOutput(compute_edge_forces_only=True)],
            model_outputs=[p.energy, p.atomic_energy, p.node_feat],
        ).double()


class _Halo:
    """Mirror all three atoms in reverse order. Empty ranks can still host ghosts."""

    def __init__(self, n_local, n_ghost):
        self.rows = torch.arange(n_local + n_ghost)
        if n_local and n_ghost:
            self.rows[n_local:] = torch.arange(n_local).flip(0)
        self.forward_widths = []
        self.reverse_widths = []

    def forward_exchange(self, source, dest, width):
        self.forward_widths.append(width)
        dest.copy_(source[self.rows])

    def reverse_exchange(self, source, dest, width):
        self.reverse_widths.append(width)
        dest.zero_().index_add_(0, self.rows, source)


@pytest.mark.parametrize("n_local,n_ghost,training", [
    (0, 0, False), (0, 2, False), (1, 0, False),
    (3, 0, False), (3, 3, False), (3, 3, True),
])
def test_halo_matches_folded_graph(model, n_local, n_ghost, training):
    # Deployment freezes all weights. Even an empty rank must participate in
    # every exchange while differentiating with respect to edge displacements.
    if not training:
        model = deepcopy(model).eval().requires_grad_(False)
    positions = torch.tensor([[0.0, 0.2, 0.1], [0.8, -0.2, -0.3], [-1.2, -0.1, 0.25]],
                             dtype=torch.double)
    # Consecutive entries are reverse pairs, so we can compare the individual
    # directed derivatives even when a representation receives at column 1.
    edges = torch.tensor([[0, 1], [1, 0], [1, 2], [2, 1], [2, 0], [0, 2]])
    edges = edges[edges.max(dim=1).values < n_local]
    diff = positions[edges[:, 1]] - positions[edges[:, 0]]
    data = {
        p.Z: torch.tensor([1, 8, 1])[:n_local], p.n_atoms: torch.tensor([n_local]),
        p.image_idx: torch.zeros(n_local, dtype=torch.long),
        p.edge_idx: edges, p.edge_diff: diff, p.n_pairs: torch.tensor([len(edges)]),
    }
    reference = model(data)
    reverse = isinstance(model.representation, MACE)
    assert requires_reverse_edges(model) == reverse

    halo = _Halo(n_local, n_ghost)
    expanded = edges.clone()
    if n_ghost:
        expanded[:, 1] = n_local + n_ghost - 1 - edges[:, 1]
    result = model.forward_with_lammps(
        {**data, p.edge_idx: expanded}, lammps_data=halo, n_local=n_local, n_ghost=n_ghost,
    )
    assert len(halo.forward_widths) == 3
    assert halo.reverse_widths == halo.forward_widths[::-1]
    assert result[p.atomic_energy].shape == (n_local,)
    for key in (p.energy, p.atomic_energy, p.node_feat):
        torch.testing.assert_close(result[key], reference[key])
    expected = reference[p.edge_forces]
    if reverse:
        expected = -expected.reshape(-1, 2, 3).flip(1).reshape(-1, 3)
    torch.testing.assert_close(result[p.edge_forces], expected)

    # The force loss differentiates through both directions of communication.
    if training:
        def gradients(output):
            loss = output[p.energy].square().sum() + output[p.edge_forces].square().sum()
            return torch.autograd.grad(loss, tuple(model.parameters()), allow_unused=True)

        torch.testing.assert_close(gradients(result), gradients(reference))
