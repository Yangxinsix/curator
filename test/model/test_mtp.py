from pathlib import Path

import pytest
import torch
from hydra import compose, initialize_config_dir
from hydra.utils import instantiate

from curator.data import properties
from curator.layer import GradientOutput, PairwiseDistance
from curator.model.base import NeuralNetworkPotential
from curator.model.mtp import MTP
from curator.utils import normalize_config_sequences, prune_config_targets


def _data(positions: torch.Tensor, numbers: torch.Tensor) -> properties.Type:
    num_atoms = positions.shape[0]
    edge_idx = torch.tensor(
        [(i, j) for i in range(num_atoms) for j in range(num_atoms) if i != j],
        dtype=torch.long,
        device=positions.device,
    )
    return {
        properties.Z: numbers.to(device=positions.device),
        properties.positions: positions,
        properties.edge_idx: edge_idx,
        properties.edge_diff: positions[edge_idx[:, 1]] - positions[edge_idx[:, 0]],
        properties.n_atoms: torch.tensor([num_atoms], device=positions.device),
        properties.image_idx: torch.zeros(
            num_atoms, dtype=torch.long, device=positions.device
        ),
    }


def _model() -> NeuralNetworkPotential:
    torch.manual_seed(19)
    return NeuralNetworkPotential(
        MTP(
            cutoff=4.5,
            n_max=2,
            max_rank=2,
            max_correlation=3,
            max_level=12,
            species=["Si", "O"],
            avg_num_neighbors=3.0,
        ),
        input_modules=[PairwiseDistance()],
        output_modules=[GradientOutput()],
        model_outputs=[properties.energy, properties.forces],
    ).double()


def test_mtp_low_level_basis_matches_independent_contractions() -> None:
    representation = MTP(
        species=["Si"],
        n_max=1,
        max_rank=2,
        max_correlation=3,
        max_level=6,
    ).double()
    moment_0 = torch.tensor([[2.0], [-0.5]], dtype=torch.double)
    moment_1 = torch.tensor(
        [[[1.0, 2.0, -1.0]], [[0.5, -2.0, 3.0]]], dtype=torch.double
    )
    moment_2 = torch.tensor(
        [
            [[[1.0, 2.0, 3.0], [2.0, 4.0, 5.0], [3.0, 5.0, 6.0]]],
            [[[2.0, 0.0, 1.0], [0.0, -1.0, 2.0], [1.0, 2.0, 3.0]]],
        ],
        dtype=torch.double,
    )
    trace = torch.diagonal(moment_2[:, 0], dim1=-2, dim2=-1).sum(dim=-1)
    expected = torch.stack(
        (
            moment_0[:, 0],
            trace,
            moment_0[:, 0].square(),
            moment_0[:, 0] * trace,
            moment_1[:, 0].square().sum(dim=-1),
            moment_0[:, 0].pow(3),
        ),
        dim=-1,
    )

    torch.testing.assert_close(
        representation._invariants(moment_0, moment_1, moment_2), expected
    )
    torch.testing.assert_close(
        representation.basis_levels, torch.tensor([2, 4, 4, 6, 6, 6])
    )


def test_mtp_level_and_rank_truncation_are_explicit() -> None:
    rank_zero = MTP(
        species=["Si"],
        n_max=1,
        max_rank=0,
        max_correlation=3,
        max_level=6,
    )
    assert rank_zero.descriptor_dim == 3
    assert rank_zero.basis_trace_2.numel() == 0
    assert rank_zero.basis_dot_1_1.numel() == 0
    assert rank_zero.basis_moment_0_0_0.shape == (1, 3)

    pair_only = MTP(
        species=["Si"],
        n_max=2,
        max_rank=2,
        max_correlation=2,
        max_level=9,
    )
    assert torch.all(pair_only.basis_levels <= 9)
    assert pair_only.basis_moment_0_0_0.numel() == 0
    assert pair_only.basis_vector_tensor_vector.numel() == 0
    assert pair_only.basis_dot_1_1.numel() > 0


def test_mtp_rotation_translation_and_permutation_symmetry() -> None:
    model = _model().eval()
    positions = torch.tensor(
        [[0.0, 0.0, 0.0], [1.4, 0.2, -0.1], [-0.3, 1.7, 0.4], [0.2, -0.5, 2.1]],
        dtype=torch.double,
    )
    numbers = torch.tensor([14, 8, 14, 8])
    rotation = torch.tensor(
        [[0.36, -0.48, 0.8], [0.8, 0.60, 0.0], [-0.48, 0.64, 0.60]],
        dtype=torch.double,
    )
    permutation = torch.tensor([2, 0, 3, 1])

    output = model(_data(positions, numbers))
    transformed = model(
        _data(positions @ rotation.T + torch.tensor([2.0, -1.0, 0.5]), numbers)
    )
    permuted = model(_data(positions[permutation], numbers[permutation]))

    torch.testing.assert_close(output[properties.energy], transformed[properties.energy])
    torch.testing.assert_close(
        output[properties.forces] @ rotation.T,
        transformed[properties.forces],
        atol=2e-9,
        rtol=2e-9,
    )
    torch.testing.assert_close(output[properties.energy], permuted[properties.energy])
    torch.testing.assert_close(
        output[properties.forces][permutation], permuted[properties.forces]
    )


def test_mtp_forces_match_finite_difference() -> None:
    model = _model().eval()
    positions = torch.tensor(
        [[0.0, 0.0, 0.0], [1.4, 0.2, -0.1], [-0.3, 1.7, 0.4]],
        dtype=torch.double,
    )
    numbers = torch.tensor([14, 8, 14])
    output = model(_data(positions, numbers))
    step = 1e-5
    plus = positions.clone()
    minus = positions.clone()
    plus[1, 2] += step
    minus[1, 2] -= step
    numerical = -(
        model(_data(plus, numbers))[properties.energy]
        - model(_data(minus, numbers))[properties.energy]
    ) / (2.0 * step)

    torch.testing.assert_close(
        output[properties.forces][1, 2],
        numerical.squeeze(),
        atol=3e-8,
        rtol=3e-6,
    )


def test_mtp_multispecies_channels_affect_center_energy() -> None:
    representation = MTP(
        species=["Si", "O"],
        n_max=1,
        max_rank=0,
        max_correlation=1,
        max_level=2,
    ).double()
    with torch.no_grad():
        representation.linear_coefficients.zero_()
        representation.atomic_bias.zero_()
        center_si = representation.species.index("Si")
        neighbor_o = representation.species.index("O")
        feature = torch.nonzero(
            representation.basis_moment_0[:, 0] == neighbor_o
        ).item()
        representation.linear_coefficients[center_si, feature] = 1.0
    model = NeuralNetworkPotential(
        representation,
        input_modules=[PairwiseDistance()],
        model_outputs=[properties.energy],
    ).double()
    positions = torch.tensor([[0.0, 0.0, 0.0], [1.2, 0.0, 0.0]], dtype=torch.double)

    with_oxygen = model(_data(positions, torch.tensor([14, 8])))[properties.energy]
    silicon_only = model(_data(positions, torch.tensor([14, 14])))[properties.energy]

    assert with_oxygen.abs().item() > 1e-8
    torch.testing.assert_close(silicon_only, torch.zeros_like(silicon_only))


def test_mtp_batch_matches_individual_structures() -> None:
    model = _model().eval()
    first_positions = torch.tensor(
        [[0.0, 0.0, 0.0], [1.2, 0.1, 0.0]], dtype=torch.double
    )
    first_numbers = torch.tensor([14, 8])
    second_positions = torch.tensor(
        [[0.0, 0.0, 0.0], [-0.2, 1.3, 0.1], [0.4, 0.2, 1.5]],
        dtype=torch.double,
    )
    second_numbers = torch.tensor([8, 14, 8])
    positions = torch.cat((first_positions, second_positions), dim=0)
    numbers = torch.cat((first_numbers, second_numbers))
    edge_idx = torch.tensor(
        [(i, j) for i in range(2) for j in range(2) if i != j]
        + [(i, j) for i in range(2, 5) for j in range(2, 5) if i != j],
        dtype=torch.long,
    )
    batch = {
        properties.Z: numbers,
        properties.positions: positions,
        properties.edge_idx: edge_idx,
        properties.edge_diff: positions[edge_idx[:, 1]] - positions[edge_idx[:, 0]],
        properties.n_atoms: torch.tensor([2, 3]),
        properties.image_idx: torch.tensor([0, 0, 1, 1, 1]),
    }

    actual = model(batch)
    first = model(_data(first_positions, first_numbers))
    second = model(_data(second_positions, second_numbers))

    torch.testing.assert_close(
        actual[properties.energy],
        torch.cat((first[properties.energy], second[properties.energy])),
    )
    torch.testing.assert_close(
        actual[properties.forces],
        torch.cat((first[properties.forces], second[properties.forces])),
    )


def test_mtp_energy_force_training_and_checkpoint_round_trip(tmp_path: Path) -> None:
    model = _model().train()
    positions = torch.tensor(
        [[0.0, 0.0, 0.0], [1.4, 0.2, -0.1], [-0.3, 1.7, 0.4]],
        dtype=torch.double,
    )
    numbers = torch.tensor([14, 8, 14])
    optimizer = torch.optim.SGD(model.parameters(), lr=1e-3)
    output = model(_data(positions, numbers))
    loss = output[properties.energy].square().sum() + output[
        properties.forces
    ].square().sum()
    optimizer.zero_grad()
    loss.backward()

    gradient = model.representation.linear_coefficients.grad
    assert gradient is not None
    assert torch.isfinite(gradient).all()
    optimizer.step()

    checkpoint = tmp_path / "mtp.pt"
    torch.save(model.representation.state_dict(), checkpoint)
    rebuilt = MTP(**model.representation.export_init_kwargs()).double()
    rebuilt.load_state_dict(torch.load(checkpoint, weights_only=True), strict=True)
    expected = model.eval()(_data(positions, numbers))
    actual = NeuralNetworkPotential(
        rebuilt,
        input_modules=[PairwiseDistance()],
        output_modules=[GradientOutput()],
        model_outputs=[properties.energy, properties.forces],
    ).double().eval()(_data(positions, numbers))

    torch.testing.assert_close(expected[properties.energy], actual[properties.energy])
    torch.testing.assert_close(expected[properties.forces], actual[properties.forces])


def test_mtp_empty_environment() -> None:
    representation = MTP(species=["Si"], n_max=1).double()
    model = NeuralNetworkPotential(
        representation,
        input_modules=[PairwiseDistance()],
        output_modules=[GradientOutput()],
        model_outputs=[properties.energy, properties.forces],
    ).double().eval()
    data = {
        properties.Z: torch.tensor([14]),
        properties.positions: torch.zeros(1, 3, dtype=torch.double),
        properties.edge_idx: torch.empty(0, 2, dtype=torch.long),
        properties.edge_diff: torch.empty(0, 3, dtype=torch.double),
        properties.n_atoms: torch.tensor([1]),
        properties.image_idx: torch.tensor([0]),
    }

    output = model(data)

    torch.testing.assert_close(output[properties.energy], representation.atomic_bias)
    torch.testing.assert_close(
        output[properties.forces], torch.zeros(1, 3, dtype=torch.double)
    )


def test_mtp_hydra_config() -> None:
    config_dir = str(Path(__file__).parents[2] / "curator" / "configs")
    with initialize_config_dir(config_dir=config_dir, version_base=None):
        config = compose(
            config_name="train",
            overrides=[
                "model/representation=mtp",
                "data.species=[Si,O]",
                "model.representation.n_max=2",
                "model.representation.max_level=8",
            ],
        )
    normalize_config_sequences(config)
    prune_config_targets(config)
    model = instantiate(config.model, _convert_="all")

    assert isinstance(model.representation, MTP)
    assert model.representation.num_elements == 2
    assert torch.all(model.representation.basis_levels <= 8)


@pytest.mark.parametrize("max_rank", [0, 1, 2])
@pytest.mark.parametrize("max_correlation", [1, 2, 3])
def test_mtp_torchscript(max_rank: int, max_correlation: int) -> None:
    representation = MTP(
        species=["Si", "O"],
        n_max=1,
        max_rank=max_rank,
        max_correlation=max_correlation,
        max_level=12,
    ).double()
    model = NeuralNetworkPotential(
        representation,
        input_modules=[PairwiseDistance()],
        output_modules=[GradientOutput()],
        model_outputs=[properties.energy, properties.forces],
    ).double().eval()

    torch.jit.script(model)


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"max_rank": 3}, "max_rank"),
        ({"max_correlation": 4}, "max_correlation"),
        ({"max_level": 1}, "max_level"),
        ({"radial_basis": "unknown"}, "radial_basis"),
    ],
)
def test_mtp_rejects_unsupported_truncations(kwargs: dict, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        MTP(species=["Si"], **kwargs)


@pytest.mark.parametrize("cutoff_fn", ["polynomial", "cosine"])
def test_mtp_mixed_force_loss_derivatives(cutoff_fn):
    """Check force supervision independently of the direct energy path."""
    torch.manual_seed(42)
    model = MTP(species=["O", "Si"], n_max=1, max_level=12,
                cutoff_fn=cutoff_fn, avg_num_neighbors=3.0).double()
    edges = torch.tensor([[1, 0], [0, 2], [0, 1], [1, 2]])
    types = torch.tensor([0, 1, 1])
    diff = torch.randn(4, 3, dtype=torch.double, requires_grad=True)
    coeff = model.linear_coefficients

    def energy(x, w):
        return model._reference_from_geometry(edges, x, types, 2, w, model.atomic_bias)[0]

    # Gradcheck a few coefficient directions, including repeated species
    # channels, rather than perturb every coefficient in the full basis.
    direction = torch.randn_like(coeff)

    def probe(x, step):
        return energy(x, coeff + step * direction)

    step = torch.zeros((), dtype=torch.double, requires_grad=True)
    assert torch.autograd.gradcheck(probe, (diff, step))
    assert torch.autograd.gradgradcheck(probe, (diff, step))

    def objective(w):
        edge_grad, = torch.autograd.grad(energy(diff, w).sum(), diff, create_graph=True)
        force = diff.new_zeros((3, 3)).index_add_(0, edges[:, 0], edge_grad)
        force.index_add_(0, edges[:, 1], -edge_grad)
        return (force - 0.1).square().mean()

    loss = objective(coeff)
    gradient, = torch.autograd.grad(loss, coeff)
    assert torch.isfinite(gradient).all() and gradient.abs().max() > 1e-8
    h = 1e-5
    difference = (objective(coeff + h * direction) - objective(coeff - h * direction)) / (2 * h)
    torch.testing.assert_close((gradient * direction).sum(), difference, atol=1e-8, rtol=1e-7)


@pytest.mark.parametrize("basis", ["sine", "bessel", "gaussian"])
def test_mtp_degenerate_edges_are_inactive(basis):
    model = MTP(species=["O"], n_max=2, cutoff=4.0, radial_basis=basis).double()
    edges = torch.tensor([[0, 1]] * 4)
    diff = torch.zeros(4, 3, dtype=torch.double)
    diff[:, 0] = torch.tensor([0., 4., 4.0001, 1e-6], dtype=torch.double)
    diff.requires_grad_()
    atomic, _ = model._reference_from_geometry(
        edges, diff, torch.tensor([0, 0]), 2, model.linear_coefficients, model.atomic_bias
    )
    grad, = torch.autograd.grad(atomic.sum(), diff, create_graph=True)
    mixed, = torch.autograd.grad(grad.sum(), model.linear_coefficients)
    assert torch.isfinite(atomic).all() and torch.isfinite(mixed).all()
    torch.testing.assert_close(grad[:3], torch.zeros_like(grad[:3]))
