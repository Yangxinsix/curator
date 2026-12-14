from itertools import product
from math import sqrt
from pathlib import Path

import torch
import pytest
from hydra import compose, initialize_config_dir
from hydra.utils import instantiate

from curator.data import properties
from curator.layer import GradientOutput, PairwiseDistance
from curator.model import ACE, NeuralNetworkPotential
from curator.model.descriptor import neighbor_density
from curator.config_utils import normalize_config_sequences, prune_config_targets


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


def _model(correlation: int = 2) -> NeuralNetworkPotential:
    torch.manual_seed(11)
    representation = ACE(
        cutoff=4.5,
        n_max=2,
        l_max=1,
        correlation=correlation,
        species=["Si", "O"],
        avg_num_neighbors=3.0,
    ).double()
    return NeuralNetworkPotential(
        representation,
        input_modules=[PairwiseDistance()],
        output_modules=[GradientOutput()],
        model_outputs=[properties.energy, properties.forces],
    ).double()


def test_neighbor_density_matches_edge_loop_and_empty_edges() -> None:
    radial = torch.tensor([[1.0, 2.0], [3.0, 4.0], [0.5, -1.0]])
    angular = torch.tensor([[2.0, -1.0], [1.0, 3.0], [4.0, 2.0]])
    center = torch.tensor([0, 1, 0])
    expected = torch.zeros(2, 2, 2)
    for edge in range(center.shape[0]):
        expected[center[edge]] += torch.outer(radial[edge], angular[edge])

    torch.testing.assert_close(
        neighbor_density(radial, angular, center, 2), expected
    )
    assert neighbor_density(radial[:0], angular[:0], center[:0], 2).shape == (2, 2, 2)


def test_ace_invariants_match_independent_index_sum() -> None:
    representation = ACE(
        cutoff=4.0,
        n_max=2,
        l_max=1,
        correlation=2,
        species=["Si"],
    ).double()
    density = torch.randn(
        2,
        representation.num_density_channels,
        representation.angular_irreps.dim,
        dtype=torch.double,
    )
    expected = []
    angular_indices = range(representation.angular_irreps.dim)
    for order in range(1, representation.correlation + 1):
        channels = getattr(representation, f"channel_combinations_{order}")
        contraction = getattr(representation, f"U_matrix_{order}")
        block = torch.zeros(
            density.shape[0],
            channels.shape[0],
            contraction.shape[-1],
            dtype=density.dtype,
        )
        for atom in range(density.shape[0]):
            for channel_index, channel_tuple in enumerate(channels.tolist()):
                for angular_tuple in product(angular_indices, repeat=order):
                    value = contraction[angular_tuple]
                    for channel, angular in zip(channel_tuple, angular_tuple):
                        value = value * density[atom, channel, angular]
                    block[atom, channel_index] += value
        expected.append(block.flatten(1))

    torch.testing.assert_close(
        representation._invariants(density),
        torch.cat(expected, dim=-1),
    )


def test_ace_second_order_matches_analytic_power_spectrum() -> None:
    representation = ACE(
        cutoff=4.0,
        n_max=2,
        l_max=2,
        correlation=2,
        species=["Si"],
    ).double()
    density = torch.randn(
        3,
        representation.num_density_channels,
        representation.angular_irreps.dim,
        dtype=torch.double,
    )
    actual = representation._invariants(density)
    order_one_size = representation.num_density_channels
    combinations = representation.channel_combinations_2
    order_two = actual[:, order_one_size:].view(
        density.shape[0], combinations.shape[0], representation.l_max + 1
    )
    expected = torch.empty_like(order_two)
    for combination_index, (left, right) in enumerate(combinations.tolist()):
        for degree in range(representation.l_max + 1):
            start = degree * degree
            stop = (degree + 1) * (degree + 1)
            expected[:, combination_index, degree] = (
                density[:, left, start:stop]
                * density[:, right, start:stop]
            ).sum(dim=-1) / sqrt(2 * degree + 1)
    torch.testing.assert_close(order_two, expected)


def test_ace_rejects_pathological_dense_coupling_request() -> None:
    with pytest.raises(ValueError, match="correlation>=3"):
        ACE(species=["Si"], l_max=4, correlation=3)
    with pytest.raises(ValueError, match="correlation=4"):
        ACE(species=["Si"], l_max=3, correlation=4)


def test_ace_rotation_translation_and_permutation_symmetry() -> None:
    model = _model(correlation=3).eval()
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
        output[properties.forces][permutation],
        permuted[properties.forces],
    )


def test_ace_empty_environment_and_fourth_correlation() -> None:
    representation = ACE(
        cutoff=4.0,
        n_max=1,
        l_max=0,
        correlation=4,
        species=["Si"],
    ).double()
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

    torch.testing.assert_close(
        output[properties.energy], representation.atomic_bias.detach()
    )
    torch.testing.assert_close(
        output[properties.forces], torch.zeros(1, 3, dtype=torch.double)
    )
    assert representation.body_order == 5


def test_ace_forces_and_virial_match_finite_difference() -> None:
    representation = _model().representation
    model = NeuralNetworkPotential(
        representation,
        input_modules=[PairwiseDistance()],
        output_modules=[
            GradientOutput(model_outputs=[properties.forces, properties.virial])
        ],
        model_outputs=[properties.energy, properties.forces, properties.virial],
    ).eval()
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
    numerical_force = -(
        model(_data(plus, numbers))[properties.energy]
        - model(_data(minus, numbers))[properties.energy]
    ) / (2.0 * step)

    torch.testing.assert_close(
        output[properties.forces][1, 2],
        numerical_force.squeeze(),
        atol=2e-8,
        rtol=2e-6,
    )
    assert output[properties.virial].shape == (1, 6)
    assert torch.isfinite(output[properties.virial]).all()


def test_ace_energy_force_training_and_state_dict_round_trip() -> None:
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

    assert model.representation.linear_coefficients.grad is not None
    assert torch.isfinite(model.representation.linear_coefficients.grad).all()
    optimizer.step()

    kwargs = model.representation.export_init_kwargs()
    rebuilt = ACE(**kwargs).double()
    rebuilt.load_state_dict(model.representation.state_dict(), strict=True)
    expected = model.eval()(_data(positions, numbers))
    actual = NeuralNetworkPotential(
        rebuilt,
        input_modules=[PairwiseDistance()],
        output_modules=[GradientOutput()],
        model_outputs=[properties.energy, properties.forces],
    ).double().eval()(_data(positions, numbers))
    torch.testing.assert_close(expected[properties.energy], actual[properties.energy])
    torch.testing.assert_close(expected[properties.forces], actual[properties.forces])


def test_ace_hydra_config() -> None:
    config_dir = str(Path(__file__).parents[2] / "curator" / "configs")
    with initialize_config_dir(config_dir=config_dir, version_base=None):
        config = compose(
            config_name="train",
            overrides=[
                "model/representation=ace",
                "data.species=[Si,O]",
                "model.representation.n_max=2",
                "model.representation.l_max=1",
                "model.representation.correlation=2",
            ],
        )
    normalize_config_sequences(config)
    prune_config_targets(config)
    model = instantiate(config.model, _convert_="all")

    assert isinstance(model.representation, ACE)
    assert model.representation.num_elements == 2


def test_ace_torchscript_all_correlation_orders() -> None:
    for correlation in range(1, 5):
        torch.jit.script(_model(correlation=correlation).eval())
    native_configured = _model()
    native_configured.representation.inference_backend = "native"
    torch.jit.script(native_configured.eval())
