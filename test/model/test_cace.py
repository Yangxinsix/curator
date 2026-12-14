from math import factorial
from pathlib import Path

import pytest
import torch
from hydra import compose, initialize_config_dir
from hydra.utils import instantiate

from curator.data import properties
from curator.layer import GradientOutput, PairwiseDistance
from curator.model.base import NeuralNetworkPotential
from curator.model.cace import CACE, _cartesian_exponents, _cartesian_monomials
from curator.config_utils import normalize_config_sequences, prune_config_targets


def _data(positions: torch.Tensor, numbers: torch.Tensor) -> properties.Type:
    num_atoms = positions.shape[0]
    edge_idx = torch.tensor(
        [(i, j) for i in range(num_atoms) for j in range(num_atoms) if i != j],
        dtype=torch.long,
        device=positions.device,
    ).reshape(-1, 2)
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


def _model(correlation: int = 3) -> NeuralNetworkPotential:
    torch.manual_seed(17)
    representation = CACE(
        cutoff=4.5,
        num_raw_radial=3,
        num_radial=2,
        l_max=3,
        correlation=correlation,
        embedding_dim=2,
        species=["Si", "O"],
        avg_num_neighbors=3.0,
        readout_hidden_features=[12],
    ).double()
    return NeuralNetworkPotential(
        representation,
        input_modules=[PairwiseDistance()],
        output_modules=[GradientOutput()],
        model_outputs=[properties.energy, properties.forces],
    ).double()


def test_cace_cartesian_basis_reproduces_dot_product_powers() -> None:
    exponents = _cartesian_exponents(4)
    exponent_tensor = torch.tensor(exponents)
    vectors = torch.randn(2, 3, dtype=torch.double)
    vectors = vectors / torch.linalg.vector_norm(vectors, dim=-1, keepdim=True)
    monomials = _cartesian_monomials(vectors, exponent_tensor)

    for degree in range(5):
        indices = [i for i, value in enumerate(exponents) if sum(value) == degree]
        coefficients = torch.tensor(
            [
                factorial(degree) / (factorial(x) * factorial(y) * factorial(z))
                for x, y, z in (exponents[i] for i in indices)
            ],
            dtype=torch.double,
        )
        actual = (coefficients * monomials[0, indices] * monomials[1, indices]).sum()
        torch.testing.assert_close(actual, vectors[0].dot(vectors[1]).pow(degree))


def test_cace_compact_angular_counts_match_published_sequence() -> None:
    expected = {
        2: [2, 3, 4, 5, 6, 7, 8, 9],
        3: [2, 4, 6, 9, 12, 16, 20, 25],
        4: [2, 4, 7, 13, 22, 36, 55, 81],
    }
    for correlation, counts in expected.items():
        for l_max, count in enumerate(counts, start=1):
            model = CACE(
                species=["Si"],
                num_raw_radial=1,
                num_radial=1,
                embedding_dim=1,
                l_max=l_max,
                correlation=correlation,
                readout_hidden_features=[2],
            )
            assert model.num_angular_features == count


def test_cace_invariants_match_explicit_paper_equations() -> None:
    model = CACE(
        species=["Si"],
        num_raw_radial=1,
        num_radial=1,
        embedding_dim=1,
        l_max=3,
        correlation=4,
        readout_hidden_features=[],
    ).double()
    exponents = [tuple(value) for value in model.cartesian_exponents.tolist()]
    index = {value: i for i, value in enumerate(exponents)}
    by_degree = [
        [value for value in exponents if sum(value) == degree]
        for degree in range(model.l_max + 1)
    ]
    density = torch.randn(2, 1, 1, len(exponents), dtype=torch.double)
    expected = [density[:, 0, 0, 0]]

    for degree in range(1, model.l_max + 1):
        value = torch.zeros(2, dtype=torch.double)
        for exponent in by_degree[degree]:
            coefficient = factorial(degree)
            for component in exponent:
                coefficient /= factorial(component)
            value += coefficient * density[:, 0, 0, index[exponent]].square()
        expected.append(value)

    for left in range(1, model.l_max + 1):
        for right in range(left, model.l_max + 1):
            if left + right > model.l_max:
                continue
            value = torch.zeros(2, dtype=torch.double)
            for first in by_degree[left]:
                for second in by_degree[right]:
                    middle = tuple(first[axis] + second[axis] for axis in range(3))
                    coefficient = factorial(left) * factorial(right)
                    for component in first + second:
                        coefficient /= factorial(component)
                    value += (
                        coefficient
                        * density[:, 0, 0, index[first]]
                        * density[:, 0, 0, index[middle]]
                        * density[:, 0, 0, index[second]]
                    )
            expected.append(value)

    for degrees in ((1, 1, 1),):
        value = torch.zeros(2, dtype=torch.double)
        for first in by_degree[degrees[0]]:
            for second in by_degree[degrees[1]]:
                for third in by_degree[degrees[2]]:
                    middle_left = tuple(first[axis] + second[axis] for axis in range(3))
                    middle_right = tuple(
                        second[axis] + third[axis] for axis in range(3)
                    )
                    value += (
                        density[:, 0, 0, index[first]]
                        * density[:, 0, 0, index[middle_left]]
                        * density[:, 0, 0, index[middle_right]]
                        * density[:, 0, 0, index[third]]
                    )
        expected.append(value)

    torch.testing.assert_close(
        model._invariants(density),
        torch.stack(expected, dim=-1).unsqueeze(1).unsqueeze(1),
    )


def test_cace_rotation_translation_and_permutation_symmetry() -> None:
    model = _model(correlation=4).eval()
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

    torch.testing.assert_close(
        output[properties.energy], transformed[properties.energy], atol=2e-9, rtol=2e-9
    )
    torch.testing.assert_close(
        output[properties.forces] @ rotation.T,
        transformed[properties.forces],
        atol=2e-8,
        rtol=2e-8,
    )
    torch.testing.assert_close(output[properties.energy], permuted[properties.energy])
    torch.testing.assert_close(
        output[properties.forces][permutation], permuted[properties.forces]
    )


def test_cace_force_matches_finite_difference() -> None:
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
        atol=2e-8,
        rtol=2e-6,
    )


def test_cace_multispecies_energy_force_training() -> None:
    model = _model().train()
    positions = torch.tensor(
        [[0.0, 0.0, 0.0], [1.4, 0.2, -0.1], [-0.3, 1.7, 0.4]],
        dtype=torch.double,
    )
    output = model(_data(positions, torch.tensor([14, 8, 14])))
    changed = model(_data(positions, torch.tensor([14, 14, 14])))
    assert not torch.allclose(output[properties.energy], changed[properties.energy])

    loss = (
        output[properties.energy].square().sum()
        + output[properties.forces].square().sum()
    )
    loss.backward()
    representation = model.representation
    for parameter in (
        representation.element_embedding.weight,
        representation.radial_mixing,
        next(representation.readout.parameters()),
    ):
        assert parameter.grad is not None
        assert torch.isfinite(parameter.grad).all()
        assert parameter.grad.abs().sum() > 0


def test_cace_empty_environment_and_local_ghost_path() -> None:
    representation = CACE(
        species=["Si", "O"],
        num_raw_radial=2,
        num_radial=2,
        embedding_dim=2,
        l_max=3,
        correlation=4,
        readout_hidden_features=[4],
    ).double()
    empty_model = (
        NeuralNetworkPotential(
            representation,
            input_modules=[PairwiseDistance()],
            output_modules=[GradientOutput()],
            model_outputs=[properties.energy, properties.forces],
        )
        .double()
        .eval()
    )
    empty = _data(torch.zeros(1, 3, dtype=torch.double), torch.tensor([14]))
    output = empty_model(empty)
    assert torch.isfinite(output[properties.energy]).all()
    torch.testing.assert_close(
        output[properties.forces], torch.zeros(1, 3, dtype=torch.double)
    )

    edge_diff = torch.tensor(
        [[1.2, 0.0, 0.0], [0.0, 1.4, 0.0], [-1.2, 0.0, 0.0], [-1.2, 1.4, 0.0]],
        dtype=torch.double,
        requires_grad=True,
    )
    local = representation(
        {
            properties.Z: torch.tensor([14, 8, 14]),
            properties.edge_idx: torch.tensor([[0, 1], [0, 2], [1, 0], [1, 2]]),
            properties.edge_diff: edge_diff,
            properties.n_atoms: torch.tensor([2]),
        },
        n_local=2,
        n_ghost=1,
    )
    assert local[properties.atomic_energy].shape == (2,)
    assert local[properties.node_feat].shape[0] == 2
    local[properties.energy].sum().backward()
    assert edge_diff.grad is not None
    assert torch.isfinite(edge_diff.grad).all()


def test_cace_checkpoint_round_trip() -> None:
    model = _model().train()
    positions = torch.tensor(
        [[0.0, 0.0, 0.0], [1.4, 0.2, -0.1], [-0.3, 1.7, 0.4]],
        dtype=torch.double,
    )
    numbers = torch.tensor([14, 8, 14])
    optimizer = torch.optim.SGD(model.parameters(), lr=1e-3)
    output = model(_data(positions, numbers))
    loss = (
        output[properties.energy].square().sum()
        + output[properties.forces].square().sum()
    )
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    rebuilt = CACE(**model.representation.export_init_kwargs()).double()
    rebuilt.load_state_dict(model.representation.state_dict(), strict=True)
    actual = (
        NeuralNetworkPotential(
            rebuilt,
            input_modules=[PairwiseDistance()],
            output_modules=[GradientOutput()],
            model_outputs=[properties.energy, properties.forces],
        )
        .double()
        .eval()(_data(positions, numbers))
    )
    expected = model.eval()(_data(positions, numbers))
    torch.testing.assert_close(expected[properties.energy], actual[properties.energy])
    torch.testing.assert_close(expected[properties.forces], actual[properties.forces])


def test_cace_hydra_config() -> None:
    config_dir = str(Path(__file__).parents[2] / "curator" / "configs")
    with initialize_config_dir(config_dir=config_dir, version_base=None):
        config = compose(
            config_name="train",
            overrides=[
                "model/representation=cace",
                "data.species=[Si,O]",
                "model.representation.num_raw_radial=3",
                "model.representation.num_radial=2",
                "model.representation.l_max=2",
                "model.representation.correlation=3",
                "model.representation.embedding_dim=2",
                "model.representation.readout_hidden_features=[8]",
            ],
        )
    normalize_config_sequences(config)
    prune_config_targets(config)
    model = instantiate(config.model, _convert_="all")

    assert isinstance(model.representation, CACE)
    assert model.representation.num_elements == 2


@pytest.mark.parametrize("correlation", [1, 2, 3, 4])
def test_cace_torchscript(correlation: int) -> None:
    model = _model(correlation=correlation).eval()
    scripted = torch.jit.script(model)
    positions = torch.tensor(
        [[0.0, 0.0, 0.0], [1.2, 0.1, 0.0], [-0.2, 1.3, 0.4]],
        dtype=torch.double,
    )
    numbers = torch.tensor([14, 8, 14])
    expected = model(_data(positions, numbers))
    actual = scripted(_data(positions, numbers))
    torch.testing.assert_close(expected[properties.energy], actual[properties.energy])
    torch.testing.assert_close(expected[properties.forces], actual[properties.forces])
