from pathlib import Path

import pytest
import torch
from hydra import compose, initialize_config_dir
from hydra.utils import instantiate

from curator.data import properties
from curator.layer import GradientOutput, PairwiseDistance
from curator.model import NeuralNetworkPotential
from curator.model.nep import NEP
from e3nn import o3
from curator.utils import normalize_config_sequences, prune_config_targets


def _data(positions: torch.Tensor) -> properties.Type:
    n_atoms = positions.shape[0]
    edge_idx = torch.tensor(
        [(i, j) for i in range(n_atoms) for j in range(n_atoms) if i != j],
        dtype=torch.long,
        device=positions.device,
    )
    return {
        properties.Z: torch.full(
            (n_atoms,), 14, dtype=torch.long, device=positions.device
        ),
        properties.positions: positions,
        properties.edge_idx: edge_idx,
        properties.edge_diff: positions[edge_idx[:, 1]] - positions[edge_idx[:, 0]],
        properties.n_atoms: torch.tensor([n_atoms], device=positions.device),
        properties.image_idx: torch.zeros(
            n_atoms, dtype=torch.long, device=positions.device
        ),
    }


def _model(typewise_network: bool = False) -> NeuralNetworkPotential:
    torch.manual_seed(7)
    representation = NEP(
        cutoff=4.5,
        n_max_radial=2,
        n_max_angular=2,
        basis_size_radial=2,
        basis_size_angular=2,
        l_max=3,
        num_neurons=8,
        species=["Si"],
        include_q_222=True,
        include_q_1111=True,
        avg_num_neighbors=4.0,
        typewise_network=typewise_network,
    ).double()
    return NeuralNetworkPotential(
        representation,
        input_modules=[PairwiseDistance()],
        output_modules=[GradientOutput()],
        model_outputs=[properties.energy, properties.forces],
    ).double()


def test_nep_energy_invariant_and_forces_equivariant() -> None:
    model = _model().eval()
    positions = torch.tensor(
        [[0.0, 0.0, 0.0], [1.4, 0.2, -0.1], [-0.3, 1.7, 0.4], [0.2, -0.5, 2.1]],
        dtype=torch.double,
    )
    rotation = torch.tensor(
        [[0.36, -0.48, 0.8], [0.8, 0.60, 0.0], [-0.48, 0.64, 0.60]],
        dtype=torch.double,
    )

    output = model(_data(positions))
    rotated = model(_data(positions @ rotation.T))

    torch.testing.assert_close(output[properties.energy], rotated[properties.energy])
    torch.testing.assert_close(
        output[properties.forces] @ rotation.T,
        rotated[properties.forces],
        atol=2e-9,
        rtol=2e-9,
    )
    assert not output[properties.forces].requires_grad


def test_sparse_q_222_matches_wigner_contraction() -> None:
    model = _model().representation
    density = torch.randn(11, 3, 5, dtype=torch.double)
    expected = torch.einsum(
        "nai,naj,nak,ijk->na",
        density,
        density,
        density,
        o3.wigner_3j(2, 2, 2).double(),
    )

    torch.testing.assert_close(model._q_222(density), expected)


def test_nep_forces_match_finite_difference() -> None:
    model = _model(typewise_network=True).eval()
    positions = torch.tensor(
        [[0.0, 0.0, 0.0], [1.4, 0.2, -0.1], [-0.3, 1.7, 0.4]],
        dtype=torch.double,
    )
    output = model(_data(positions))
    step = 1e-5
    plus = positions.clone()
    minus = positions.clone()
    plus[1, 2] += step
    minus[1, 2] -= step
    numerical_force = -(
        model(_data(plus))[properties.energy] - model(_data(minus))[properties.energy]
    ) / (2.0 * step)

    torch.testing.assert_close(
        output[properties.forces][1, 2], numerical_force.squeeze(), atol=2e-8, rtol=2e-6
    )


def test_nep_force_loss_backpropagates_to_descriptor() -> None:
    model = _model().train()
    positions = torch.tensor(
        [[0.0, 0.0, 0.0], [1.4, 0.2, -0.1], [-0.3, 1.7, 0.4]],
        dtype=torch.double,
    )
    output = model(_data(positions))
    output[properties.forces].square().sum().backward()

    assert output[properties.forces].requires_grad
    assert model.representation.radial_coefficients.grad is not None
    assert torch.isfinite(model.representation.radial_coefficients.grad).all()


def test_nep_masks_outer_neighbor_list_and_computes_stress() -> None:
    representation = _model().representation
    gradient = GradientOutput(
        model_outputs=[properties.forces, properties.stress, properties.virial]
    )
    model = NeuralNetworkPotential(
        representation,
        input_modules=[PairwiseDistance()],
        output_modules=[gradient],
        model_outputs=[
            properties.energy,
            properties.forces,
            properties.stress,
            properties.virial,
        ],
    ).eval()
    positions = torch.tensor(
        [[0.0, 0.0, 0.0], [1.4, 0.2, -0.1], [8.0, 0.0, 0.0]],
        dtype=torch.double,
    )
    full = _data(positions)
    full[properties.cell] = torch.eye(3, dtype=torch.double).unsqueeze(0) * 10.0
    distance = torch.linalg.norm(full[properties.edge_diff], dim=-1)
    keep = distance < representation.cutoff
    filtered = _data(positions)
    filtered[properties.edge_idx] = filtered[properties.edge_idx][keep]
    filtered[properties.edge_diff] = filtered[properties.edge_diff][keep]
    filtered[properties.cell] = full[properties.cell]

    full_output = model(full)
    filtered_output = model(filtered)

    torch.testing.assert_close(
        full_output[properties.energy], filtered_output[properties.energy]
    )
    torch.testing.assert_close(
        full_output[properties.forces], filtered_output[properties.forces]
    )
    assert full_output[properties.stress].shape == (1, 6)
    assert full_output[properties.virial].shape == (1, 6)
    assert torch.isfinite(full_output[properties.stress]).all()


def test_nep_resolves_automatic_neighbor_normalization() -> None:
    class DataModule:
        @staticmethod
        def _get_avg_num_neighbors() -> float:
            return 12.5

    model = NEP(species=["Si"], avg_num_neighbors="auto")
    model.setup_from_datamodule(DataModule())

    torch.testing.assert_close(model.avg_num_neighbors, torch.tensor(12.5))


def test_nep_hydra_config_uses_training_entrypoint_normalization() -> None:
    config_dir = str(Path(__file__).parents[1] / "curator" / "configs")
    with initialize_config_dir(config_dir=config_dir, version_base=None):
        config = compose(
            config_name="train",
            overrides=["model/representation=nep", "data.species=[Si]"],
        )
    normalize_config_sequences(config)
    prune_config_targets(config)
    model = instantiate(config.model, _convert_="all")

    assert isinstance(model.representation, NEP)
    assert not model.representation._avg_num_neighbors_initialized


def test_nep_mixed_species_path_and_unknown_species_guard() -> None:
    representation = NEP(
        cutoff=4.5,
        n_max_radial=2,
        n_max_angular=2,
        basis_size_radial=2,
        basis_size_angular=2,
        l_max=2,
        num_neurons=8,
        species=["Si", "O"],
        avg_num_neighbors=4.0,
        typewise_network=True,
    ).double()
    model = NeuralNetworkPotential(
        representation,
        input_modules=[PairwiseDistance()],
        output_modules=[GradientOutput()],
        model_outputs=[properties.energy, properties.forces],
    ).double()
    positions = torch.tensor(
        [[0.0, 0.0, 0.0], [1.4, 0.2, -0.1], [-0.3, 1.7, 0.4]],
        dtype=torch.double,
    )
    mixed = _data(positions)
    mixed[properties.Z] = torch.tensor([14, 8, 14])
    output = model(mixed)

    assert torch.isfinite(output[properties.energy]).all()
    assert torch.isfinite(output[properties.forces]).all()
    unknown = _data(positions)
    unknown[properties.Z] = torch.tensor([14, 6, 8])
    with pytest.raises(ValueError, match="outside NEP species"):
        model(unknown)

    expected_network_parameters = (
        (representation.descriptor_dim + 2)
        * representation.num_neurons
        * representation.num_elements
        + 1
    )
    network_parameters = sum(
        parameter.numel()
        for name, parameter in representation.named_parameters()
        if "coefficients" not in name
    )
    assert network_parameters == expected_network_parameters


def test_nep_export_and_parameter_groups_cover_all_parameters() -> None:
    model = _model(typewise_network=True)
    kwargs = model.representation.export_init_kwargs()
    rebuilt = NEP(**kwargs)
    parameter_groups = model.parameter_groups()
    grouped = {
        id(parameter)
        for group in parameter_groups
        for parameter in group.params
    }

    assert rebuilt.descriptor_dim == model.representation.descriptor_dim
    assert {group.name for group in parameter_groups} == {"descriptor", "readout"}
    assert grouped == {id(parameter) for parameter in model.parameters()}
    torch.jit.script(model.eval())
    torch.jit.script(_model().eval())
    native_configured = _model()
    native_configured.representation.inference_backend = "native"
    torch.jit.script(native_configured.eval())


def test_nep_auto_fallback_strict_native_and_degenerate_edges():
    model = _model()
    positions = torch.zeros(2, 3, dtype=torch.double)
    reference = model(_data(positions))
    torch.testing.assert_close(reference[properties.forces], torch.zeros_like(positions))
    reference[properties.forces].sum().backward()
    for parameter in model.parameters():
        if parameter.grad is not None:
            assert torch.isfinite(parameter.grad).all()
    model.representation.set_inference_backend("auto")
    with pytest.warns(RuntimeWarning, match="Torch reference"):
        actual = model(_data(positions))
    torch.testing.assert_close(actual[properties.energy], reference[properties.energy])
    model.representation.set_inference_backend("native")
    with pytest.raises(RuntimeError, match="Native NEP is unavailable"):
        model(_data(positions))


@pytest.mark.parametrize("typewise", [False, True])
def test_nep_nonzero_joint_update(typewise):
    model = _model(typewise_network=typewise)
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=0.)
    before = {name: p.detach().clone() for name, p in model.named_parameters()}
    pos = torch.tensor([[0., 0., 0.], [1., 0.2, 0.], [0., 1., 0.3]], dtype=torch.double)
    out = model(_data(pos))
    loss = (out[properties.energy] - 1.).square().sum() + 100. * out[properties.forces].square().mean()
    loss.backward()
    optimizer.step()
    for name, parameter in model.named_parameters():
        assert torch.isfinite(parameter).all() and not torch.equal(parameter, before[name])


def test_nep_ghost_bias_only_counted_for_local_centers():
    model = _model().eval()
    with torch.no_grad():
        model.representation.output_weight.zero_()
        model.representation.atomic_bias.fill_(1.7)
    batch = _data(torch.tensor([[0., 0., 0.], [1., 0.2, 0.], [0., 1., 0.3]], dtype=torch.double))
    batch[properties.n_atoms] = torch.tensor([2])
    for key in (properties.edge_idx, properties.edge_diff):
        batch[key] = batch[key][:4]
    output = model.forward_with_lammps(batch, n_local=2, n_ghost=1)
    torch.testing.assert_close(output[properties.energy], torch.tensor([3.4], dtype=torch.double))
