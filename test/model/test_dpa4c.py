from pathlib import Path

import pytest
import torch
from hydra import compose, initialize_config_dir
from hydra.utils import instantiate

from curator.data import properties
from curator.layer import GradientOutput, PairwiseDistance
from curator.model.base import NeuralNetworkPotential
from curator.model.dpa4c import (
    DPA4C,
    _angular_basis,
    _degree_channels,
    _packed_l2_to_stf,
)
from curator.utils import normalize_config_sequences, prune_config_targets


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
        properties.image_idx: torch.zeros(num_atoms, dtype=torch.long, device=positions.device),
    }


def _batched_data(
    frames: list[tuple[torch.Tensor, torch.Tensor]],
) -> properties.Type:
    positions = torch.cat([frame[0] for frame in frames])
    numbers = torch.cat([frame[1] for frame in frames])
    edges = []
    image_idx = []
    offset = 0
    for image, (frame_positions, _) in enumerate(frames):
        count = frame_positions.shape[0]
        edges.extend((offset + i, offset + j) for i in range(count) for j in range(count) if i != j)
        image_idx.extend([image] * count)
        offset += count
    edge_idx = torch.tensor(edges, dtype=torch.long, device=positions.device).reshape(-1, 2)
    return {
        properties.Z: numbers.to(device=positions.device),
        properties.positions: positions,
        properties.edge_idx: edge_idx,
        properties.edge_diff: positions[edge_idx[:, 1]] - positions[edge_idx[:, 0]],
        properties.n_atoms: torch.tensor([frame[0].shape[0] for frame in frames], device=positions.device),
        properties.image_idx: torch.tensor(image_idx, dtype=torch.long, device=positions.device),
    }


def _model(virial: bool = False) -> NeuralNetworkPotential:
    torch.manual_seed(29)
    representation = DPA4C(
        cutoff=4.5,
        channels=8,
        l_max=2,
        radial_modes=0,
        n_radial=4,
        species=["Si", "O"],
        readout_hidden_features=[16, 16],
    ).double()
    outputs = [properties.forces]
    if virial:
        outputs.append(properties.virial)
    return NeuralNetworkPotential(
        representation,
        input_modules=[PairwiseDistance()],
        output_modules=[GradientOutput(model_outputs=outputs)],
        model_outputs=[properties.energy, *outputs],
    ).double()


def test_dpa4c_published_widths_and_cartesian_harmonics() -> None:
    assert _degree_channels(8, 4) == [8, 4, 4, 1, 1]
    assert _degree_channels(32, 4) == [32, 8, 4, 1, 1]
    assert _degree_channels(128, 4) == [128, 16, 8, 1, 1]
    expected = {2: (40, 70), 3: (47, 81), 4: (56, 93)}
    for l_max, (moment_dim, descriptor_dim) in expected.items():
        model = DPA4C(
            channels=8,
            l_max=l_max,
            species=["Si"],
            n_radial=2,
            readout_hidden_features=[4],
        )
        assert (model.moment_dim, model.descriptor_dim) == (
            moment_dim,
            descriptor_dim,
        )

    vectors = torch.randn(2, 3, dtype=torch.double)
    basis = _angular_basis(vectors, 4)
    for degree in range(5):
        left = basis[0, degree * degree : (degree + 1) * (degree + 1)]
        right = basis[1, degree * degree : (degree + 1) * (degree + 1)]
        expected_dot = (vectors[0].norm() * vectors[1].norm()).pow(
            degree
        ) * torch.special.legendre_polynomial_p(
            vectors[0].dot(vectors[1]) / (vectors[0].norm() * vectors[1].norm()),
            degree,
        )
        torch.testing.assert_close(left.dot(right), expected_dot, atol=2e-12, rtol=2e-12)


def test_dpa4c_stf_and_invariant_block_oracles() -> None:
    representation = DPA4C(
        channels=8,
        l_max=2,
        species=["Si"],
        n_radial=2,
        readout_hidden_features=[4],
    ).double()
    packed = torch.randn(3, 5, dtype=torch.double)
    stf = _packed_l2_to_stf(packed)
    torch.testing.assert_close(
        torch.einsum("ni,mi->nm", packed, packed),
        torch.einsum("nij,mij->nm", stf, stf),
    )
    torch.testing.assert_close(stf, stf.transpose(-1, -2))
    torch.testing.assert_close(stf.diagonal(dim1=-2, dim2=-1).sum(-1), torch.zeros(3, dtype=torch.double))

    moments = torch.randn(2, representation.moment_dim, dtype=torch.double)
    blocks, scalar, quartic = representation._invariants(moments)
    degree_one = moments[:, 8:20].reshape(2, 3, 4)
    gram_one = torch.einsum("nmc,nmd->ncd", degree_one, degree_one)
    row, column = torch.triu_indices(4, 4)
    gram_scale = torch.where(row == column, 1.0, 2.0).sqrt()
    torch.testing.assert_close(blocks[0], gram_one[:, row, column] * gram_scale)
    torch.testing.assert_close(scalar, moments[:, :8])
    assert [block.shape[1] for block in blocks] == [10, 10, 20, 4]
    assert quartic.shape == (2, 8)

    degree_two = moments[:, 20:40].reshape(2, 5, 4)
    vectors = (degree_one @ representation.projection_1).transpose(1, 2)
    tensors = _packed_l2_to_stf((degree_two @ representation.projection_2).transpose(1, 2))
    expected_112 = -torch.einsum("nai,nbij,ncj->nacb", vectors, tensors, vectors) / (5.0**0.5)
    expected_112 = expected_112.flatten(1)[:, representation.bispectrum_index_112]
    expected_112 = expected_112 * representation.bispectrum_scale_112
    expected_222 = -((12.0 / 35.0) ** 0.5) * torch.einsum("naij,nbjk,ncki->nabc", tensors, tensors, tensors)
    expected_222 = expected_222.flatten(1)[:, representation.bispectrum_index_222]
    expected_222 = expected_222 * representation.bispectrum_scale_222
    expected_quartic = torch.einsum("nbij,naj->nbai", tensors, vectors).square().sum(-1).flatten(1)
    torch.testing.assert_close(blocks[2], expected_112)
    torch.testing.assert_close(blocks[3], expected_222)
    torch.testing.assert_close(quartic, expected_quartic)

    empty_descriptor, empty_moments = representation._descriptor_from_geometry(
        torch.empty((0, 2), dtype=torch.long),
        torch.empty((0, 3), dtype=torch.double),
        torch.tensor([0]),
    )
    torch.testing.assert_close(empty_moments, torch.zeros_like(empty_moments))
    torch.testing.assert_close(empty_descriptor[0, :8], representation.element_embedding.weight[0])
    torch.testing.assert_close(empty_descriptor[0, 8:16], torch.zeros(8, dtype=torch.double))
    torch.testing.assert_close(empty_descriptor[0, 16:18], torch.full((2,), 0.5, dtype=torch.double))
    torch.testing.assert_close(empty_descriptor[0, 18:], torch.zeros(52, dtype=torch.double))


def test_dpa4c_rotation_inversion_translation_and_permutation() -> None:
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
    reflection = torch.diag(torch.tensor([-1.0, 1.0, 1.0], dtype=torch.double))
    permutation = torch.tensor([2, 0, 3, 1])
    output = model(_data(positions, numbers))
    for transform in (rotation, reflection):
        transformed = model(
            _data(
                positions @ transform.T + torch.tensor([2.0, -1.0, 0.5]),
                numbers,
            )
        )
        torch.testing.assert_close(
            output[properties.energy], transformed[properties.energy], atol=2e-9, rtol=2e-9
        )
        torch.testing.assert_close(
            output[properties.forces] @ transform.T, transformed[properties.forces], atol=2e-8, rtol=2e-8
        )
    permuted = model(_data(positions[permutation], numbers[permutation]))
    torch.testing.assert_close(output[properties.energy], permuted[properties.energy])
    torch.testing.assert_close(output[properties.forces][permutation], permuted[properties.forces])


def test_dpa4c_small_exposes_differentiable_response_features() -> None:
    torch.manual_seed(17)
    model = DPA4C(cutoff=5.5, channels=32, l_max=3, radial_modes=4, species=["H", "O"]).double()
    spec = model.response_feature_spec()
    positions = torch.randn(5, 3, dtype=torch.double, requires_grad=True)
    numbers = torch.tensor([1, 8, 1, 8, 1])
    original = model(_data(positions, numbers))
    scalar, vector = original[spec.scalar_key], original[spec.vector_key]
    assert scalar.shape == (5, model.descriptor_dim)
    assert vector.shape == (5, 3, 8)
    assert spec.irreps.dim == model.descriptor_dim + 3 * 8
    torch.testing.assert_close(
        spec.flatten(original)[:, model.descriptor_dim :].reshape(5, 8, 3),
        vector.transpose(1, 2),
    )

    rotation = torch.tensor(
        [[0.36, -0.48, 0.8], [0.8, 0.60, 0.0], [-0.48, 0.64, 0.60]],
        dtype=torch.double,
    )
    for transform in (rotation, -rotation):
        changed = model(_data(positions @ transform.T, numbers))
        torch.testing.assert_close(changed[spec.scalar_key], scalar)
        torch.testing.assert_close(changed[spec.vector_key], transform @ vector)

    # Force training differentiates feature-dependent forces into backbone weights.
    force = -torch.autograd.grad(vector.square().sum(), positions, create_graph=True)[0]
    weight_grad = torch.autograd.grad(force.square().sum(), model.pair_network.input.linear.weight)[0]
    assert torch.isfinite(weight_grad).all() and weight_grad.abs().max() > 0


def test_dpa4c_l3_radial_modes_rotation_and_training_smoke() -> None:
    torch.manual_seed(31)
    representation = DPA4C(
        cutoff=4.5,
        channels=8,
        l_max=3,
        radial_modes=2,
        n_radial=3,
        species=["Si", "O"],
        readout_hidden_features=[8, 8],
    ).double()
    model = NeuralNetworkPotential(
        representation,
        input_modules=[PairwiseDistance()],
        output_modules=[GradientOutput()],
        model_outputs=[properties.energy, properties.forces],
    ).double()
    positions = torch.tensor(
        [[0.0, 0.0, 0.0], [1.3, 0.2, -0.1], [-0.4, 1.6, 0.3], [0.1, -0.5, 1.9]],
        dtype=torch.double,
    )
    numbers = torch.tensor([14, 8, 14, 8])
    rotation = torch.tensor(
        [[0.36, -0.48, 0.8], [0.8, 0.60, 0.0], [-0.48, 0.64, 0.60]],
        dtype=torch.double,
    )
    output = model(_data(positions, numbers))
    transformed = model(_data(positions @ rotation.T, numbers))
    torch.testing.assert_close(
        output[properties.energy], transformed[properties.energy], atol=2e-9, rtol=2e-9
    )
    torch.testing.assert_close(
        output[properties.forces] @ rotation.T,
        transformed[properties.forces],
        atol=2e-8,
        rtol=2e-8,
    )
    (output[properties.energy].square().sum() + output[properties.forces].square().sum()).backward()
    mode_parameters = list(representation.radial_mode_head.parameters())
    assert mode_parameters and all(parameter.grad is not None for parameter in mode_parameters)
    assert all(torch.isfinite(parameter.grad).all() for parameter in mode_parameters)


def test_dpa4c_energy_force_and_virial_finite_difference() -> None:
    model = _model(virial=True).eval()
    positions = torch.tensor(
        [[0.0, 0.0, 0.0], [1.4, 0.2, -0.1], [-0.3, 1.7, 0.4]],
        dtype=torch.double,
    )
    numbers = torch.tensor([14, 8, 14])
    output = model(_data(positions, numbers))
    step = 1.0e-5
    plus = positions.clone()
    minus = positions.clone()
    plus[1, 2] += step
    minus[1, 2] -= step
    numerical_force = -(
        model(_data(plus, numbers))[properties.energy] - model(_data(minus, numbers))[properties.energy]
    ) / (2.0 * step)
    torch.testing.assert_close(
        output[properties.forces][1, 2], numerical_force.squeeze(), atol=2e-8, rtol=2e-6
    )

    plus = positions.clone()
    minus = positions.clone()
    plus[:, 0] *= 1.0 + step
    minus[:, 0] *= 1.0 - step
    numerical_virial = -(
        model(_data(plus, numbers))[properties.energy] - model(_data(minus, numbers))[properties.energy]
    ) / (2.0 * step)
    torch.testing.assert_close(
        output[properties.virial][0, 0], numerical_virial.squeeze(), atol=2e-8, rtol=2e-6
    )


def test_dpa4c_batch_multispecies_empty_and_local_ghost() -> None:
    model = _model().eval()
    frame_a = (
        torch.tensor([[0.0, 0.0, 0.0], [1.2, 0.1, 0.0]], dtype=torch.double),
        torch.tensor([14, 8]),
    )
    frame_b = (
        torch.tensor([[0.2, 0.0, 0.0], [-0.3, 1.3, 0.2], [0.1, -0.4, 1.5]], dtype=torch.double),
        torch.tensor([8, 14, 8]),
    )
    batched = model(_batched_data([frame_a, frame_b]))
    separate = [model(_data(*frame)) for frame in (frame_a, frame_b)]
    torch.testing.assert_close(
        batched[properties.energy],
        torch.cat([result[properties.energy] for result in separate]),
    )
    torch.testing.assert_close(
        batched[properties.forces],
        torch.cat([result[properties.forces] for result in separate]),
    )
    changed = model(_data(frame_b[0], torch.tensor([14, 14, 14])))
    assert not torch.allclose(separate[1][properties.energy], changed[properties.energy])

    empty = model(_data(torch.zeros(1, 3, dtype=torch.double), torch.tensor([14])))
    assert torch.isfinite(empty[properties.energy]).all()
    torch.testing.assert_close(empty[properties.forces], torch.zeros(1, 3, dtype=torch.double))

    representation = model.representation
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
    local[properties.energy].sum().backward()
    assert edge_diff.grad is not None and torch.isfinite(edge_diff.grad).all()


def test_dpa4c_energy_force_training_parameter_groups_and_checkpoint() -> None:
    model = _model().train()
    positions = torch.tensor(
        [[0.0, 0.0, 0.0], [1.4, 0.2, -0.1], [-0.3, 1.7, 0.4], [0.4, -0.8, 1.2]],
        dtype=torch.double,
    )
    numbers = torch.tensor([14, 8, 14, 8])
    output = model(_data(positions, numbers))
    loss = output[properties.energy].square().sum() + output[properties.forces].square().sum()
    loss.backward()
    representation = model.representation
    grouped = [parameter for group in representation.parameter_groups() for parameter in group.params]
    assert len(grouped) == len({id(parameter) for parameter in grouped})
    assert {id(parameter) for parameter in grouped} == {
        id(parameter) for parameter in representation.parameters()
    }
    for parameter in representation.parameters():
        assert parameter.grad is not None
        assert torch.isfinite(parameter.grad).all()

    rebuilt = DPA4C(**representation.export_init_kwargs()).double()
    rebuilt.load_state_dict(representation.state_dict(), strict=True)
    expected = model.eval()(_data(positions, numbers))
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
    torch.testing.assert_close(expected[properties.energy], actual[properties.energy])
    torch.testing.assert_close(expected[properties.forces], actual[properties.forces])


def test_dpa4c_hydra_torchscript_and_native_materialization() -> None:
    config_dir = str(Path(__file__).parents[2] / "curator" / "configs")
    with initialize_config_dir(config_dir=config_dir, version_base=None):
        config = compose(
            config_name="train",
            overrides=[
                "model/representation=dpa4c",
                "data.species=[Si,O]",
                "model.representation.n_radial=4",
                "model.representation.readout_hidden_features=[16,16]",
            ],
        )
    normalize_config_sequences(config)
    prune_config_targets(config)
    configured = instantiate(config.model, _convert_="all")
    assert isinstance(configured.representation, DPA4C)

    model = _model().eval()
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

    artifact = model.representation._materialize_native(step=0.5)
    assert artifact["profile"].tolist() == [8, 4, 4, 4, 2]
    assert artifact["radial_table"].shape == (10, 8, 3)
    assert torch.isfinite(artifact["radial_table"]).all()
    assert artifact["bispectrum_indices"].shape == (24, 3)
    assert artifact["readout_activation"].item() == 0
    with pytest.raises(ValueError, match="integer multiple"):
        model.representation._materialize_native(step=0.7)


@pytest.mark.parametrize("profile", ["dpa4c", "dpa4c_small"])
@pytest.mark.parametrize("data", ["custom", "multi_domain"])
def test_dpa4c_profiles_use_consistent_graph_cutoffs(profile, data):
    config_dir = str(Path(__file__).parents[2] / "curator" / "configs")
    with initialize_config_dir(config_dir=config_dir, version_base=None):
        cfg = compose(
            config_name="train",
            overrides=[f"data={data}", f"model/representation={profile}", "data.species=[Si,O]"],
        )
    assert cfg.data.cutoff == cfg.model.representation.cutoff == 6.0
    cfg.data.cutoff = 5.5
    model = instantiate(cfg.model.representation, _convert_="all")
    assert model.cutoff == 5.5
    assert (model.channels, model.l_max, model.radial_modes) == (
        (32, 3, 4) if profile == "dpa4c_small" else (8, 2, 0)
    )
    batch = _data(torch.randn(3, 3), torch.tensor([14, 8, 8]))
    out = model(batch)
    assert out[properties.energy].dtype == batch[properties.edge_diff].dtype


@pytest.mark.parametrize("basis", ["bessel", "gaussian"])
def test_dpa4c_small_scripted_and_masked_outputs(basis):
    torch.manual_seed(294)
    model = DPA4C(channels=32, l_max=3, radial_modes=4, species=["Si", "O"], radial_basis=basis)
    with torch.no_grad():
        model.atomic_bias.fill_(1.5)
    scripted = torch.jit.script(model)
    frames = [
        (torch.randn(2, 3), torch.tensor([14, 8])),
        (torch.randn(2, 3), torch.tensor([8, 8])),
    ]
    physical = _data(*frames[0])
    padded = _batched_data(frames)
    # Add a masked edge on a real center too. A nonzero placeholder must
    # contribute neither invariant nor vector features.
    padded[properties.edge_idx] = torch.cat((padded[properties.edge_idx], torch.tensor([[0, 0]])))
    padded[properties.edge_diff] = torch.cat((padded[properties.edge_diff], torch.ones(1, 3)))
    padded["edge_mask"] = torch.tensor([True, True, False, False, False])
    padded["node_mask"] = torch.tensor([True, True, False, False])
    for batch in (physical, padded):
        batch[properties.edge_diff].requires_grad_()
    reference = model(physical)
    out = scripted(padded)
    for key in (
        properties.energy,
        properties.atomic_energy,
        properties.node_feat,
        properties.node_embedding,
        properties.node_vect,
    ):
        n = len(reference[key])
        torch.testing.assert_close(out[key][:n], reference[key])
        assert torch.count_nonzero(out[key][n:]) == 0
    (gradient,) = torch.autograd.grad(out[properties.energy].sum(), padded[properties.edge_diff])
    (expected,) = torch.autograd.grad(reference[properties.energy].sum(), physical[properties.edge_diff])
    torch.testing.assert_close(gradient[:2], expected)
    assert torch.count_nonzero(gradient[2:]) == 0


def test_dpa4c_calibration_and_detached_export():
    rep = _model().representation
    std = torch.ones_like(rep.calibration_inv_std)
    mean = torch.randn_like(std, requires_grad=True)
    rep.set_calibration(mean, std)
    assert not rep.calibration_mean.requires_grad
    with pytest.raises(ValueError, match="mean must be finite"):
        rep.set_calibration(mean * float("nan"), std)
    with pytest.raises(ValueError, match="std must be finite"):
        rep.set_calibration(mean, torch.zeros_like(std))
    with torch.inference_mode():
        payload = rep._materialize_native(step=0.5)
    torch.testing.assert_close(payload["calibration_mean"], mean)
    assert torch.isfinite(payload["radial_table"]).all()
    assert not payload["radial_table"].requires_grad


@pytest.mark.parametrize("profile", ["dpa4c", "dpa4c_small"])
def test_dpa4c_direct_forces_and_independent_virial(profile):
    from curator.config_utils import read_user_config

    torch.manual_seed(759)
    cfg = read_user_config(
        overrides=[
            f"model/representation={profile}",
            "model/force_output@model.output_modules.force_output=direct",
            "task/outputs=energy_force_virial",
            "data.species=[Si,O]",
        ]
    )
    model = instantiate(cfg.model).double()
    numbers = torch.tensor([8, 14, 8])
    positions = torch.tensor([[0.0, 0.0, 0.0], [1.2, 0.1, 0.0], [-0.2, 1.3, 0.4]], dtype=torch.double)
    out = model(_data(positions, numbers))
    assert out[properties.virial].shape == (1, 6)
    out[properties.forces].square().sum().backward()
    gradient = model.representation.pair_network.input.linear.weight.grad
    assert torch.isfinite(gradient).all() and gradient.abs().max() > 0

    scripted = torch.jit.script(model.eval())
    inverted = scripted(_data(-positions, numbers))
    torch.testing.assert_close(out[properties.energy], inverted[properties.energy])
    torch.testing.assert_close(out[properties.virial], inverted[properties.virial])
    torch.testing.assert_close(out[properties.forces], -inverted[properties.forces])
