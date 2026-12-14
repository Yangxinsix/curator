import torch

from curator.data import properties
from curator.data.properties import HeadConfig
from curator.layer import (
    DirectForceOutput,
    EnergyHessianOutput,
    GlobalRescaleShift,
    GradientOutput,
)
from curator.model import NeuralNetworkPotential, Painn
from curator.model.conversion import transform_model_to_direct_force


class _Marker(torch.nn.Module):
    def forward(self, data):
        return data


def _energy_rescale():
    return GlobalRescaleShift(
        heads=[
            HeadConfig(
                key=properties.energy,
                scale_by=3.0,
                shift_by=7.0,
            )
        ]
    )


def test_nnp_preserves_configured_output_module_order():
    modules = [
        _energy_rescale(),
        GradientOutput(grad_on_edge_diff=False, grad_on_positions=True),
        EnergyHessianOutput(),
        _Marker(),
    ]

    model = NeuralNetworkPotential(
        representation=Painn(1, 8, 5.0),
        output_modules=modules,
    )

    assert list(model.output_modules) == modules


def test_direct_transform_replaces_gradient_without_changing_rescale_or_order():
    source_rescale = _energy_rescale()
    source = NeuralNetworkPotential(
        representation=Painn(1, 8, 5.0),
        output_modules=[
            _Marker(),
            source_rescale,
            GradientOutput(grad_on_edge_diff=False, grad_on_positions=True),
            EnergyHessianOutput(),
            _Marker(),
        ],
    )
    source._initialized = True
    expected_rescale_state = {
        key: value.detach().clone() for key, value in source_rescale.state_dict().items()
    }

    transformed = transform_model_to_direct_force(source)

    assert [type(module) for module in transformed.output_modules] == [
        _Marker,
        GlobalRescaleShift,
        DirectForceOutput,
        EnergyHessianOutput,
        _Marker,
    ]
    transformed_rescale = transformed.output_modules[1]
    assert transformed_rescale is not source_rescale
    assert [head.key for head in transformed_rescale.heads] == [properties.energy]
    assert transformed_rescale.state_dict().keys() == expected_rescale_state.keys()
    for key, value in expected_rescale_state.items():
        torch.testing.assert_close(transformed_rescale.state_dict()[key], value)
    assert transformed._initialized is True


def test_clone_rebinds_direct_head_and_preserves_compatible_weights():
    source = NeuralNetworkPotential(
        representation=Painn(1, 8, 5.0),
        output_modules=[DirectForceOutput()],
    )
    source_head = source.output_modules[0].head
    with torch.no_grad():
        for parameter in source_head.parameters():
            parameter.fill_(0.125)

    cloned = source.clone_with_representation(Painn(1, 8, 5.0))
    cloned_output = cloned.output_modules[0]

    assert isinstance(cloned_output, DirectForceOutput)
    assert cloned_output.is_bound
    assert cloned_output.head is not source_head
    for key, value in source_head.state_dict().items():
        torch.testing.assert_close(cloned_output.head.state_dict()[key], value)


def test_direct_jacobian_scales_with_the_force_head_in_both_output_orders():
    from curator.layer import PairwiseDistance

    torch.manual_seed(5)
    key = properties.energy_hessian_projected
    probes = torch.randn(2, 2, 3, dtype=torch.float64)
    for scale_last in (True, False):
        rescale = GlobalRescaleShift(heads=[
            HeadConfig(key=properties.energy, scale_by=3.0),
            HeadConfig(key=properties.forces, scale_by=11.0, reduction=None),
        ])
        hessian = EnergyHessianOutput(num_probes=2, vectorize=False, model_outputs=[key])
        modules = [hessian, rescale] if scale_last else [rescale, hessian]
        model = NeuralNetworkPotential(
            Painn(1, 8, 5.0), input_modules=[PairwiseDistance()],
            output_modules=[DirectForceOutput(), *modules],
        ).double()
        data = {
            properties.positions: torch.tensor([[0.0, 0.0, 0.0], [1.0, 0.1, 0.2]], dtype=torch.float64),
            properties.edge_idx: torch.tensor([[0, 1], [1, 0]]),
            properties.Z: torch.tensor([1, 6]),
            properties.n_atoms: torch.tensor([2]),
            properties.image_idx: torch.tensor([0, 0]),
            properties.energy_hessian_probe_vectors: probes,
        }
        assert rescale.force_derivatives == [key]
        assert not rescale.energy_derivatives
        assert model.input_modules[0].compute_forces
        assert model.input_modules[0].compute_distance_from_R
        raw = model.train()(data)
        physical = model.eval()(data)
        assert raw[key].abs().max() > 1e-9
        torch.testing.assert_close(physical[key], raw[key] * 11.)
        torch.testing.assert_close(physical[properties.forces], raw[properties.forces] * 11.)
        torch.testing.assert_close(rescale.scale(raw, force_process=True)[key], physical[key])
        torch.testing.assert_close(rescale.unscale(physical, force_process=True)[key], raw[key])
