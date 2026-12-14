"""Native readout Jacobians and forward/backward factor alignment."""
import pytest
import torch
from torch import nn

from curator.data import properties
from curator.layer.feature.atomic_readout import atomic_readout_factors
from curator.layer.feature.extractor import FeatureExtractor
from curator.layer.feature.readout import parameter_gradient_factors, readout_parameter_layout
from curator.layer.wrappers.scalar import build_scalar_linear


@pytest.mark.parametrize("bias", [False, True])
def test_torch_linear_factors_equal_native_parameter_derivatives(bias):
    layer = nn.Linear(4, 3, bias=bias).double()
    x = torch.tensor([[0.2, -0.4, 1.1, 0.7], [0.9, 0.3, -0.2, 0.5]], dtype=torch.float64)
    output = layer(x)
    atomic_energy = output.sin().sum(dim=1)
    adjoint = torch.autograd.grad(atomic_energy.sum(), output, retain_graph=True)[0]
    captured = torch.cat((x, torch.ones_like(x[:, :1])), dim=1)
    layout = readout_parameter_layout(layer)
    (a, b), = parameter_gradient_factors([captured], [adjoint], [layout])
    factors = torch.einsum("ni,nj->nij", a, b).flatten(1)
    for atom in range(len(x)):
        native = torch.autograd.grad(atomic_energy[atom], tuple(layer.parameters()), retain_graph=True)
        expected = native[0].T.flatten()
        if bias:
            expected = torch.cat((expected, native[1]))
        torch.testing.assert_close(factors[atom], expected, rtol=1e-14, atol=1e-14)
    assert factors.shape[1] == sum(p.numel() for p in layer.parameters())


def test_scalar_e3nn_factors_remove_virtual_bias_and_apply_path_coefficient():
    o3 = pytest.importorskip("e3nn.o3")
    layer = o3.Linear("4x0e", "3x0e", biases=False).double()
    x = torch.tensor([[0.2, -0.4, 1.1, 0.7], [0.9, 0.3, -0.2, 0.5]], dtype=torch.float64)
    output = layer(x)
    atomic_energy = output.square().sum(dim=1)
    adjoint = torch.autograd.grad(atomic_energy.sum(), output, retain_graph=True)[0]
    captured = torch.cat((x, torch.ones_like(x[:, :1])), dim=1)
    layout = readout_parameter_layout(layer)
    assert layout["has_bias"] is False
    assert layout["weight_scale"] == layer.instructions[0].path_weight
    (a, b), = parameter_gradient_factors([captured], [adjoint], [layout])
    factors = torch.einsum("ni,nj->nij", a, b).flatten(1)
    for atom in range(len(x)):
        native, = torch.autograd.grad(atomic_energy[atom], layer.weight, retain_graph=True)
        torch.testing.assert_close(factors[atom], native, rtol=1e-14, atol=1e-14)
    assert factors.shape[1] == 12


def test_extractor_aligns_independent_backwards_with_actual_forward_execution():
    class Branches(nn.Module):
        def __init__(self):
            super().__init__()
            self.readout = nn.ModuleDict({"first": nn.Linear(2, 2), "second": nn.Linear(2, 2)})

    model = Branches().double()
    extractor = FeatureExtractor(model)
    x = torch.tensor([[0.2, 0.7], [-0.5, 1.2]], dtype=torch.float64)
    second = model.readout["second"](2 * x)
    first = model.readout["first"](x)
    # Backward visits second then first, deliberately not reverse-forward order.
    second.square().sum().backward()
    first.sin().sum().backward()
    data = extractor({})
    assert [layout["module_name"] for layout in data["readout_layouts"]] == ["second", "first"]
    torch.testing.assert_close(data[properties.feature][0][:, :-1], 2 * x)
    torch.testing.assert_close(data[properties.gradient][0], 2 * second)
    torch.testing.assert_close(data[properties.gradient][1], first.cos())
    assert extractor._features == []
    assert extractor._readout_layouts == []
    extractor.unhook()


def test_unsupported_equivariant_layout_does_not_break_feature_extraction():
    o3 = pytest.importorskip("e3nn.o3")
    model = nn.Module()
    model.readout = o3.Linear("1x1o", "1x1o")
    extractor = FeatureExtractor(model)
    output = model.readout(torch.ones(2, 3))
    output.sum().backward()
    data = extractor({})
    assert data[properties.feature][0].shape == (2, 4)
    assert data[properties.gradient][0].shape == (2, 3)
    assert not data["readout_layouts"][0]["supported"]
    with pytest.raises(ValueError, match="Unsupported readout parameter layout"):
        parameter_gradient_factors(data[properties.feature], data[properties.gradient], data["readout_layouts"])
    extractor.unhook()


def test_reused_readout_parameters_are_rejected_only_by_joint_conversion():
    model = nn.Module()
    model.readout = nn.Linear(2, 1)
    extractor = FeatureExtractor(model)
    output = model.readout(torch.ones(2, 2)) + model.readout(torch.zeros(2, 2))
    output.sum().backward()
    data = extractor({})
    assert len(data[properties.feature]) == len(data[properties.gradient]) == 2
    with pytest.raises(ValueError, match="Repeated/shared readout parameters"):
        parameter_gradient_factors(data[properties.feature], data[properties.gradient], data["readout_layouts"])
    extractor.unhook()


def test_joint_conversion_rejects_missing_or_misaligned_factors():
    layout = readout_parameter_layout(nn.Linear(2, 1))
    a, b = torch.ones(3, 3), torch.ones(3, 1)
    with pytest.raises(ValueError, match="requires readout_layouts"):
        parameter_gradient_factors([a], [b], None)
    with pytest.raises(ValueError, match="same nonzero length"):
        parameter_gradient_factors([a], [], [layout])
    with pytest.raises(ValueError, match="widths"):
        parameter_gradient_factors([a[:, :2]], [b], [layout])
    with pytest.raises(ValueError, match="atom population"):
        parameter_gradient_factors([a], [b[:2]], [layout])
    with pytest.raises(ValueError, match="constant bias"):
        parameter_gradient_factors([torch.zeros_like(a)], [b], [layout])


@pytest.mark.parametrize("bias", [False, True])
def test_curator_scalar_linear_includes_weight_and_output_scales(bias):
    model = nn.Module()
    model.readout = build_scalar_linear(
        4, 3, bias=bias, weight_multiplier=1.5, weight_divisor=2.5,
        output_multiplier=3.0,
    ).double()
    extractor = FeatureExtractor(model)
    inputs = torch.randn(5, 4, dtype=torch.float64)
    energy = model.readout(inputs).sin().sum()
    native = torch.autograd.grad(energy, tuple(model.parameters()))
    captured = extractor({})
    extractor.detach()
    (a, b), = parameter_gradient_factors(
        captured[properties.feature], captured[properties.gradient],
        captured["readout_layouts"],
    )
    expected = torch.cat([item.flatten() for item in native])
    torch.testing.assert_close((a.T @ b).flatten(), expected)


def test_default_painn_joint_sketch_runs_on_ase_trajectory(tmp_path):
    from ase import Atoms
    from ase.io import write
    from curator.layer import GradientOutput, PairwiseDistance
    from curator.model.base import NeuralNetworkPotential
    from curator.model.painn import Painn
    from curator.select import GeneralActiveLearning

    model = NeuralNetworkPotential(
        representation=Painn(num_interactions=1, num_features=8, cutoff=3.0),
        input_modules=[PairwiseDistance()],
        output_modules=[GradientOutput()],
    ).eval()
    trajectory = tmp_path / "sample.traj"
    write(trajectory, [Atoms("H2", positions=[[0, 0, 0], [r, 0, 0]]) for r in (0.8, 1.1, 1.5)])
    selector = GeneralActiveLearning(
        [model], selection="max_dist_greedy", selection_feature="fg-sketch",
        feature_specs=[{"preset": "fg-sketch", "seed": 5}], device="cpu", batch_size=2,
    )
    assert selector.selection_feature == "fg-readout-sketch-v1"
    indices = selector.select(trajectory, select_batch_size=2)
    assert len(set(indices)) == 2
    assert selector.select(trajectory, select_batch_size=2) == indices


def test_feature_store_detects_projection_seed_change(tmp_path):
    from curator.layer.feature.statistics import FeatureStatistics
    from curator.layer.feature.store import H5Feature

    model = nn.Module()
    model.readout = nn.Linear(1, 1)
    store = H5Feature(tmp_path / "features.h5", num_models=1)

    def check(seed):
        stats = FeatureStatistics(
            [model], [], kernels=[{"preset": "fg-rff", "seed": seed}], device="cpu", store=store,
        )
        stats._compute_store(*stats._resolve_calculators())

    check(12)
    with pytest.raises(ValueError, match="mapping identities"):
        check(13)


class _TensorReadout(nn.Module):
    def __init__(self, head):
        super().__init__()
        self.readout = head

    def forward(self, data):
        return self.readout(data[properties.node_feat])


def _check_jacobian(pairs, head, inputs):
    assert all(t.dtype == torch.float64 and not t.requires_grad for pair in pairs for t in pair)
    actual = torch.cat([(a[:, :, None] * b[:, None, :]).flatten(1) for a, b in pairs], dim=1)
    # Torch stores weight as (out, in), unlike Curator and scalar e3nn.
    transpose = {id(module.weight) for module in head.modules() if isinstance(module, nn.Linear)}
    expected = []
    for row in inputs:
        grads = torch.autograd.grad(head(row[None]).sum(), tuple(head.parameters()))
        expected.append(torch.cat([
            (g.T if id(p) in transpose else g).flatten() for p, g in zip(head.parameters(), grads)
        ]))
    expected = torch.stack(expected)
    torch.testing.assert_close(actual, expected, rtol=1e-13, atol=1e-13)
    gram = sum((a @ a.T) * (b @ b.T) for a, b in pairs)
    torch.testing.assert_close(gram, expected @ expected.T, rtol=1e-13, atol=1e-13)


@pytest.mark.parametrize("bias", [True, False])
@pytest.mark.parametrize("activation", [None, torch.nn.functional.silu])
def test_atomic_factors_match_scaled_native_and_torch_layers(bias, activation):
    head = nn.Sequential(
        build_scalar_linear(2, 3, bias=bias, activation=activation,
                            weight_multiplier=2.1, weight_divisor=3.2, output_multiplier=-1.7),
        nn.Tanh(), nn.Linear(3, 2, bias=not bias),
        build_scalar_linear(2, 1, weight_multiplier=1.8, weight_divisor=0.4, output_multiplier=0.8),
    )
    model = _TensorReadout(head).double().eval()
    x = torch.tensor([[0.9, -0.4], [-0.1, 1.3], [0.7, 0.3]], dtype=torch.float64)
    model.requires_grad_(False)
    with torch.no_grad():
        pairs = atomic_readout_factors(model, {properties.node_feat: x})
    assert len(pairs) == 3
    assert all(not p.requires_grad and p.grad is None for p in model.parameters())
    assert not x.requires_grad
    _check_jacobian(pairs, head.requires_grad_(True), x)


def test_atomic_factors_use_unscaled_painn_head_for_variable_size_frames():
    from curator.layer import GradientOutput, PairwiseDistance
    from curator.model.base import NeuralNetworkPotential
    from curator.model.painn import Painn

    graph = {
        properties.n_atoms: torch.tensor([2, 3]),
        properties.Z: torch.tensor([1, 6, 8, 1, 1]),
        properties.image_idx: torch.tensor([0, 0, 1, 1, 1]),
        properties.edge_idx: torch.tensor([[0, 1], [1, 0], [2, 3], [3, 2], [2, 4], [4, 2]]),
        properties.edge_diff: torch.tensor([
            [1., 0., 0.], [-1., 0., 0.], [0., 1., 0.], [0., -1., 0.], [0., 0., 2.], [0., 0., -2.],
        ], dtype=torch.float64),
    }
    model = NeuralNetworkPotential(
        Painn(num_interactions=2, num_features=5, cutoff=5.0),
        input_modules=[PairwiseDistance()], output_modules=[GradientOutput()],
    ).double().eval()
    head = model.representation.readout.readout_mlp
    for layer in head:
        layer.linear.weight_multiplier = 2.3
        layer.linear.weight_divisor = 3.7
        layer.linear.output_multiplier = -0.8

    # Refactored extractors and atomic factors share the same scalar hooks.
    extractor = FeatureExtractor(model)
    assert len(extractor.hooks) == 2 * len(head)
    extractor.detach()
    marker = torch.ones_like(head[0].linear.weight)
    head[0].linear.weight.grad = marker.clone()
    with torch.inference_mode():
        inference_graph = {k: v.clone() for k, v in graph.items()}
        pairs = atomic_readout_factors(model, inference_graph)
    assert not inference_graph[properties.edge_diff].requires_grad
    assert not graph[properties.edge_diff].requires_grad
    assert properties.node_feat not in graph
    torch.testing.assert_close(head[0].linear.weight.grad, marker)
    with torch.no_grad():
        batch = model.input_modules[0]({k: v.clone() for k, v in graph.items()})
        x = model.representation(batch)[properties.node_feat]
    _check_jacobian(pairs, head, x)


def test_atomic_factors_reject_unknown_parameters_and_remove_temporary_hooks():
    model = _TensorReadout(nn.Sequential(nn.Linear(3, 2), nn.PReLU(), nn.Linear(2, 1))).double().eval()
    graph = {properties.node_feat: torch.ones(3, 3, dtype=torch.float64)}
    with pytest.raises(ValueError, match="Unsupported readout parameters"):
        atomic_readout_factors(model, graph)
    model.readout = nn.Linear(3, 2).double()
    with pytest.raises(ValueError, match="one scalar"):
        atomic_readout_factors(model.eval(), graph)
    assert all(not m._forward_pre_hooks and not m._forward_hooks for m in model.modules())
    with pytest.raises(ValueError, match="FP64"):
        atomic_readout_factors(model.float(), graph)
    with pytest.raises(ValueError, match="eval"):
        atomic_readout_factors(model.train(), graph)


def test_atomic_readout_routes_one_domain_without_modifying_the_graph():
    from curator.layer._atomwise_nn import MultiDomainAtomwiseNN

    class Domains(nn.Module):
        def __init__(self):
            super().__init__()
            self.readout = MultiDomainAtomwiseNN(domains=[0, 1], in_features=2)

        def forward(self, data):
            return self.readout(data)

    model = Domains().double().eval()
    x = torch.tensor([[0.1, 1.2], [0.9, -1.7], [0.4, 0.6]], dtype=torch.float64)
    graph = {properties.node_feat: x, properties.n_atoms: torch.tensor([2, 1]),
             properties.image_idx: torch.tensor([0, 0, 1])}
    with pytest.raises(ValueError, match="target_domain"):
        atomic_readout_factors(model, graph)
    pairs = atomic_readout_factors(model, graph, target_domain=1)
    assert properties.domain not in graph
    _check_jacobian(pairs, model.readout.domain_modules["1"].readout_mlp, x)
    graph[properties.domain_atom] = torch.tensor([0, 0, 1])
    with pytest.raises(ValueError, match="target_domain"):
        atomic_readout_factors(model, graph, target_domain="1")


def test_atomic_factors_support_scalar_e3nn_readout():
    o3 = pytest.importorskip("e3nn.o3")
    head = nn.Sequential(o3.Linear("3x0e", "2x0e"), nn.SiLU(), o3.Linear("2x0e", "1x0e"))
    model = _TensorReadout(head).double().eval()
    x = torch.tensor([[0.1, 0.4, 1.2], [0.9, 0.4, -1.7]], dtype=torch.float64)
    pairs = atomic_readout_factors(model, {properties.node_feat: x})
    _check_jacobian(pairs, head, x)


def test_atomic_readout_uses_adapter_aliases_and_rejects_edge_rows():
    from curator.model.adapter.utils import build_representation
    from curator.model.utils import bind_target_layer_aliases

    class Adapter(nn.Module):
        def __init__(self):
            super().__init__()
            self.representation = build_representation(cutoff=4.0)
            layers = nn.ModuleList([nn.Linear(2, 1), nn.Linear(2, 1)])
            bind_target_layer_aliases(self, "readouts", layers)

        def forward(self, data):
            return sum(layer(data[properties.node_feat]) for layer in self.readouts)

    model = Adapter().double().eval()
    x = torch.tensor([[1.0, 2.0], [0.5, -1.5]], dtype=torch.float64)
    graph = {properties.node_feat: x, properties.n_atoms: torch.tensor([2])}
    pairs = atomic_readout_factors(model, graph)
    _check_jacobian(pairs, model.readouts[-1], x)
    bind_target_layer_aliases(model, "edge_readout", model.readouts[-1])
    with pytest.raises(ValueError, match="atomwise head"):
        atomic_readout_factors(model, graph)


def test_q5_requires_an_accessible_head_for_calculator_adapters():
    from curator.model.adapter import ASECalculatorAdapter
    from curator.select import GeneralActiveLearning

    model = ASECalculatorAdapter(calculator=None, cutoff=4.0).eval()
    selector = GeneralActiveLearning(
        [model], selection="fps", feature_specs=[{"preset": "fg-q5-nystrom"}],
    )
    assert str(selector.device) == "cpu"
    with pytest.raises(ValueError, match="hookable readout"):
        atomic_readout_factors(model, {})
