"""Energy gradients must share calibration in inference and Curator's loss path."""
import copy
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from curator.data import properties as p
from curator.data.datamodule import AtomsDataModule, DataContext
from curator.data.properties import HeadConfig
from curator.layer import EnergyHessianOutput, GlobalRescaleShift, GradientOutput
from curator.layer._rescale import MultiDomainRescaleShift
from curator.model.base import NeuralNetworkPotential
from curator.model.lit_module import LitNNP
from curator.train.model_output import DistillOutput, ModelOutput
from curator.utils import load_model


class HarmonicEnergy(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.tensor(1.3, dtype=torch.float64))

    def forward(self, data):
        positions = data[p.positions]
        positions = positions + positions @ data[p.strain][0]
        data[p.energy] = (self.weight * positions.square().sum() / 2).reshape(1)
        return data


def batch():
    return {
        p.positions: torch.tensor([[0.2, 0.4, -0.1], [0.8, -0.3, 0.5]],
                                  dtype=torch.float64, requires_grad=True),
        p.strain: torch.zeros(1, 3, 3, dtype=torch.float64, requires_grad=True),
        p.cell: 3 * torch.eye(3, dtype=torch.float64).unsqueeze(0),
        p.n_atoms: torch.tensor([2]),
        p.image_idx: torch.tensor([0, 0]),
        p.Z: torch.tensor([1, 8]),
    }


def rescale(explicit_force_head=False, scale=2.5, trainable=False):
    heads = [HeadConfig(key=p.energy, scale_by=scale, shift_by=0.7,
                        atomwise_normalization=False)]
    if explicit_force_head:
        # A derived force must not acquire an independent scale or any shift.
        heads.append(HeadConfig(key=p.forces, scale_by=11.0, shift_by=7.0,
                                atomwise_normalization=False))
    return GlobalRescaleShift(heads, scale_trainable=trainable).double()


def potential(layer, scale_first):
    gradient = GradientOutput(grad_on_edge_diff=False, grad_on_positions=True,
                              model_outputs=[p.energy, p.forces, p.stress, p.virial])
    modules = [layer, gradient] if scale_first else [gradient, layer]
    return NeuralNetworkPotential(HarmonicEnergy(), output_modules=modules).double()


@pytest.mark.parametrize("scale_first", [False, True])
@pytest.mark.parametrize("explicit_force_head", [False, True])
def test_energy_force_stress_and_training_loss_agree(scale_first, explicit_force_head):
    layer = rescale(explicit_force_head)
    model = potential(layer, scale_first)
    data = batch()
    physical = model.eval()(data)
    energy_gradient = torch.autograd.grad(physical[p.energy].sum(), data[p.positions],
                                          retain_graph=True)[0]
    torch.testing.assert_close(physical[p.forces], -energy_gradient)
    torch.testing.assert_close(physical[p.forces], -2.5 * model.representation.weight * data[p.positions])
    strain_gradient = torch.autograd.grad(physical[p.energy].sum(), data[p.strain])[0]
    voigt = strain_gradient.reshape(-1, 9)[:, [0, 4, 8, 5, 2, 1]]
    torch.testing.assert_close(physical[p.stress], voigt / 27)
    torch.testing.assert_close(physical[p.virial], -voigt)

    raw = model.train()(batch())
    scaled = layer.scale(raw, force_process=True)
    unscaled = layer.unscale(physical, force_process=True)
    for key in physical:
        torch.testing.assert_close(scaled[key], physical[key])
        torch.testing.assert_close(unscaled[key], raw[key])

    # Exercise the existing Curator loss with both normalized train and val inputs.
    target = {key: value.detach().clone() for key, value in physical.items()}
    target[p.forces] += 0.1
    task = LitNNP(model, [ModelOutput(p.forces, nn.MSELoss())], torch.optim.Adam)
    normalized_target = layer.unscale(target, force_process=True)
    train_loss, _ = task.loss_fn(raw, normalized_target, "train")
    val_loss, _ = task.loss_fn(unscaled, normalized_target, "val")
    torch.testing.assert_close(train_loss["train_total_loss"], torch.tensor(0.04 ** 2, dtype=torch.float64))
    torch.testing.assert_close(train_loss["train_total_loss"], val_loss["val_total_loss"])


def test_live_scale_is_shared_and_no_parameters_are_added():
    layer = GlobalRescaleShift(scale_trainable=True, shift_trainable=True).double()
    original_keys = set(layer.state_dict())
    model = potential(layer, scale_first=False).eval()
    layer.setup_from_context(DataContext(head_scale_shift={p.energy: {"std": 2.5, "mean": 0.7}}))
    assert layer.scales[0].scale.item() == 2.5
    assert layer.shifts[0].shift.item() == pytest.approx(0.7)
    with torch.no_grad():
        layer.scales[0].scale.fill_(3.0)
    data = batch()
    force = model(data)[p.forces]
    torch.testing.assert_close(force, -3.0 * model.representation.weight * data[p.positions])
    grad = torch.autograd.grad(force.sum(), layer.scales[0].scale)[0]
    torch.testing.assert_close(grad, (-model.representation.weight * data[p.positions].sum()).reshape(1))
    assert set(layer.state_dict()) == original_keys


def test_independent_force_head_keeps_its_own_scaling():
    layer = rescale(explicit_force_head=True)
    NeuralNetworkPotential(nn.Identity(), output_modules=[layer], model_outputs=[p.forces])
    data = {p.forces: torch.ones(2, 3, dtype=torch.float64)}
    scaled = layer.eval()(data)
    torch.testing.assert_close(scaled[p.forces], data[p.forces] * 11 + 7)
    torch.testing.assert_close(layer.unscale(scaled, force_process=True)[p.forces], data[p.forces])


def test_separate_force_rescale_cannot_rescale_energy_gradients_twice():
    energy_scale = rescale()
    model = potential(energy_scale, scale_first=True)
    model.output_modules.append(GlobalRescaleShift([
        HeadConfig(key=p.forces, scale_by=11.0, shift_by=7.0, atomwise_normalization=False)
    ]).double())
    data = batch()
    physical = model.eval()(data)
    gradient = torch.autograd.grad(physical[p.energy].sum(), data[p.positions])[0]
    torch.testing.assert_close(physical[p.forces], -gradient)


@pytest.mark.parametrize("scale_first", [False, True])
@pytest.mark.parametrize("domain,scale", [(0, 2.5), (1, 4.0)])
def test_domain_specific_energy_scale_is_inherited(scale_first, domain, scale):
    layer = MultiDomainRescaleShift(["energy"])
    layer.domain_modules = nn.ModuleDict({"0": rescale(), "1": rescale(scale=4.0)})
    model = potential(layer, scale_first)
    data = batch()
    data[p.domain] = torch.tensor([domain])
    physical = model.eval()(data)
    torch.testing.assert_close(physical[p.forces], -scale * model.representation.weight * data[p.positions])
    physical[p.domain] = data[p.domain]
    raw = layer.unscale(physical, force_process=True)
    torch.testing.assert_close(raw[p.forces], -model.representation.weight * data[p.positions])


def test_datamodule_initialization_keeps_derivative_binding():
    layer = MultiDomainRescaleShift(["energy"])
    model = potential(layer, scale_first=False)
    dm = SimpleNamespace(rescale_shift_heads=[], build_context=lambda heads: DataContext(
        head_scale_shift={p.energy: {"std": 4.0, "mean": 0.0}}))
    model.initialize_modules(dm)
    data = batch()
    physical = model.eval()(data)
    torch.testing.assert_close(physical[p.forces], -4.0 * model.representation.weight * data[p.positions])


@pytest.mark.parametrize("scale_first", [False, True])
def test_old_pickled_model_is_rebound_without_changing_weights(tmp_path, scale_first):
    layer = rescale(trainable=True)
    model = potential(layer, scale_first).eval()
    state = {key: value.clone() for key, value in model.state_dict().items()}
    del model.energy_derivative_scaling_version
    del layer.energy_derivatives
    del layer._derivatives_before_scale
    path = tmp_path / "old.model"
    torch.save(model, path)
    with pytest.warns(UserWarning, match="unversioned potential"):
        restored = load_model(path, device="cpu", load_weights_only=False)
    assert restored.energy_derivative_scaling_version == 1
    assert set(restored.state_dict()) == set(state)
    for key, value in restored.state_dict().items():
        torch.testing.assert_close(value, state[key], rtol=0, atol=0)
    data = batch()
    physical = restored(data)
    torch.testing.assert_close(physical[p.forces], -2.5 * restored.representation.weight * data[p.positions])
    restored.set_energy_derivative_scaling(0)
    legacy = restored(batch())
    torch.testing.assert_close(legacy[p.energy], physical[p.energy])
    torch.testing.assert_close(legacy[p.forces], physical[p.forces] if scale_first else physical[p.forces] / 2.5)
    restored.set_energy_derivative_scaling(1)
    torch.testing.assert_close(restored(batch())[p.forces], physical[p.forces])


def test_per_species_energy_scale_cannot_silently_normalize_force_labels():
    layer = rescale()
    layer.atomic_scales[0].load_values({1: 2.0, 8: 3.0})
    potential(layer, scale_first=True)
    with pytest.raises(ValueError, match="per-species energy scales"):
        layer.unscale({p.forces: torch.ones(2, 3)}, force_process=True)


def test_new_gradient_outputs_are_bound_through_existing_callback():
    layer = rescale()
    gradient = GradientOutput(model_outputs=[p.forces])
    NeuralNetworkPotential(HarmonicEnergy(), output_modules=[gradient, layer])
    gradient.update_model_outputs([p.stress, p.edge_forces])
    assert set(layer.energy_derivatives) == {p.forces, p.stress, p.virial, p.edge_forces}


@pytest.mark.parametrize("operation", ["append", "extend", "insert"])
def test_adding_gradient_and_swapping_order_refreshes_shared_scale(operation):
    layer = rescale()
    model = NeuralNetworkPotential(HarmonicEnergy(), output_modules=[layer], model_outputs=[p.energy])
    gradient = GradientOutput(grad_on_edge_diff=False, grad_on_positions=True, model_outputs=[p.forces])
    if operation == "extend":
        model.output_modules.extend([gradient])
    elif operation == "insert":
        model.output_modules.insert(0, gradient)
    else:
        model.output_modules.append(gradient)
    for _ in range(2):
        data = batch()
        physical = model.eval()(data)
        torch.testing.assert_close(physical[p.forces], -2.5 * model.representation.weight * data[p.positions])
        model.output_modules[0], model.output_modules[1] = model.output_modules[1], model.output_modules[0]


@pytest.mark.parametrize("scale_forces", [True, False])
def test_scale_statistic_does_not_change_derivative_units(scale_forces):
    dm = AtomsDataModule(batch_size=2, species=["H"], avg_num_neighbors=1.0,
                         atomic_energies=None, scale_forces=scale_forces)
    dm._train_dataset = [
        {p.n_atoms: torch.tensor([1]), p.energy: torch.tensor([energy]),
         p.forces: torch.full((1, 3), 3.0)}
        for energy in (1.0, 3.0)
    ]
    layer = GlobalRescaleShift()
    model = potential(layer, scale_first=False)
    model.initialize_modules(dm)
    expected = 3.0 if scale_forces else 2.0 ** 0.5
    assert layer.scales[0].scale.item() == pytest.approx(expected)
    data = batch()
    physical = model.eval()(data)
    torch.testing.assert_close(physical[p.forces], -expected * model.representation.weight * data[p.positions])
    raw = layer.unscale({p.forces: physical[p.forces]}, force_process=True)
    torch.testing.assert_close(raw[p.forces], model.train()(batch())[p.forces])


def test_deepcopy_of_callback_modules_for_domain_conversion():
    model = potential(rescale(), scale_first=False)
    gradient = copy.deepcopy(model.output_modules[0])
    modules = copy.deepcopy(model.output_modules)
    assert gradient.model_outputs == modules[0].model_outputs
    assert modules[1].energy_derivatives == model.output_modules[1].energy_derivatives


@pytest.mark.parametrize("scale_index", [0, 1, 2])
@pytest.mark.parametrize("key", [p.energy_hessian, p.energy_hessian_sampled, p.energy_hessian_projected])
def test_hessian_inherits_energy_scale_once(scale_index, key):
    layer = rescale()
    gradient = GradientOutput(grad_on_edge_diff=False, grad_on_positions=True)
    hessian = EnergyHessianOutput(model_outputs=[key], num_samples=2, num_probes=1, vectorize=False)
    modules = [gradient, hessian]
    modules.insert(scale_index, layer)
    model = NeuralNetworkPotential(HarmonicEnergy(), output_modules=modules).double()
    data = batch()
    data[p.energy_hessian_probe_vectors] = torch.ones((1, 2, 3), dtype=torch.float64)
    physical = model.eval()(data)
    raw = layer.unscale(physical, force_process=True)
    torch.testing.assert_close(layer.scale(raw, force_process=True)[key], physical[key])
    for result, factor in [(physical, 2.5), (raw, 1.0)]:
        value = result[key]
        if key == p.energy_hessian_sampled:
            value = value[0].flatten(1).norm(dim=1)
        elif key == p.energy_hessian:
            value = value.reshape(6, 6).diag()
        torch.testing.assert_close(value, torch.ones_like(value) * model.representation.weight * factor)


@pytest.mark.parametrize("physical_loss", [False, True])
def test_fine_tuning_restores_normalized_forward_and_force_loss(physical_loss):
    layer = rescale(explicit_force_head=True)
    model = potential(layer, scale_first=False).eval()
    model._initialized = True
    task = LitNNP(model, [ModelOutput(p.forces, nn.MSELoss())], torch.optim.Adam,
                  normalize_domain_loss=physical_loss)
    data = batch()
    data[p.forces] = model(data)[p.forces].detach() + 0.1
    task.trainer = SimpleNamespace(datamodule=None)
    task.setup("fit")
    loss, _, _ = task._train_step_single(data)
    expected = 0.1 ** 2 if physical_loss else (0.1 / 2.5) ** 2
    assert loss["train_total_loss"].item() == pytest.approx(expected)
    loss["train_total_loss"].backward()
    assert model.representation.weight.grad.abs().item() > 0.0


@pytest.mark.parametrize("online", [True, False])
def test_distill_uses_student_scale_for_loss_and_physical_forces_for_metrics(online):
    student_layer = rescale(scale=5.0)
    student = potential(student_layer, scale_first=False).train()
    teacher_layer = rescale(scale=2.0)
    teacher = potential(teacher_layer, scale_first=True).eval()
    with torch.no_grad():
        teacher.representation.weight.mul_(2.5)
    output = DistillOutput("force_distill", "teacher.model" if online else None,
                           student_property=p.forces, teacher_property="teacher_forces")
    output.bind_rescale_layers([student_layer])
    data = batch()
    physical = teacher(data)[p.forces].detach()
    if online:
        output._teacher_state["model"] = teacher
    else:
        data["teacher_forces"] = physical
    raw = student(data)
    loss, _ = output.calculate_loss(raw, data)
    torch.testing.assert_close(loss, torch.zeros_like(loss))
    _, metric_target = output._resolve_inputs(student_layer.scale(raw, force_process=True), data)
    torch.testing.assert_close(metric_target[p.forces], physical)


def test_removing_gradient_restores_independent_force_scaling():
    layer = rescale(explicit_force_head=True)
    model = potential(layer, scale_first=False)
    del model.output_modules[0]
    assert not layer.energy_derivatives
    f = torch.ones((2, 3), dtype=torch.float64)
    torch.testing.assert_close(layer.eval()({p.forces: f})[p.forces], f * 11 + 7)


def test_evaluation_loss_with_separate_force_head(monkeypatch):
    model = potential(rescale(), scale_first=False)
    model.output_modules.append(GlobalRescaleShift([
        HeadConfig(key=p.forces, scale_by=11.0, shift_by=7.0)
    ]).double())
    task = LitNNP(model, [ModelOutput(p.forces, nn.MSELoss())], torch.optim.Adam).eval()
    task.trainer = SimpleNamespace(datamodule=None, log_every_n_steps=10)
    monkeypatch.setattr(task, "log", lambda *args, **kwargs: None)
    monkeypatch.setattr(task, "log_dict", lambda *args, **kwargs: None)
    task.setup("test")
    data = batch()
    data[p.forces] = model(data)[p.forces].detach() + 0.1
    assert task.test_step(data, 1).item() == pytest.approx((0.1 / 2.5) ** 2)
