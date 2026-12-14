"""Auxiliary conservative supervision must not replace the direct force head."""

import pytest
import torch
from hydra.utils import instantiate

from curator.config_utils import read_user_config
from curator.data import properties as p
from curator.layer import DirectForceOutput, EnergyGradientOutput, GlobalRescaleShift
from curator.model import NeuralNetworkPotential
from curator.train import ModelOutput
from curator.train.reduction import normalized_labels


def test_direct_force_preset_trains_the_energy_derivative_and_scripts_for_evaluation():
    cfg = read_user_config(overrides=[
        "device=cpu", "task/outputs=energy_force_gradient_distill",
        "model.representation.num_features=8", "model.representation.num_interactions=1",
    ])
    model = instantiate(cfg.model)
    assert any(isinstance(module, DirectForceOutput) for module in model.output_modules)
    aux = next(instantiate(out) for out in cfg.task.outputs if out.name == "energy_gradient_distill")
    batch = {
        p.Z: torch.tensor([1, 1]), p.positions: torch.tensor([[0., 0., 0.], [.8, 0., 0.]]),
        p.edge_idx: torch.tensor([[0, 1], [1, 0]]), p.n_atoms: torch.tensor([2]),
        p.image_idx: torch.tensor([0, 0]),
    }
    pred = model(batch)
    assert p.energy_gradient_forces in pred and p.forces in pred
    gradient = torch.autograd.grad(pred[p.energy].sum(), batch[p.positions], retain_graph=True)[0]
    torch.testing.assert_close(pred[p.energy_gradient_forces], -gradient)
    loss, count = aux.calculate_loss(pred, {**batch, p.forces: torch.zeros_like(gradient)})
    assert count == 2
    loss.backward()
    assert any(param.grad is not None for param in model.representation.readout.parameters())
    assert not any(param.grad is not None for param in model.output_modules[0].parameters())
    evaluated = model.eval()(batch)
    assert p.energy_gradient_forces not in evaluated
    assert p.forces in evaluated
    disabled, count = aux.eval().calculate_loss(evaluated, batch)
    assert disabled == 0 and count == 0
    scripted = torch.jit.script(model)
    torch.testing.assert_close(scripted(batch)[p.forces], evaluated[p.forces])


def test_energy_gradient_labels_use_the_energy_scale_and_original_force_mask():
    layer = GlobalRescaleShift(heads=[
        p.HeadConfig(key=p.energy, scale_by=2.), p.HeadConfig(key=p.forces, scale_by=4.),
    ])
    NeuralNetworkPotential(torch.nn.Identity(), output_modules=[EnergyGradientOutput(), layer])
    outputs = [
        ModelOutput(p.forces, torch.nn.MSELoss()),
        ModelOutput("energy_gradient_distill", torch.nn.MSELoss(), only_train=True,
                    prediction_property=p.energy_gradient_forces, target_property=p.forces),
    ]
    batch = {p.forces: torch.full((2, 3), 8.), p.n_atoms: torch.tensor([1, 1]),
             "masks": {p.forces: torch.tensor([True, False])}}
    target = normalized_labels(batch, outputs, [layer])
    pred = {p.forces: torch.tensor([[2.] * 3, [99.] * 3]),
            p.energy_gradient_forces: torch.tensor([[4.] * 3, [99.] * 3])}
    for output in outputs:
        loss, count = output.calculate_loss(pred, target)
        assert loss == 0 and count == 3
    assert (target[p.forces] == 2).all()
    assert (batch[p.forces] == 8).all()


@pytest.mark.parametrize("preset", ["energy_force_gradient_distill", "energy_force_node_feature_distill"])
def test_torch_auxiliary_layers_are_rejected_on_jax(preset):
    from curator.backends.jax.runner import validate_config

    cfg = read_user_config(overrides=["training_backend=jax", f"task/outputs={preset}"])
    with pytest.raises(ValueError, match=r"Unsupported JAX task.outputs prediction|model.output_modules"):
        validate_config(cfg)
