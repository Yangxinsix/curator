from types import SimpleNamespace

import pytest
import torch
from torch import nn

from curator.data import properties as p
from curator.layer import GradientOutput, PairwiseDistance
from curator.layer._painn_update import PainnUpdate
from curator.model.base import NeuralNetworkPotential
from curator.model.lit_module import LitNNP
from curator.model.painn import Painn
from curator.train.model_output import ModelOutput


def painn():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(71)
        return NeuralNetworkPotential(
            Painn(num_interactions=3, num_features=12, cutoff=5.0),
            input_modules=[PairwiseDistance(compute_distance_from_R=True)],
            output_modules=[GradientOutput()],
        ).float()


def batch(positions, edges):
    return {
        p.positions: positions,
        p.edge_idx: torch.tensor(edges, dtype=torch.long).reshape(-1, 2),
        p.Z: torch.tensor([1, 6, 8]),
        p.n_atoms: torch.tensor([3]),
        p.image_idx: torch.zeros(3, dtype=torch.long),
    }


def rotation():
    # A proper rotation about an axis that is not aligned with any Cartesian axis.
    axis = torch.tensor([1.0, 2.0, -3.0])
    x, y, z = axis / torch.linalg.vector_norm(axis)
    skew = torch.tensor([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return torch.matrix_exp(0.81 * skew)


def test_painn_energy_and_forces_rotate_in_fp32():
    model = painn().eval()
    positions = torch.tensor([[0.1, 0.2, -0.3], [1.3, -0.5, 0.4], [-0.2, 0.7, 1.2]])
    edges = [(i, j) for i in range(3) for j in range(3) if i != j]
    rotate = rotation()
    original = model(batch(positions.clone(), edges))
    rotated = model(batch(positions @ rotate.T, edges))

    assert original[p.forces].abs().max() > 1.0e-5
    torch.testing.assert_close(rotated[p.energy], original[p.energy], rtol=1.0e-6, atol=1.0e-7)
    torch.testing.assert_close(
        rotated[p.forces], original[p.forces] @ rotate.T, rtol=1.0e-5, atol=2.0e-6
    )


@pytest.mark.parametrize("edges", [[], [(0, 1), (1, 0)]], ids=["empty", "mixed"])
def test_painn_force_training_at_exact_zero_vectors(edges):
    model = painn().train()
    positions = torch.tensor([[0.0, 0.0, 0.0], [1.3, -0.5, 0.4], [6.5, 0.7, 1.2]])
    isolated = slice(2, None) if edges else slice(None)
    zero_vectors = []
    hooks = [
        layer.update_V.register_forward_hook(
            lambda module, inputs, output: zero_vectors.append(output[isolated].detach())
        )
        for layer in model.representation.update_layers
    ]
    try:
        prediction = model(batch(positions, edges))
    finally:
        for hook in hooks:
            hook.remove()
    assert len(zero_vectors) == model.representation.num_interactions
    assert all(torch.count_nonzero(vectors) == 0 for vectors in zero_vectors)
    assert torch.count_nonzero(prediction[p.forces][isolated]) == 0
    assert prediction[p.forces].requires_grad

    target = prediction[p.forces].detach() + 0.1
    force_loss = nn.functional.mse_loss(prediction[p.forces], target)
    force_grads = torch.autograd.grad(force_loss, tuple(model.parameters()), allow_unused=True, retain_graph=True)
    assert any(grad is not None for grad in force_grads)
    assert all(grad is None or torch.isfinite(grad).all() for grad in force_grads)

    energy_loss = nn.functional.mse_loss(prediction[p.energy], torch.zeros_like(prediction[p.energy]))
    loss = energy_loss + force_loss
    assert torch.isfinite(loss)
    loss.backward()
    assert all(param.grad is not None and torch.isfinite(param.grad).all() for param in model.parameters())


def test_painn_zero_norm_fp16_second_derivative():
    layer = torch.jit.script(PainnUpdate(4).half())
    vector = torch.zeros(3, 12, dtype=torch.float16, requires_grad=True)
    scalar = torch.ones(3, 4, dtype=torch.float16)
    energy = layer(torch.cat([scalar, vector], dim=1))[:, :4].sum()
    forces, = torch.autograd.grad(energy, vector, create_graph=True)
    second_derivative, = torch.autograd.grad(forces.sum(), vector)

    assert forces.dtype == torch.float16
    assert torch.isfinite(forces).all()
    assert torch.isfinite(second_derivative).all()


def legacy_painn():
    model = painn()
    for layer in model.representation.update_layers:
        for update in (layer.update_U, layer.update_V):
            update.bias = nn.Parameter(torch.full((layer.num_features,), 0.2))
    return model


@pytest.mark.parametrize("full_model", [False, True], ids=["state_dict", "pickle"])
def test_load_old_painn_without_cartesian_biases(tmp_path, full_model):
    original = legacy_painn()
    checkpoint = tmp_path / "legacy.pt"
    old_state = original.state_dict()
    torch.save(original if full_model else old_state, checkpoint)
    loaded = torch.load(checkpoint, weights_only=not full_model)
    if not full_model:
        model = painn()
        model.load_state_dict(loaded, strict=True)
        assert "representation.update_layers.0.update_U.bias" in loaded
    else:
        model = loaded

    fixed_state = painn().state_dict()
    assert model.state_dict().keys() == fixed_state.keys()
    for name, tensor in model.state_dict().items():
        torch.testing.assert_close(tensor, old_state[name])


def test_painn_rejects_legacy_optimizer_resume():
    task = LitNNP(painn(), [ModelOutput(p.energy, nn.MSELoss())], torch.optim.Adam)
    task._trainer = SimpleNamespace(state=SimpleNamespace(fn="fit"))
    task.on_load_checkpoint({"state_dict": task.state_dict()})
    legacy_state = {f"model.{name}": value for name, value in legacy_painn().state_dict().items()}
    with pytest.raises(ValueError, match="model_path.mode=weights"):
        task.on_load_checkpoint({"state_dict": legacy_state})
