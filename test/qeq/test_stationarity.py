"""Physical charge corrections and charge-stationarity supervision."""

import pytest
import torch
from hydra.utils import instantiate
from torch import nn

from curator.config_utils import read_user_config
from curator.data import NativeNeighborList, collate_atoms_data, micro_pad, properties
from curator.layer import AtomwiseNN, ChargeEquilibration, EwaldSummation
from curator.utils import scatter_add


class FixedReadout(AtomwiseNN):
    def __init__(self, values):
        nn.Module.__init__(self)
        self.register_buffer("values", torch.as_tensor(values))

    def _compute(self, features):
        return self.values[: features.shape[0]].unsqueeze(-1)


class QuadraticEwald(EwaldSummation):
    """Small analytic Ewald stand-in: 1/2 sum_i (1 + x_i^2) q_i^2."""

    def forward(self, data, ewald_kernel=None):
        del ewald_kernel
        charge = data[properties.atomic_charge]
        x = data[properties.positions][:, 0]
        atomic_energy = 0.5 * (1.0 + x.square()) * charge.square()
        return scatter_add(atomic_energy, data[properties.image_idx], dim=0)


def test_charge_equilibration_outputs_physical_terms_without_composing_totals():
    positions = torch.tensor(
        [[0.2, 0.0, 0.0], [0.7, 0.0, 0.0], [-0.3, 0.0, 0.0]],
        requires_grad=True,
    )
    base_charge = torch.tensor([0.1, -0.2, 0.4], requires_grad=True)
    raw_charge = base_charge + 0.1 * positions[:, 0]
    chi = torch.tensor([0.3, 0.2, 0.1])
    hardness = torch.tensor([1.0, 2.0, 4.0])
    raw_chi = chi.sqrt()
    raw_hardness = (0.5 * hardness).sqrt()
    image_idx = torch.zeros(3, dtype=torch.long)

    module = ChargeEquilibration(
        num_features=2,
        electronegativity_mlp=FixedReadout(raw_chi),
        hardness_mlp=FixedReadout(raw_hardness),
        ewald=QuadraticEwald(),
        min_hardness=0.0,
        stationarity=True,
    )
    data = {
        properties.positions: positions,
        properties.node_embedding: torch.zeros(3, 2),
        properties.atomic_charge: raw_charge,
        properties.total_charge: torch.tensor([1.0]),
        properties.image_idx: image_idx,
        properties.n_atoms: torch.tensor([3]),
        properties.energy: torch.zeros(1),
        properties.forces: torch.zeros_like(positions),
    }

    output = module(data, training=True)
    charge = output[properties.atomic_charge]

    inverse_hardness = hardness.reciprocal()
    weights = inverse_hardness / inverse_hardness.sum()
    expected_charge = raw_charge + weights * (1.0 - raw_charge.sum())
    assert torch.allclose(charge, expected_charge)

    ewald_curvature = 1.0 + positions[:, 0].square()
    chemical_potential = chi + hardness * charge + ewald_curvature * charge
    expected_residual = chemical_potential - chemical_potential.mean()
    assert torch.allclose(
        output[properties.chemical_potential_residual],
        expected_residual,
    )
    assert torch.allclose(
        output[properties.chemical_potential_residual].sum(),
        torch.zeros(()),
        atol=1.0e-6,
    )

    expected_ewald_force_x = -positions[:, 0] * charge.detach().square()
    assert torch.allclose(
        output[properties.ewald_forces][:, 0],
        expected_ewald_force_x,
    )
    assert torch.equal(output[properties.energy], data[properties.energy])
    assert torch.equal(output[properties.forces], data[properties.forces])
    assert torch.allclose(
        output[properties.qeq_energy],
        output[properties.onsite_energy] + output[properties.ewald_energy],
    )

    loss = output[properties.chemical_potential_residual].square().mean()
    charge_gradient = torch.autograd.grad(loss, base_charge)[0]
    assert torch.isfinite(charge_gradient).all()
    assert not torch.allclose(charge_gradient, torch.zeros_like(charge_gradient))


@pytest.mark.parametrize("preset", ["energy_force_charge_residual", "energy_force_chemical_potential_residual"])
def test_padded_stationarity_task_uses_observed_atoms_only(preset):
    torch.manual_seed(17)
    p = properties
    cfg = read_user_config(overrides=[
        "model=qeq_stationarity", "task/outputs=" + preset,
        "model.representation.num_interactions=1", "model.representation.num_features=4",
        "data.cutoff=6.0",
    ])
    model = instantiate(cfg.model).double()
    outputs = instantiate(cfg.task.outputs)
    model.output_modules[-1].scales[0].scale.fill_(3.)
    frame = NativeNeighborList(6.)({
        p.positions: torch.tensor([[0., 0., 0.], [1.1, .3, .2]], dtype=torch.double),
        p.cell: torch.eye(3, dtype=torch.double) * 7.,
        p.Z: torch.tensor([1, 8]),
        p.n_atoms: torch.tensor([2]),
        p.total_charge: torch.tensor([0.25], dtype=torch.double),
    })
    batch = collate_atoms_data([frame])
    padded = micro_pad(batch, buckets=[dict(graphs=3, atoms=5, edges=6)], cutoff=6.)
    padded[p.cell].reshape(-1, 3, 3)[1:] = 0.
    with pytest.raises(ValueError, match="three periodic axes"):
        model({**batch, p.pbc: torch.tensor([True, False, True])})
    real = model(batch)
    pred = model(padded)
    for key, value in pred.items():
        valid = padded["graph_mask" if key == p.energy else "node_mask"]
        torch.testing.assert_close(value[valid], real[key], atol=1e-10, rtol=1e-9)
        assert not value[~valid].count_nonzero()
    torch.testing.assert_close(pred[p.atomic_charge].sum(), batch[p.total_charge].sum())
    residual = pred[p.chemical_potential_residual]
    torch.testing.assert_close(residual.sum(), residual.new_zeros(()))
    loss, count = outputs[-1].calculate_loss(pred, padded)
    assert int(count) == 2
    torch.testing.assert_close(loss, (residual[:2] / 3.).square().mean())
    loss.backward()
    assert all(torch.isfinite(t.grad).all() for t in model.parameters() if t.grad is not None)
    assert any(t.grad is not None and t.grad.count_nonzero() for t in model.parameters())


def test_stationarity_requires_explicit_torch_backend():
    from curator.backends.jax.runner import validate_config

    cfg = read_user_config(overrides=["training_backend=jax", "model=qeq_stationarity"])
    with pytest.raises(ValueError, match="stationarity"):
        validate_config(cfg)
