"""Native analytic derivatives obey the same calibration as autograd outputs."""
import pytest
import torch
from torch import nn

from curator.data import properties as p
from curator.data.properties import HeadConfig
from curator.layer import GlobalRescaleShift, GradientOutput
from curator.model import NeuralNetworkPotential


class HarmonicEdges(nn.Module):
    def __init__(self, analytic):
        super().__init__()
        self.analytic = analytic

    def forward(self, data):
        diff = data[p.edge_diff]
        data[p.energy] = diff.square().sum().reshape(1) / 2
        if self.analytic:
            data[p.precomputed_edge_energy_gradient] = diff
            force = torch.zeros_like(data[p.positions])
            force.index_add_(0, data[p.edge_idx][:, 0], diff)
            force.index_add_(0, data[p.edge_idx][:, 1], -diff)
            data[p.precomputed_forces] = force
        return data


def _potential(analytic, scale_first):
    calibration = GlobalRescaleShift([
        HeadConfig(key=p.energy, scale_by=2.5, shift_by=0.7,
                   atomwise_normalization=False)
    ]).double()
    gradient = GradientOutput(model_outputs=[p.forces, p.virial])
    modules = [calibration, gradient] if scale_first else [gradient, calibration]
    return NeuralNetworkPotential(HarmonicEdges(analytic), output_modules=modules,
                                  model_outputs=[p.energy]).eval()


def _batch():
    return {
        p.edge_diff: torch.tensor([[1.3, 0.2, -0.1]], dtype=torch.double, requires_grad=True),
        p.edge_idx: torch.tensor([[0, 1]]),
        p.positions: torch.zeros(2, 3, dtype=torch.double),
        p.n_atoms: torch.tensor([2]),
        p.image_idx: torch.tensor([0, 0]),
    }


@pytest.mark.parametrize('scale_first', [False, True])
def test_analytic_energy_force_and_virial_calibration_matches_autograd(scale_first):
    reference = _potential(False, scale_first)(_batch())
    native = _potential(True, scale_first)(_batch())
    for key in (p.energy, p.forces, p.virial):
        torch.testing.assert_close(native[key], reference[key])


def test_analytic_gradient_scale_is_live_and_applied_once():
    potential = _potential(True, True)
    scale = potential.output_modules[0].scales[0].scale
    scale.fill_(1.3)
    for _ in range(2):
        batch = _batch()
        output = potential(batch)
        torch.testing.assert_close(output[p.forces][0], batch[p.edge_diff][0] * scale)
        assert p.precomputed_forces not in batch


def test_mtp_local_species_shift_and_scale_ignore_ghosts():
    from curator.model.mtp import MTP

    representation = MTP(species=["Si", "O"], n_max=1).double()
    with torch.no_grad():
        representation.linear_coefficients.zero_()
        representation.atomic_bias.fill_(1.5)
    calibration = GlobalRescaleShift([
        HeadConfig(key=p.energy, is_atomwise=True, atomwise_key=p.atomic_energy,
                   scale_by=2., shift_by=None, per_species_scale={"O": 0.5, "Si": 4.},
                   per_species_shift={"O": 1., "Si": -2.})
    ]).double()
    model = NeuralNetworkPotential(representation, output_modules=[calibration],
                                   model_outputs=["all"]).eval()
    batch = {
        p.Z: torch.tensor([14, 8, 14]),
        p.edge_idx: torch.tensor([[0, 1], [0, 2], [1, 0], [1, 2]]),
        p.edge_diff: torch.tensor([[1.2, .1, 0.], [-.4, 1.4, .2],
                                  [-1.2, -.1, 0.], [-1.6, 1.3, .2]], dtype=torch.double),
        p.n_atoms: torch.tensor([2]), p.image_idx: torch.tensor([0, 0, 0]),
    }
    output = model.forward_with_lammps(batch, n_local=2, n_ghost=1)
    expected = torch.tensor([10., 2.5], dtype=torch.double)
    torch.testing.assert_close(output[p.atomic_energy], expected)
    torch.testing.assert_close(output[p.energy], expected.sum().reshape(1))
    normalized = calibration.unscale(output, force_process=True)
    torch.testing.assert_close(normalized[p.atomic_energy], torch.full_like(expected, 1.5))
    assert torch.equal(batch[p.Z], torch.tensor([14, 8, 14]))
