import pytest
import torch

from curator.data import properties as p
from curator.layer import GradientOutput


def geometry():
    return torch.tensor([[.7, -.4, .2], [-.3, .1, .5], [.1, .2, .8]], dtype=torch.float64)


def strain_energy(diff, coeff):
    # Two disconnected systems. Non-quadratic so truncation is visible.
    edge = coeff * diff.square().sum(dim=1).square()
    return torch.stack([edge[:2].sum(), edge[2]])


@pytest.mark.parametrize("edge_mode", [False, True])
@pytest.mark.parametrize("output", [p.stress, p.virial])
def test_strain_only_strained_cell_finite_difference(edge_mode, output):
    coeff = torch.tensor(1.7, dtype=torch.float64, requires_grad=True)
    strain = torch.zeros(2, 3, 3, dtype=torch.float64, requires_grad=True)
    diff = geometry().requires_grad_()
    data = {
        p.edge_idx: torch.tensor([[0, 1], [1, 2], [3, 4]]),
        p.image_idx: torch.tensor([0, 0, 0, 1, 1]),
        p.edge_diff: diff,
        p.strain: strain,
    }
    if output == p.stress:
        cell = torch.tensor([[2., 0., 0.], [.1, 3., 0.], [.5, .5, 4.]], dtype=torch.float64)
        data[p.cell] = torch.cat([cell, -2 * cell])

    def energy(eps):
        vectors = diff + torch.einsum("ei,eij->ej", diff, eps[[0, 0, 1]])
        return strain_energy(vectors, coeff)

    data[p.energy] = energy(strain)
    layer = GradientOutput(grad_on_edge_diff=edge_mode, grad_on_positions=not edge_mode,
                           model_outputs=[output])
    result = layer(data)
    assert p.forces not in result
    assert (p.stress in result) == (output == p.stress)
    if output == p.stress:
        torch.testing.assert_close(result[p.stress], -result[p.virial] /
                                   torch.tensor([[24], [192]], dtype=torch.float64))
    for h in (1e-3, 1e-5):
        for index, (i, j) in enumerate(((0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1))):
            step = torch.zeros_like(strain)
            step[:, i, j] = h
            numerical = (energy(step) - energy(-step)) / (2 * h)
            torch.testing.assert_close(-result[p.virial][:, index], numerical,
                                       atol=10*h*h, rtol=1e-8)
    result[output].square().sum().backward()
    assert coeff.grad.abs() > 0


def test_inference_forces_preserve_energy_but_skip_higher_order_graph():
    diff = geometry().requires_grad_()
    data = {p.edge_idx: torch.tensor([[0, 1], [1, 2], [3, 4]]),
            p.image_idx: torch.tensor([0, 0, 0, 1, 1]), p.n_atoms: torch.tensor([3, 2]),
            p.edge_diff: diff, p.energy: strain_energy(diff, 1.)}
    for layer in (GradientOutput(model_outputs=[p.forces, p.virial]).eval(),
                  torch.jit.script(GradientOutput(model_outputs=[p.forces, p.virial]).eval())):
        ordinary = layer(data.copy())
        assert not ordinary[p.forces].requires_grad
        assert not ordinary[p.virial].requires_grad
        higher = layer(data.copy(), True)
        assert higher[p.forces].requires_grad
        torch.testing.assert_close(ordinary[p.forces], higher[p.forces])
    assert torch.autograd.grad(data[p.energy].sum(), diff)[0].norm() > 0


def test_analytic_derivatives_match_reference_and_edge_only_omits_positions():
    diff = geometry().requires_grad_()
    data = {p.edge_idx: torch.tensor([[0, 1], [1, 2], [3, 4]]),
            p.image_idx: torch.tensor([0, 0, 0, 1, 1]), p.n_atoms: torch.tensor([3, 2]),
            p.edge_diff: diff, p.energy: strain_energy(diff, 1.)}
    layer = GradientOutput(model_outputs=[p.edge_forces, p.forces, p.virial]).eval()
    ref = layer(data.copy())
    edge = GradientOutput(compute_edge_forces_only=True).eval()
    assert edge.model_outputs == [p.edge_forces]
    minimal = {p.edge_diff: diff, p.energy: data[p.energy]}
    torch.testing.assert_close(edge(minimal)[p.edge_forces], ref[p.edge_forces])
    data[p.energy] = data[p.energy].detach()
    data["_precomputed_edge_energy_gradient"] = ref[p.edge_forces]
    result = layer(data)
    for key in layer.model_outputs:
        torch.testing.assert_close(result[key], ref[key])
    forces_only = {p.energy: data[p.energy], "_precomputed_forces": ref[p.forces]}
    torch.testing.assert_close(GradientOutput()(forces_only)[p.forces], ref[p.forces])


def test_molecule_without_stress_does_not_contaminate_mixed_batch_gradients():
    from curator.train import ModelOutput

    coefficient = torch.tensor(2., dtype=torch.float64, requires_grad=True)
    diff = geometry().requires_grad_()
    data = {p.edge_idx: torch.tensor([[0, 1], [1, 2], [3, 4]]),
            p.image_idx: torch.tensor([0, 0, 0, 1, 1]), p.n_atoms: torch.tensor([3, 2]),
            p.edge_diff: diff, p.energy: strain_energy(diff, coefficient),
            p.cell: torch.cat((torch.eye(3, dtype=torch.float64), torch.zeros(3, 3)))}
    result = GradientOutput(model_outputs=[p.stress])(data.copy())
    assert torch.isfinite(result[p.stress]).all()
    assert not result[p.stress][1].any()
    data[p.stress] = torch.ones_like(result[p.stress])
    data["masks"] = {p.stress: torch.tensor([True, False])}
    output = ModelOutput(p.stress, torch.nn.MSELoss())
    loss, n = output.calculate_loss(result, data)
    assert n == 6
    reference = (result[p.stress][0] - 1).square().mean()
    expected = torch.autograd.grad(reference, coefficient, retain_graph=True)[0]
    torch.testing.assert_close(torch.autograd.grad(loss, coefficient)[0], expected)
    data["masks"][p.stress][1] = True
    with pytest.raises(ValueError, match="nonzero cell volume"):
        output.calculate_loss(result, data)
