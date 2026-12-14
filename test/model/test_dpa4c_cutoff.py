import shutil

import pytest
import torch

from curator.data import properties
from curator.model.dpa4c import DPA4C


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_cutoff_value_and_radial_derivatives_near_the_boundary(device, dtype):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    cutoff = 5.5
    model = DPA4C(species=["H"], cutoff=cutoff)
    boundary = torch.tensor(cutoff, device=device, dtype=dtype)
    distances = torch.cat(
        (
            boundary * boundary.new_tensor([0.5, 0.9, 0.99, 0.999, 0.9999]),
            torch.nextafter(boundary, torch.zeros_like(boundary)).reshape(1),
            boundary.reshape(1),
            torch.nextafter(boundary, torch.full_like(boundary, torch.inf)).reshape(1),
        )
    ).requires_grad_()
    value = model._cutoff(distances)
    (first,) = torch.autograd.grad(value.sum(), distances, create_graph=True)
    (second,) = torch.autograd.grad(first.sum(), distances)

    # Integrate 280*x^4*(1-x)^3 from x to 1, using the tail as the variable.
    radius = distances.detach().double()
    y = ((cutoff - radius) / cutoff).clamp_min(0)
    x = radius / cutoff
    exact = y.pow(4) * (70 + y * (-224 + y * (280 + y * (-160 + 35 * y))))
    exact_first = -280 * x.pow(4) * y.pow(3) / cutoff
    exact_second = 280 * x.pow(3) * y.square() * (7 * x - 4) / cutoff**2
    tolerance = 32 * torch.finfo(dtype).eps
    for actual, expected in ((value, exact), (first, exact_first), (second, exact_second)):
        torch.testing.assert_close(actual.double(), expected, atol=0, rtol=tolerance)
    assert (value[:-2] > 0).all()
    assert (first[:-2] < 0).all()


@pytest.mark.skipif(not torch.cuda.is_available() or not shutil.which("nvcc"), reason="CUDA toolkit required")
def test_native_nano_cutoff_moments_and_edge_gradients():
    torch.manual_seed(831)
    model = (
        DPA4C(
            species=["H"],
            cutoff=5.5,
            channels=8,
            l_max=2,
            radial_modes=0,
            readout_hidden_features=[96] * 3,
            inference_backend="native",
        )
        .cuda()
        .eval()
    )
    reference = (
        DPA4C(
            species=["H"],
            cutoff=5.5,
            channels=8,
            l_max=2,
            radial_modes=0,
            readout_hidden_features=[96] * 3,
            inference_backend="reference",
        )
        .double()
        .cuda()
        .eval()
    )
    reference.load_state_dict(model.state_dict())
    distances = torch.tensor([5.45, 5.495, 5.499, 5.5, 5.51], device="cuda")
    atoms = torch.arange(2 * len(distances), device="cuda")
    edges = torch.stack((atoms[::2], atoms[1::2]), dim=1)
    diffs = torch.stack((distances, torch.zeros_like(distances), torch.zeros_like(distances)), dim=1)
    inputs = {
        properties.Z: torch.ones_like(atoms),
        properties.edge_idx: edges,
        properties.n_atoms: atoms.new_tensor([len(atoms)]),
        properties.image_idx: torch.zeros_like(atoms),
    }
    high = diffs.double().requires_grad_()
    expected = reference({**inputs, properties.edge_diff: high})
    (edge_gradient,) = torch.autograd.grad(expected[properties.atomic_energy].sum(), high)
    actual = model({**inputs, properties.edge_diff: diffs})
    # Degree-zero moments are linear in the envelope. The force reads its first derivative.
    torch.testing.assert_close(
        actual[properties.node_embedding][:, :8].double(),
        expected[properties.node_embedding][:, :8],
        rtol=1e-3,
        atol=1e-20,
    )
    torch.testing.assert_close(
        actual[properties.precomputed_edge_energy_gradient].double(), edge_gradient, rtol=1e-3, atol=1e-20
    )
