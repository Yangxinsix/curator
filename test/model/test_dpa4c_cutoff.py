import os

import pytest
import torch

from curator.data import properties
from curator.model.dpa4c import DPA4C

_CUDA = pytest.mark.skipif(os.getenv("CURATOR_TEST_CUDA") != "1", reason="set CURATOR_TEST_CUDA=1")


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=_CUDA)])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_cutoff_value_and_radial_derivatives_near_the_boundary(device, dtype, request):
    if device == "cuda":
        request.getfixturevalue("cuda_guard")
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


@_CUDA
def test_native_nano_cutoff_moments_and_edge_gradients(cuda_guard):
    torch.manual_seed(831)
    model = (
        DPA4C(
            species=["H"],
            cutoff=5.5,
            channels=8,
            l_max=2,
            radial_modes=0,
            readout_hidden_features=[96] * 3,
        )
        .double()
        .eval()
    )
    distances = torch.tensor([5.45, 5.495, 5.499, 5.5, 5.51])
    atoms = torch.arange(2 * len(distances))
    edges = torch.stack((atoms[::2], atoms[1::2]), dim=1)
    diffs = torch.stack((distances, torch.zeros_like(distances), torch.zeros_like(distances)), dim=1)
    inputs = {
        properties.Z: torch.ones_like(atoms),
        properties.edge_idx: edges,
        properties.n_atoms: atoms.new_tensor([len(atoms)]),
        properties.image_idx: torch.zeros_like(atoms),
    }
    high = diffs.double().requires_grad_()
    expected = model({**inputs, properties.edge_diff: high})
    (edge_gradient,) = torch.autograd.grad(expected[properties.atomic_energy].sum(), high)
    expected_moments = expected[properties.node_embedding][:, :8].detach()
    del expected
    model.float().cuda().set_inference_backend("native")
    inputs[properties.edge_diff] = diffs
    actual = model({k: v.cuda() for k, v in inputs.items()})
    # Degree-zero moments are linear in the envelope. The force reads its first derivative.
    torch.testing.assert_close(
        actual[properties.node_embedding][:, :8].detach().double().cpu(),
        expected_moments,
        rtol=1e-3,
        atol=1e-20,
    )
    torch.testing.assert_close(
        actual[properties.precomputed_edge_energy_gradient].detach().double().cpu(),
        edge_gradient,
        rtol=1e-3,
        atol=1e-20,
    )
