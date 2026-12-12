"""Independently compare the CUDA operator's math to Torch on a CPU."""
import ctypes
from pathlib import Path
import shutil
import subprocess
import sys

import pytest
import torch

from curator.data import properties as p
from curator.model.mtp import MTP
from curator.model.mtp_backend import _NativeMTPBackend


@pytest.fixture(scope="module")
def host_row(tmp_path_factory):
    compiler = shutil.which("c++")
    if compiler is None or sys.platform == "win32":
        pytest.skip("requires a POSIX C++ compiler")
    out = tmp_path_factory.mktemp("mtp") / "probe.so"
    root = Path(__file__).parents[2]
    subprocess.run([
        compiler, "-std=c++17", "-shared", "-fPIC", "-O2", "-o", str(out),
        "-I", str(root / "curator/native/mtp"), str(Path(__file__).with_name("mtp_math_probe.cpp")),
    ], check=True)
    row = ctypes.CDLL(str(out)).row
    row.restype = None
    row.argtypes = [ctypes.c_int] * 4 + [ctypes.c_float] * 4 + [ctypes.c_bool] + [ctypes.c_void_p] * 12
    return row


class HostProbe:
    """Run the same primal and tangent routines on the host, one CSR row at a time."""

    def __init__(self, row):
        self.row = row

    def evaluate(self, ptr, centers, neighbors, diff, types, weights, coeff, bias,
                 families, indices, n_local, cutoff, prefactor, power, avg, n_max,
                 cosine_cutoff, upstream, need_edge):
        features = diff.new_zeros(n_local, coeff.shape[1])
        direction = torch.zeros_like(diff)
        de = diff.new_zeros(n_local)
        df = torch.zeros_like(features)
        if upstream:
            g_energy, g_edge, g_force, g_features = upstream
            if g_energy.numel():
                de = g_energy
            if g_edge.numel():
                direction += g_edge
            if g_force.numel():
                direction += g_force[centers] - g_force[neighbors]
            if g_features.numel():
                df = g_features
        tangent = torch.zeros_like(features)
        gradient = torch.empty_like(diff)
        d_gradient = torch.empty_like(diff)
        for i in range(n_local):
            rows = slice(ptr[i], ptr[i + 1])
            w = coeff[types[i]]
            tensors = (weights, types[neighbors[rows]], diff[rows], direction[rows],
                       families, indices, w, de[i] * w + df[i], features[i], tangent[i],
                       gradient[rows], d_gradient[rows])
            assert all(t.is_contiguous() and t.dtype in (torch.float32, torch.long)
                       and t.device.type == "cpu" for t in tensors)
            self.row(diff[rows].shape[0], len(w), n_max, len(coeff) * n_max,
                     cutoff, prefactor, power, 1.0 / avg, cosine_cutoff,
                     *(t.data_ptr() for t in tensors))

        local = types[:n_local]
        if upstream:
            dc = torch.zeros_like(coeff).index_add_(0, local, de[:, None] * features + tangent)
            db = torch.zeros_like(bias).index_add_(0, local, de)
            return d_gradient, dc, db
        energy = (features * coeff[local]).sum(-1) + bias[local]
        forces = diff.new_zeros(len(types), 3).index_add_(0, centers, gradient)
        return energy, gradient, forces.index_add_(0, neighbors, -gradient), features


def _outputs_and_grads(model, backend, *, force_only, higher, edge_grad):
    edges = torch.tensor([[1, 0], [0, 2], [0, 1], [1, 2], [2, 1], [0, 3],
                          [1, 3], [1, 2], [2, 2], [1, 0]])
    diff = torch.tensor([[1.2, .1, 0], [-.5, 1.5, .2], [-1.2, -.1, 0], [-1.7, 1.4, .2],
                         [1.7, -1.4, -.2], [3.9, 0, 0], [4., 0, 0], [4.1, 0, 0],
                         [0., 0, 0], [1.e-3, 0., 0.]], requires_grad=True)
    types = torch.tensor([0, 1, 0, 1])
    if backend is not None:
        diff.requires_grad_(edge_grad)
        out = backend.evaluate(model, {
            p.edge_idx: edges, p.edge_diff: diff, p.atomic_types: types, p.n_atoms: torch.tensor([3]),
        }, n_local=3)
        energy, features = out[p.atomic_energy], out[p.node_feat]
        forces, gradient = out[p.precomputed_forces], out[p.precomputed_edge_energy_gradient]
    else:
        energy, features = model._reference_from_geometry(
            edges, diff, types, 3, model.linear_coefficients, model.atomic_bias
        )
        gradient, = torch.autograd.grad(energy.sum(), diff, create_graph=True)
        forces = diff.new_zeros(4, 3).index_add_(0, edges[:, 0], gradient)
        forces.index_add_(0, edges[:, 1], -gradient)

    loss = (forces - .1).square().mean() * 100.
    if not force_only:
        loss = loss + (energy - 1.).square().mean() + gradient.square().sum() + features.square().sum()
    variables = [model.linear_coefficients]
    if edge_grad:
        variables.append(diff)
    if not force_only:
        variables.append(model.atomic_bias)
    derivatives = torch.autograd.grad(loss, variables, create_graph=higher)
    if higher:
        derivatives += torch.autograd.grad(derivatives[0].sum(), diff)
    assert derivatives[0].abs().max() > 1e-5
    return (energy, features, forces, gradient, loss, *derivatives)


@pytest.mark.parametrize("cutoff_fn", ["cosine", "polynomial"])
@pytest.mark.parametrize("force_only,higher,edge_grad", [
    (False, False, True), (True, False, True), (False, True, True),
    (True, True, True), (True, False, False),
])
def test_mixed_math_against_torch(host_row, cutoff_fn, force_only, higher, edge_grad):
    torch.manual_seed(43)
    model = MTP(species=["Si", "O"], n_max=2, max_level=12, cutoff=4.,
                cutoff_fn=cutoff_fn, avg_num_neighbors=4.)
    backend = _NativeMTPBackend()
    backend._load_extension = lambda: HostProbe(host_row)
    expected = _outputs_and_grads(model, None, force_only=force_only, higher=higher, edge_grad=edge_grad)
    actual = _outputs_and_grads(model, backend, force_only=force_only, higher=higher, edge_grad=edge_grad)
    for result, reference in zip(actual, expected, strict=True):
        torch.testing.assert_close(result, reference, atol=1e-5, rtol=1e-4)


@pytest.mark.parametrize("strided", [False, True])
def test_native_energy_only_omits_force_buffers(host_row, strided):
    from curator.layer import PairwiseDistance
    from curator.model.base import NeuralNetworkPotential

    if strided:
        model = MTP(species=["O", "Si"], n_max=2, max_level=12)
        for key in ("linear_coefficients", "atomic_bias"):
            value = getattr(model, key).detach()
            view = torch.stack((value, value), dim=-1)[..., 0]
            assert not view.is_contiguous()
            setattr(model, key, torch.nn.Parameter(view))
    else:
        model = MTP(species=["Si"], n_max=1)
    inputs = PairwiseDistance()
    _ = NeuralNetworkPotential(model, input_modules=[inputs], model_outputs=[p.energy])
    assert not model.compute_edge_derivatives and not inputs.compute_forces
    backend = _NativeMTPBackend()

    class EnergyProbe(HostProbe):
        def evaluate(self, *args):
            assert args[-1] is False  # no adjoint or force kernel
            assert args[6].is_contiguous() and args[7].is_contiguous()
            atomic, _, _, features = super().evaluate(*args)
            empty = atomic.new_empty(0)
            return atomic, empty, empty, features

        @staticmethod
        def energy_backward(types, features, upstream, coeff, bias):
            assert coeff.is_contiguous() and bias.is_contiguous()
            return (torch.zeros_like(coeff).index_add_(0, types, features * upstream[:, None]),
                    torch.zeros_like(bias).index_add_(0, types, upstream))

    backend._load_extension = lambda: EnergyProbe(host_row)
    batch = {p.n_atoms: torch.tensor([2]), p.Z: torch.tensor([14, 14]),
             p.edge_idx: torch.tensor([[0, 1], [1, 0]]),
             p.edge_diff: torch.tensor([[1., 0., 0.], [-1., 0., 0.]])}
    expected = model(dict(batch))[p.energy]
    actual = backend.evaluate(model, dict(batch), n_local=None)
    assert p.precomputed_edge_energy_gradient not in actual
    assert p.precomputed_forces not in actual
    torch.testing.assert_close(actual[p.energy], expected)
    for result, reference in zip(
        torch.autograd.grad(actual[p.energy].sum(), tuple(model.parameters())),
        torch.autograd.grad(expected.sum(), tuple(model.parameters())), strict=True,
    ):
        torch.testing.assert_close(result, reference)

    # Updated parameters must be repacked, but mutating them between forward
    # and backward must still trip the saved original tensor's version check.
    with torch.no_grad():
        model.atomic_bias.add_(0.5)
        model.linear_coefficients.mul_(0.75)
    updated = backend.evaluate(model, dict(batch), n_local=None)[p.energy]
    torch.testing.assert_close(updated, model(dict(batch))[p.energy])
    with torch.no_grad():
        model.linear_coefficients.add_(0.1)
    with pytest.raises(RuntimeError, match="modified by an inplace operation"):
        updated.sum().backward()
