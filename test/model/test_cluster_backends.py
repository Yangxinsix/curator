"""ACE and CACE autograd, edge ownership, and opt-in native CUDA coverage."""

import gc
import os

import pytest
import torch

from curator.data import properties as p
from curator.layer import GradientOutput, PairwiseDistance
from curator.model import ACE, CACE, NeuralNetworkPotential
from curator.model.ace_backend import _NativeACEBackend
from curator.model.cace_backend import _NativeCACEBackend

requires_cuda = pytest.mark.skipif(
    os.getenv("CURATOR_TEST_CUDA") != "1", reason="set CURATOR_TEST_CUDA=1 on a CUDA host with nvcc"
)


def _data(device="cpu", layout="single"):
    positions = torch.tensor([
        [0., 0., 0.], [1.3, .2, -.1], [-.4, 1.6, .3], [.1, -.7, 2.], [5.2, .13, .17],
    ], device=device)
    split = layout == "batch"
    images = [0, 0, 1, 1, 1] if split else [0] * 5
    pairs = [(i, j) for i in range(5) for j in range(5) if i != j and images[i] == images[j]]
    edges = torch.tensor(pairs[::-1], dtype=torch.long, device=device)
    if layout == "empty":
        edges = edges[:0]
    return {
        p.Z: torch.tensor([14, 8, 14, 8, 14], device=device),
        p.positions: positions,
        p.edge_idx: edges,
        p.edge_diff: positions[edges[:, 1]] - positions[edges[:, 0]],
        p.n_atoms: torch.tensor([2, 3] if split else [5], device=device),
        p.image_idx: torch.tensor(images, device=device),
        p.cell: torch.eye(3, device=device).expand(2 if split else 1, 3, 3) * 8.,
    }


def _model(kind, backend, l_max=2, correlation=3, **options):
    settings = dict(species=["Si", "O"], cutoff=4.5, avg_num_neighbors=4.,
                    l_max=l_max, correlation=correlation, inference_backend=backend)
    if kind is ACE:
        settings.update(n_max=2)
    else:
        settings.update(num_raw_radial=3, num_radial=2, embedding_dim=2, readout_hidden_features=[12])
    settings.update(options)
    return NeuralNetworkPotential(
        kind(**settings), [PairwiseDistance()],
        [GradientOutput(compute_edge_forces=True, model_outputs=[p.forces, p.virial])],
        model_outputs=["all"],
    )


@pytest.mark.parametrize("kind", [ACE, CACE])
def test_cpu_fallback_and_reference_torchscript(kind):
    model = _model(kind, "auto").eval()
    state = model.state_dict()
    actual = model(_data())
    model.representation.set_inference_backend("native")
    with pytest.raises(RuntimeError, match="requires CUDA"):
        model(_data())
    scripted = torch.jit.script(model)
    model.representation.set_inference_backend("reference")
    expected = model(_data())
    assert state.keys() == model.state_dict().keys()
    compiled = scripted(_data())
    for key in (p.energy, p.forces, p.virial, p.node_feat):
        torch.testing.assert_close(actual[key], expected[key])
        torch.testing.assert_close(compiled[key], expected[key])


@pytest.mark.parametrize("kind", [ACE, CACE])
def test_invalid_packed_basis_rejected_after_mutation(kind):
    rep = _model(kind, "native").representation
    backend = _NativeACEBackend() if kind is ACE else _NativeCACEBackend()
    backend._packed(rep)
    if kind is ACE:
        rep.channel_combinations_1[0, 0] = rep.num_density_channels
    else:
        rep.term_indices_2[0, 0] = -1
    with pytest.raises(ValueError, match="invalid"):
        backend._packed(rep)


def test_cace_inference_mode_readout():
    rep = _model(CACE, "native").representation
    types = torch.tensor([0, 1])
    features = torch.randn(2, rep.descriptor_dim, requires_grad=True)
    expected = rep.readout(features).squeeze(-1) + rep.atomic_bias[types]
    slope, = torch.autograd.grad(expected.sum(), features)
    with torch.inference_mode():
        actual, adjoint = _NativeCACEBackend._atomic_output(
            rep, features.clone(), types.clone(), 2, rep.atomic_bias, tuple(rep.readout.parameters())
        )
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(adjoint, slope)


def test_cace_auto_without_torch_func(monkeypatch):
    model = _model(CACE, "auto")
    monkeypatch.delattr(torch, "func", raising=False)
    assert torch.isfinite(model(_data())[p.energy]).all()
    model.representation.set_inference_backend("native")
    with pytest.raises(RuntimeError, match="PyTorch 2.0"):
        model(_data())


def _update(kind, backend, degree, order, layout, energy_only=False, *, device="cuda"):
    torch.manual_seed(47)
    model = _model(kind, backend, degree, order).to(device).train()
    batch = _data(device, layout)
    batch[p.edge_diff].requires_grad_()
    if energy_only and backend == "native":
        def fail_replay(*_args, **_kwargs):
            raise AssertionError("ACE energy backward unexpectedly replayed Torch")
        model.representation._reference_from_geometry = fail_replay
    optimizer = torch.optim.SGD(model.parameters(), lr=1.e-3)
    out = model(batch)
    loss = (out[p.energy] - .2).square().mean()
    if not energy_only:
        loss = (loss + out[p.forces].square().sum() + .1 * out[p.virial].square().sum()
                + .01 * out[p.node_feat].square().sum() + .02 * out[p.node_embedding].square().sum())
    loss.backward()
    optimizer.step()
    keys = (p.atomic_energy, p.energy, p.forces, p.virial, p.edge_forces, p.node_feat, p.node_embedding)
    values = [out[key] for key in keys] + [loss, batch[p.edge_diff].grad]
    values += [param.grad for param in model.parameters()] + list(model.parameters())
    return [value.detach().cpu() for value in values]


def _cpu_forward(rep, rows, centers, neighbors, diff, types, *args, **kwargs):
    """Substitute only the CUDA primal, keeping the actual mixed backward."""
    edge = torch.stack((centers, neighbors), dim=1)
    readout = (rep.linear_coefficients, rep.atomic_bias) if isinstance(rep, ACE) else ()
    with torch.enable_grad():
        x = diff.detach().requires_grad_()
        energy, features = rep._reference_from_geometry(edge, x, types, len(rows) - 1, *readout)
        gradient, = torch.autograd.grad(energy.sum(), x)
    forces = diff.new_zeros((len(types), 3))
    forces.index_add_(0, centers, gradient)
    forces.index_add_(0, neighbors, -gradient)
    return energy.detach(), gradient, forces, features.detach()


@pytest.mark.parametrize("kind", [ACE, CACE])
@pytest.mark.parametrize("layout", ["single", "batch", "empty"])
def test_mixed_backward_replay_on_cpu(kind, layout, monkeypatch):
    from curator.model import ace_backend, cace_backend

    module = ace_backend if kind is ACE else cace_backend
    backend = module._NATIVE_BACKEND
    monkeypatch.setattr(backend, "support_reason", lambda *_: "")
    monkeypatch.setattr(backend, "_load_extension", lambda: None)
    monkeypatch.setattr(backend, "_extension_forward", _cpu_forward)
    expected = _update(kind, "reference", 2, 3, layout, device="cpu")
    actual = _update(kind, "native", 2, 3, layout, device="cpu")
    for result, target in zip(actual, expected, strict=True):
        torch.testing.assert_close(result, target, atol=3e-5, rtol=3e-5)


def _local(kind, backend):
    from curator.simulate.lammps_mliap_interface import LAMMPS_MLIAP

    torch.manual_seed(59)
    model = _model(kind, backend).cuda().eval()
    LAMMPS_MLIAP._convert_model(model)
    batch = {
        p.n_atoms: torch.tensor([2], device="cuda"),
        p.n_pairs: torch.tensor([4], device="cuda"),
        p.edge_idx: torch.tensor([[0, 1], [0, 2], [1, 0], [1, 2]], device="cuda"),
        p.edge_diff: torch.tensor([[1.2, .1, 0.], [-.4, 1.4, .2], [-1.2, -.1, 0.],
                                   [-1.6, 1.3, .2]], device="cuda"),
        p.Z: torch.tensor([14, 8, 14], device="cuda"),
    }
    out = model.forward_with_lammps(batch, n_local=2, n_ghost=1)
    return [out[k].detach().cpu() for k in (p.atomic_energy, p.edge_forces)]


def _compare(run):
    results = []
    for backend in ("reference", "native"):
        stream = torch.cuda.Stream()
        with torch.cuda.stream(stream):
            results.append(run(backend))
        stream.synchronize()
        gc.collect()
        torch.cuda.empty_cache()
    for expected, actual in zip(*results, strict=True):
        torch.testing.assert_close(actual, expected, atol=3e-5, rtol=3e-5)


@requires_cuda
@pytest.mark.parametrize("kind", [ACE, CACE])
@pytest.mark.parametrize("degree,order,layout", [
    (0, 1, "single"), (1, 2, "single"), (2, 3, "single"), (2, 4, "single"),
    (3, 2, "single"), (4, 2, "single"), (2, 3, "batch"), (2, 4, "empty"),
])
def test_cluster_cuda_training(kind, degree, order, layout, cuda_guard):
    _compare(lambda backend: _update(kind, backend, degree, order, layout))


@requires_cuda
@pytest.mark.parametrize("degree,order,layout", [
    (0, 1, "single"), (1, 2, "single"), (2, 3, "single"), (2, 4, "single"),
    (2, 3, "batch"), (2, 4, "empty"),
])
def test_ace_cuda_energy_gradient(degree, order, layout, cuda_guard):
    _compare(lambda backend: _update(ACE, backend, degree, order, layout, energy_only=True))


@requires_cuda
@pytest.mark.parametrize("degree,layout", [(3, "batch"), (4, "single")])
def test_cace_cuda_fourth_order(degree, layout, cuda_guard):
    _compare(lambda backend: _update(CACE, backend, degree, 4, layout))


@requires_cuda
@pytest.mark.parametrize("kind", [ACE, CACE])
def test_cluster_cuda_local_and_ghost_neighbors(kind, cuda_guard):
    _compare(lambda backend: _local(kind, backend))


@requires_cuda
@pytest.mark.parametrize("kwargs", [
    {"radial_basis": "sine"}, {"trainable_radial": True},
    {"embedding_dim": 5}, {"num_raw_radial": 33},
])
def test_cace_cuda_unsupported_models(kwargs, cuda_guard):
    model = _model(CACE, "native", **kwargs).cuda().eval()
    with pytest.raises(RuntimeError, match="native CACE"):
        model(_data("cuda"))
