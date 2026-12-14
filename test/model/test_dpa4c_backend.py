import os

import pytest
import torch

from curator.data import properties as p
from curator.layer import GradientOutput, PairwiseDistance
from curator.model import DPA4C, NeuralNetworkPotential
from curator.model.dpa4c_backend import _NATIVE_BACKEND, _SMALL_BACKEND

_CUDA = pytest.mark.skipif(os.getenv("CURATOR_TEST_CUDA") != "1", reason="set CURATOR_TEST_CUDA=1")
_SMALL = {"channels": 32, "l_max": 3, "radial_modes": 4}
_NANO = {"channels": 8, "l_max": 2, "radial_modes": 0}


@pytest.fixture(params=["cpu", pytest.param("cuda", marks=_CUDA)])
def device(request):
    if request.param == "cuda":
        request.getfixturevalue("cuda_guard")
    return request.param


def _data(*, shuffled=False, empty=False, batched=False):
    positions = torch.tensor(
        [[0.0, 0.0, 0.0]]
        if empty
        else [
            [0.0, 0.0, 0.0],
            [1.3, 0.2, -0.1],
            [-0.4, 1.6, 0.3],
            [0.1, -0.7, 2.0],
            [6.2, 0.1, 0.0],
        ],
    )
    count = positions.shape[0]
    images = torch.tensor([0, 0, 1, 1, 1]) if batched else torch.zeros(count, dtype=torch.long)
    edges = torch.tensor(
        [(i, j) for i in range(count) for j in range(count) if i != j and images[i] == images[j]],
        dtype=torch.long,
    ).reshape(-1, 2)
    if shuffled:
        edges = edges[torch.randperm(len(edges))]
    return {
        p.Z: torch.tensor([14] if empty else [14, 8, 14, 8, 14]),
        p.positions: positions,
        p.edge_idx: edges,
        p.edge_diff: positions[edges[:, 1]] - positions[edges[:, 0]],
        p.n_atoms: torch.bincount(images),
        p.image_idx: images,
        p.cell: torch.eye(3).expand(2 if batched else 1, -1, -1).clone() * 9.0,
    }


def _model(backend="reference", *, profile=_NANO):
    return NeuralNetworkPotential(
        DPA4C(
            **profile,
            cutoff=6.0,
            species=["Si", "O"],
            readout_hidden_features=[96, 96, 96],
            inference_backend=backend,
        ),
        input_modules=[PairwiseDistance()],
        output_modules=[GradientOutput(compute_edge_forces=True, model_outputs=[p.forces, p.virial])],
        model_outputs=["all"],
    )


def _forward(model, batch):
    device = next(model.parameters()).device
    out = model({key: value.to(device, copy=True) for key, value in batch.items()})
    return {key: value.detach().cpu() for key, value in out.items()}


@_CUDA
@pytest.mark.parametrize(
    "shuffled,empty,batched", [(False, False, False), (True, False, True), (True, True, False)]
)
def test_native_dpa4c_matches_reference_efv_and_descriptor(cuda_guard, shuffled, empty, batched):
    torch.manual_seed(211)
    model = _model().eval()
    batch = _data(shuffled=shuffled, empty=empty, batched=batched)
    expected = _forward(model, batch)
    model.representation.set_inference_backend("native")
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        actual = _forward(model.cuda(), batch)
    stream.synchronize()
    for key in (
        p.atomic_energy,
        p.energy,
        p.node_feat,
        p.node_embedding,
        p.node_vect,
        p.edge_forces,
        p.forces,
        p.virial,
    ):
        torch.testing.assert_close(actual[key], expected[key], atol=6e-6, rtol=3e-5)


@_CUDA
def test_native_dpa4c_ignores_inactive_csr_tail(cuda_guard):
    """Exact-mode LAMMPS compaction can leave invalid IDs in the unused tail."""
    torch.manual_seed(227)
    model = _model("native").cuda().eval().representation
    data = {k: v.cuda() for k, v in _data(shuffled=True).items()}
    rows, centers, neighbors, diff, types, count, _ = _NATIVE_BACKEND._geometry(model, data, None)
    kernel = _NATIVE_BACKEND._extension_forward
    baseline = kernel(model, rows, centers, neighbors, diff, types, count)
    external = kernel(model, rows, centers, neighbors, diff, types, count, edge_only=True)
    for i in (0, 1):
        torch.testing.assert_close(baseline[i], external[i], atol=3e-6, rtol=3e-5)
    assert external[2].shape == (0, 3)
    padded = kernel(
        model,
        rows,
        torch.cat((centers, centers.new_full((5,), -1))),
        torch.cat((neighbors, neighbors.new_full((5,), 1 << 30))),
        torch.cat((diff, diff.new_full((5, 3), float("nan")))),
        types,
        count,
    )
    for i, (output, expected) in enumerate(zip(padded, baseline, strict=True)):
        torch.testing.assert_close(output[: len(expected)], expected, atol=3e-6, rtol=3e-5)
        if i == 1:
            assert torch.count_nonzero(output[len(expected) :]) == 0


def test_dpa4c_cache_invalidation_after_inference_and_calibration():
    rep = _model().representation
    with torch.inference_mode():
        first = _NATIVE_BACKEND._artifact(rep)[0]
    assert _NATIVE_BACKEND._artifact(rep)[0] is first
    assert not any(v.is_inference() for v in first.values() if torch.is_tensor(v))
    with torch.no_grad():
        rep.atomic_bias.add_(0.25)
    second = _NATIVE_BACKEND._artifact(rep)[0]
    assert second is not first
    rep.set_calibration(torch.rand(70), torch.ones(70) * 2)
    third = _NATIVE_BACKEND._artifact(rep)[0]
    assert third is not second
    torch.testing.assert_close(third["calibration_inv_std"], torch.full((70,), 0.5))


@pytest.mark.parametrize("profile", [_NANO, _SMALL])
def test_dpa4c_auto_fallback_and_state_dict_identity(profile):
    torch.manual_seed(233)
    reference = _model(profile=profile).eval()
    auto = _model("auto", profile=profile).eval()
    auto.load_state_dict(reference.state_dict())
    torch.testing.assert_close(auto(_data())[p.forces], reference(_data())[p.forces])
    native = _model("native", profile=profile).eval()
    native.load_state_dict(reference.state_dict())
    with pytest.raises(RuntimeError, match="requires CUDA"):
        native(_data())
    assert set(reference.state_dict()) == set(native.state_dict())


@pytest.mark.parametrize("profile", [_NANO, _SMALL])
def test_dpa4c_native_configuration_exports_reference_torchscript(profile):
    model = _model("native", profile=profile).double().eval()
    scripted = torch.jit.script(model)
    data = _data()
    for key in (p.positions, p.edge_diff, p.cell):
        data[key] = data[key].double()
    model.representation.set_inference_backend("reference")
    expected = model(data)
    actual = scripted(data)
    for key in (p.energy, p.forces, p.node_vect):
        torch.testing.assert_close(actual[key], expected[key])


def _replay_forward(model, rows, centers, neighbors, diff, types, count):
    """CPU stand-in for just the fused Nano forward, leaving autograd replay intact."""
    with torch.enable_grad():
        edge = diff.detach().requires_grad_()
        atomic, desc, moments = model._reference_from_geometry(
            torch.stack((centers, neighbors), dim=1), edge, types, len(types), count
        )
        (derivative,) = torch.autograd.grad(atomic.sum(), edge)
    forces = diff.new_zeros((len(types), 3))
    forces.index_add_(0, centers, derivative)
    forces.index_add_(0, neighbors, -derivative)
    return atomic.detach(), derivative, forces, desc.detach(), moments[:count].detach()


def _train_step(model, batch, *, hessian=False):
    device = next(model.parameters()).device
    raw = {key: value.to(device, copy=True) for key, value in batch.items()}
    out = model(raw)
    loss = (
        out[p.energy].square().sum()
        + out[p.forces].square().sum()
        + 0.1 * out[p.virial].square().sum()
        + 0.01 * out[p.node_feat].square().sum()
        + 0.01 * out[p.node_vect].square().sum()
    )
    if hessian:
        (derivative,) = torch.autograd.grad(out[p.forces][0, 0], raw[p.edge_diff], create_graph=True)
        loss = loss + derivative.square().sum()
    grads = torch.autograd.grad(loss, tuple(model.parameters()))
    return [value.detach().cpu() for value in (loss, *grads)]


def test_native_dpa4c_force_virial_training_replay(monkeypatch, device):
    torch.manual_seed(229)
    model = _model().train()
    batch = _data(shuffled=True)
    expected = _train_step(model, batch, hessian=True)
    if device == "cpu":
        monkeypatch.setattr(_NATIVE_BACKEND, "support_reason", lambda *_: "")
        monkeypatch.setattr(_NATIVE_BACKEND, "_load_extension", lambda: None)
        monkeypatch.setattr(_NATIVE_BACKEND, "_extension_forward", _replay_forward)
    model.representation.set_inference_backend("native")
    actual = _train_step(model.to(device), batch, hessian=True)
    for a, b in zip(expected, actual, strict=True):
        torch.testing.assert_close(a, b, atol=2e-4, rtol=2e-4)


class _PackedPolynomial:
    """Evaluate the packed Small CUDA plans on CPU, including their derivative plans."""

    @staticmethod
    def evaluate(x, offsets, indices, coefficients):
        terms = torch.where(indices >= 0, x[:, indices.clamp_min(0)], 1.0).prod(-1)
        owner = torch.repeat_interleave(torch.arange(len(offsets) - 1), offsets.diff())
        return x.new_zeros((len(x), len(offsets) - 1)).index_add_(1, owner, terms * coefficients)


@pytest.mark.parametrize("empty", [False, True])
def test_native_small_feature_force_loss_double_backward(monkeypatch, device, empty):
    """An extra feature head contributes to both forces and parameter gradients."""
    from curator.model import dpa4c_small

    if device == "cpu":
        monkeypatch.setattr(_SMALL_BACKEND, "support_reason", lambda *_: "")
        monkeypatch.setattr(dpa4c_small, "_extension", lambda: _PackedPolynomial())
    torch.manual_seed(159)
    model = _model(profile=_SMALL).representation.double()
    batch = _data(shuffled=True, empty=empty)

    def forward(rep):
        device = next(rep.parameters()).device
        sample = {k: v.to(device, copy=True) for k, v in batch.items()}
        edge = sample[p.edge_diff].double().requires_grad_()
        sample[p.edge_diff] = edge
        out = rep(sample)
        scalar, vector = out[p.node_feat], out[p.node_vect]
        energy = out[p.energy].sum() + scalar.square().sum() + vector.square().sum()
        (force,) = torch.autograd.grad(energy, edge, create_graph=True)
        params = tuple(rep.parameters())
        grads = torch.autograd.grad(force.square().sum() + energy, params, allow_unused=True)
        values = [energy, scalar, vector, force]
        values.extend(
            torch.zeros_like(param) if grad is None else grad
            for param, grad in zip(params, grads, strict=True)
        )
        return [value.detach().cpu() for value in values]

    expected = forward(model)
    actual = forward(model.to(device).set_inference_backend("native"))
    for a, b in zip(expected, actual, strict=True):
        # Fresh Curator models initialize constant coupling buffers in FP32.
        torch.testing.assert_close(a, b, atol=3e-6, rtol=1e-6)


def test_nano_materialization_after_loading_inference_tensors():
    with torch.inference_mode():
        rep = _model().representation
        payload = rep._materialize_native(step=0.5)
    assert torch.isfinite(payload["radial_table"]).all()
    assert not payload["radial_table"].is_inference()
    assert rep.atomic_bias.is_inference()


@pytest.mark.parametrize("field", ["bispectrum_probe_112", "bispectrum_probe_222", "bispectrum_index_222"])
def test_nano_rejects_corrupt_probe_indices(field):
    rep = _model().representation
    getattr(rep, field).view(-1)[0] = 7
    with pytest.raises(ValueError, match="bispectrum probe indices"):
        rep._materialize_native(step=0.5)


@pytest.mark.parametrize("degrees,slot", [("112", 0), ("222", 1)])
def test_nano_rejects_unordered_equal_degree_probes(degrees, slot):
    rep = _model().representation
    # The flattened lookup agrees and stays in bounds, but the equal-degree
    # slots violate the order required by the compressed descriptor reader.
    getattr(rep, f"bispectrum_probe_{degrees}")[0, slot] = 1
    getattr(rep, f"bispectrum_index_{degrees}")[0] = 8 if slot == 0 else 2
    with pytest.raises(ValueError, match="bispectrum probe indices"):
        rep._materialize_native(step=0.5)
