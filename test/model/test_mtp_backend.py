import gc
import os

import pytest
import torch

from curator.data import properties
from curator.layer import GradientOutput, PairwiseDistance
from curator.model.base import NeuralNetworkPotential
from curator.model.mtp import MTP
from curator.model.descriptor.native import build_csr, restore_edge_order
from curator.model.mtp_backend import _NativeMTPBackend


CUDA_NATIVE = os.getenv("CURATOR_TEST_CUDA") == "1"


def _data(device: torch.device, *, shuffled: bool = False) -> properties.Type:
    positions = torch.tensor(
        [
            [0.0, 0.0, 0.0],
            [1.3, 0.2, -0.1],
            [-0.4, 1.6, 0.3],
            [0.1, -0.7, 2.0],
            [5.2, 0.1, 0.0],
        ],
        device=device,
    )
    edge_idx = torch.tensor(
        [(i, j) for i in range(5) for j in range(5) if i != j],
        dtype=torch.long,
        device=device,
    )
    if shuffled:
        order = torch.tensor(
            [7, 0, 19, 2, 11, 5, 3, 16, 1, 18, 9, 4, 8, 17, 6, 10, 15, 12, 14, 13],
            device=device,
        )
        edge_idx = edge_idx[order]
    return {
        properties.Z: torch.tensor([14, 8, 14, 8, 14], device=device),
        properties.positions: positions,
        properties.edge_idx: edge_idx,
        properties.edge_diff: positions[edge_idx[:, 1]] - positions[edge_idx[:, 0]],
        properties.n_atoms: torch.tensor([5], device=device),
        properties.image_idx: torch.zeros(5, dtype=torch.long, device=device),
        properties.cell: torch.eye(3, device=device).unsqueeze(0) * 8.0,
    }


def _model(
    backend: str, *, max_rank: int = 2, max_correlation: int = 3
) -> NeuralNetworkPotential:
    return NeuralNetworkPotential(
        MTP(
            cutoff=4.5,
            n_max=2,
            max_rank=max_rank,
            max_correlation=max_correlation,
            max_level=12,
            species=["Si", "O"],
            avg_num_neighbors=4.0,
            inference_backend=backend,
        ),
        input_modules=[PairwiseDistance()],
        output_modules=[
            GradientOutput(
                compute_edge_forces=True,
                model_outputs=[properties.forces, properties.virial],
            )
        ],
        model_outputs=["all"],
    )


def test_mtp_auto_fallback_and_native_state_dict_identity() -> None:
    torch.manual_seed(61)
    reference = _model("reference").eval()
    auto = _model("auto").eval()
    auto.load_state_dict(reference.state_dict())
    data = _data(torch.device("cpu"))
    torch.testing.assert_close(
        auto(data)[properties.forces], reference(data)[properties.forces]
    )
    native = _model("native").eval()
    native.load_state_dict(reference.state_dict())
    with pytest.raises(RuntimeError, match="requires CUDA"):
        native(data)
    assert set(reference.state_dict()) == set(native.state_dict())


def test_mtp_native_configuration_exports_reference_torchscript() -> None:
    model = _model("native").double().eval()
    scripted = torch.jit.script(model)
    data = _data(torch.device("cpu"))
    data[properties.positions] = data[properties.positions].double()
    data[properties.edge_diff] = data[properties.edge_diff].double()
    data[properties.cell] = data[properties.cell].double()
    model.representation.inference_backend = "reference"
    expected = model(data)
    actual = scripted(data)
    torch.testing.assert_close(actual[properties.energy], expected[properties.energy])
    torch.testing.assert_close(actual[properties.forces], expected[properties.forces])


def test_reuse_only_csr_describing_the_current_graph():
    edges = torch.tensor([[0, 1], [0, 3], [2, 1]])
    ptr = torch.tensor([0, 2, 2, 3])
    assert build_csr(edges, 3, 4, ptr)[0] is ptr
    # A different cutoff or stale mutable pointer must never silently
    # change the topology used by CUDA.
    for stale in (torch.tensor([0, 1, 2, 3]), torch.tensor([0, 2, 2, 5])):
        torch.testing.assert_close(build_csr(edges, 3, 4, stale)[0], ptr)
    shuffled = edges[[2, 0, 1]]
    actual, centers, neighbors, order = build_csr(shuffled, 3, 4, ptr)
    torch.testing.assert_close(actual, ptr)
    assert order is not None
    torch.testing.assert_close(
        restore_edge_order(torch.stack((centers, neighbors), 1), order), shuffled
    )
    backend = _NativeMTPBackend()
    assert backend._topology(edges, 3, 4, ptr)[0] is ptr
    ptr[1] = 1
    torch.testing.assert_close(backend._topology(edges, 3, 4, ptr)[0], actual)
    edges[2, 0] = 3
    with pytest.raises(ValueError, match="local atoms"):
        backend._topology(edges, 3, 4, ptr)


def test_auto_reports_extension_failure_and_native_raises(monkeypatch, caplog):
    model = _model("auto").eval()
    data = _data(torch.device("cpu"))
    monkeypatch.setattr(_NativeMTPBackend, "support_reason", lambda *_: "")

    def fail(_):
        raise OSError("missing toolchain")

    monkeypatch.setattr(_NativeMTPBackend, "_load_extension", fail)
    assert torch.isfinite(model(data)[properties.forces]).all()
    assert "missing toolchain" in caplog.text
    model.representation.set_inference_backend("native")
    with pytest.raises(RuntimeError, match="missing toolchain"):
        model(data)


def test_packed_basis_revalidated_after_mutation():
    model = _model("reference").representation
    backend = _NativeMTPBackend()
    backend._packed(model)
    model.basis_trace_2[0, 0] = model.num_moment_channels
    with pytest.raises(ValueError, match="basis channel"):
        backend._packed(model)


def _cuda_update(backend, rank, correlation, mode, monkeypatch):
    """Return CPU results only. Each model is released before the next is built."""
    torch.manual_seed(47)
    model = _model(backend, max_rank=rank, max_correlation=correlation).cuda().train()
    if mode == "energy_only":
        model = NeuralNetworkPotential(
            model.representation, input_modules=[PairwiseDistance()], model_outputs=["all"]
        ).cuda().train()
        # Parameter packing must follow the current strided view on each forward.
        rep = model.representation
        for key in ("linear_coefficients", "atomic_bias"):
            value = getattr(rep, key).detach()
            view = torch.stack((value, value), dim=-1)[..., 0]
            assert not view.is_contiguous()
            setattr(rep, key, torch.nn.Parameter(view))
    if backend == "native":
        def fail(*args):
            raise AssertionError("native update unexpectedly replayed Torch")
        monkeypatch.setattr(MTP, "_reference_from_geometry", fail)
    data = _data(torch.device("cuda"), shuffled=True)
    if mode == "empty":
        for key in (properties.edge_idx, properties.edge_diff):
            data[key] = data[key][:0]
    if mode == "batched":
        data[properties.n_atoms] = torch.tensor([2, 3], device="cuda")
        images = torch.tensor([0, 0, 1, 1, 1], device="cuda")
        data[properties.image_idx] = images
        ij = data[properties.edge_idx]
        keep = images[ij[:, 0]] == images[ij[:, 1]]
        for key in (properties.edge_idx, properties.edge_diff):
            data[key] = data[key][keep]
    before = model.representation.linear_coefficients.detach().cpu()
    optimizer = torch.optim.SGD(model.parameters(), lr=1.e-3)
    out = model(data)
    loss = (out[properties.energy] - 0.2).square().mean()
    if mode not in {"energy", "energy_only"}:
        loss = (loss + out[properties.forces].square().sum()
                + 0.1 * out[properties.virial].square().sum()
                + 0.01 * out[properties.node_feat].square().sum())
    loss.backward()
    optimizer.step()
    if mode != "empty":
        assert not torch.equal(before, model.representation.linear_coefficients.detach().cpu())
    if mode == "energy_only":
        assert properties.precomputed_forces not in out
        assert properties.precomputed_edge_energy_gradient not in out
        assert not data[properties.edge_diff].requires_grad
        with torch.no_grad():
            updated = model(_data(torch.device("cuda"), shuffled=True))[properties.energy]
        return [value.detach().cpu() for value in (
            out[properties.energy], updated, loss, *(p.grad for p in model.parameters()), *model.parameters()
        )]
    tensors = [out[k] for k in (
        properties.atomic_energy, properties.energy, properties.forces, properties.virial,
        properties.edge_forces, properties.node_feat
    )]
    tensors += [loss, data[properties.edge_diff].grad]
    tensors += [p.grad for p in model.parameters()] + list(model.parameters())
    return [value.detach().cpu() for value in tensors]


@pytest.mark.skipif(not CUDA_NATIVE, reason="set CURATOR_TEST_CUDA=1 on a CUDA host with nvcc")
@pytest.mark.parametrize("rank,correlation,mode", [
    (0, 1, "joint"), (0, 3, "joint"), (1, 2, "joint"), (1, 3, "joint"),
    (2, 1, "joint"), (2, 2, "joint"), (2, 3, "joint"), (2, 3, "energy"),
    (2, 3, "batched"), (2, 3, "empty"), (2, 3, "energy_only"),
])
def test_cuda_mtp_analytic_update_on_current_stream(rank, correlation, mode, monkeypatch, cuda_guard):
    values = []
    for backend in ("reference", "native"):
        stream = torch.cuda.Stream()
        with torch.cuda.stream(stream):
            values.append(_cuda_update(backend, rank, correlation, mode, monkeypatch))
        stream.synchronize()
        gc.collect()
        torch.cuda.empty_cache()
    for expected, actual in zip(*values, strict=True):
        torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-4)


@pytest.mark.skipif(not CUDA_NATIVE, reason="set CURATOR_TEST_CUDA=1 on a CUDA host with nvcc")
@pytest.mark.parametrize("cutoff_fn", ["polynomial", "cosine"])
def test_cuda_mtp_irregular_rows_and_edge_only(cutoff_fn, monkeypatch, cuda_guard):
    # Include a center without neighbors, several shorter than one warp and
    # one spanning multiple passes through the block. Ghost neighbors repeat.
    torch.manual_seed(142)
    lengths = torch.tensor([0, 1, 19, 47, 128, 179])
    n = len(lengths)
    types = torch.arange(n + 8) % 4
    centers = torch.repeat_interleave(torch.arange(n), lengths)
    neighbors = torch.randint(n, len(types), centers.shape)
    edges = torch.stack((centers, neighbors), dim=1)
    diff = torch.randn(len(edges), 3)
    diff[-2:] = torch.tensor([[0., 0., 0.], [5., 0., 0.]])
    model = MTP(cutoff=5., cutoff_fn=cutoff_fn, n_max=3, max_level=12,
                species=["Li", "O", "P", "Fe"], avg_num_neighbors=48.).requires_grad_(False)
    model.atomic_bias.normal_()
    atomic, features = model._reference_from_geometry(
        edges, diff.requires_grad_(), types, n, model.linear_coefficients, model.atomic_bias,
    )
    gradient, = torch.autograd.grad(atomic.sum(), diff)
    forces = torch.zeros(len(types), 3)
    forces.index_add_(0, centers, gradient)
    forces.index_add_(0, neighbors, -gradient)
    expected = (atomic.detach(), gradient, forces, features.detach())

    model.cuda()
    backend = _NativeMTPBackend()
    extension = backend._load_extension()
    basis = model.embeddings["radial"].basis
    ptr = torch.cat((torch.zeros(1, dtype=torch.long), lengths.cumsum(0)))
    args = (ptr.cuda(), centers.cuda(), neighbors.cuda(), diff.detach().cuda(), types.cuda(),
            basis.bessel_weights, model.linear_coefficients, model.atomic_bias, *backend._packed(model),
            n, model.cutoff, basis.prefactor, model.cutoff_power, model.avg_num_neighbors.item(),
            model.n_max, cutoff_fn == "cosine", ())

    def evaluate(fn, need_edge=True):
        return tuple(x.cpu() for x in fn(*args, need_edge))

    monkeypatch.setenv("CURATOR_MTP_SERIAL", "1")
    serial = evaluate(extension.evaluate_edges)
    serial_energy = evaluate(extension.evaluate, False)
    monkeypatch.delenv("CURATOR_MTP_SERIAL")
    previous = torch.get_deterministic_debug_mode()
    try:
        torch.set_deterministic_debug_mode("error")
        deterministic = evaluate(extension.evaluate_edges)
        torch.testing.assert_close(deterministic, serial, rtol=0., atol=0.)
        torch.testing.assert_close(evaluate(extension.evaluate, False), serial_energy, rtol=0., atol=0.)
        torch.set_deterministic_debug_mode("default")
        energy, edge, force, invariants = evaluate(extension.evaluate, False)
        assert edge.numel() == force.numel() == 0
        torch.testing.assert_close((energy, invariants), (expected[0], expected[3]), atol=1e-5, rtol=1e-4)
        for fn, targets in ((extension.evaluate_edges, expected[:2]), (extension.evaluate, expected)):
            torch.testing.assert_close(evaluate(fn), targets, atol=1e-5, rtol=1e-4)
    finally:
        torch.set_deterministic_debug_mode(previous)


@pytest.mark.skipif(not CUDA_NATIVE, reason="set CURATOR_TEST_CUDA=1 on a CUDA host with nvcc")
@pytest.mark.parametrize("active,capacity", [(0, 1), (2, 139)])
def test_cuda_mtp_inactive_csr_tail(active, capacity, monkeypatch, cuda_guard):
    torch.manual_seed(91)
    model = _model("native").representation.requires_grad_(False).cuda()
    backend = _NativeMTPBackend()
    extension = backend._load_extension()
    basis = model.embeddings["radial"].basis
    ptr = torch.tensor([0, active], device="cuda")
    types = torch.tensor([0, 1], device="cuda")
    centers = torch.full((capacity,), 999999, device="cuda", dtype=torch.long)
    neighbors = centers.clone()
    diff = torch.full((capacity, 3), float("nan"), device="cuda")
    centers[:active], neighbors[:active] = 0, 1
    diff[:active] = torch.randn(active, 3, device="cuda")
    args = (types, basis.bessel_weights, model.linear_coefficients, model.atomic_bias,
            *backend._packed(model), 1, model.cutoff, basis.prefactor, model.cutoff_power,
            model.avg_num_neighbors.item(), model.n_max, model.cutoff_fn_name == "cosine")

    # Both geometry and the upstream edge derivative have a poisoned tail.
    def run(fn, length, backward):
        upstream = (diff.new_ones(1), diff[:length], diff.new_ones(2, 3),
                    diff.new_empty(0)) if backward else ()
        result = fn(ptr, centers[:length], neighbors[:length], diff[:length], *args, upstream, True)
        return [x.cpu() for x in result]

    for serial in ("1", "0"):
        monkeypatch.setenv("CURATOR_MTP_SERIAL", serial)
        for fn, backward in ((extension.evaluate_edges, False), (extension.evaluate, False),
                             (extension.evaluate, True)):
            expected = run(fn, active, backward)
            padded = run(fn, capacity, backward)
            index = 0 if backward else 1
            assert padded[index].shape == (capacity, 3)
            assert torch.count_nonzero(padded[index][active:]) == 0
            padded[index] = padded[index][:active]
            torch.testing.assert_close(padded, expected, atol=1e-5, rtol=1e-4)
