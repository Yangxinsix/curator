"""Run NEP's analytic CUDA row math against PyTorch on a CPU or a guarded GPU."""
import ctypes
import gc
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest
import torch

from curator.data import properties as p
from curator.layer import GradientOutput
from curator.model import nep_backend
from curator.model.nep import NEP


@pytest.fixture(scope="module")
def host_probe(tmp_path_factory):
    compiler = shutil.which("c++")
    if not compiler or sys.platform == "win32":
        pytest.skip("NEP numerical probe requires a POSIX C++ compiler")
    out = tmp_path_factory.mktemp("nep") / "probe.so"
    subprocess.run([
        compiler, "-std=c++17", "-shared", "-fPIC", "-O2", "-o", str(out),
        "-I", str(Path(__file__).parents[2] / "curator/native"),
        str(Path(__file__).with_name("nep_math_probe.cpp")),
    ], check=True)
    probe = ctypes.CDLL(str(out)).probe
    probe.restype = None
    probe.argtypes = ([ctypes.c_int] * 8 + [ctypes.c_float] * 3 +
                      [ctypes.c_bool] * 3 + [ctypes.c_void_p] * 10)
    return HostProbe(probe)


class HostProbe:
    def __init__(self, probe):
        self.probe = probe

    def evaluate(self, rows, centers, neighbors, diff, types, weights, num_local,
                 cutoff, angular_cutoff, avg, degree, q222, q1111, typewise, upstream, need_edge):
        def ptrs(values, count):
            return (ctypes.c_void_p * count)(*(t.data_ptr() for t in values))

        assert all(t.is_contiguous() and t.device.type == "cpu" and t.dtype == torch.float32
                   for t in (diff, *weights, *upstream))
        elements, hidden = weights[5].shape
        atomic = diff.new_empty(num_local)
        features = diff.new_empty(num_local, hidden)
        edge = diff.new_empty(len(diff) if need_edge else 0, 3)
        grads = [torch.zeros_like(t) for t in weights[:-1]] if upstream else []
        self.probe(
            elements, weights[0].shape[1], weights[1].shape[1], weights[0].shape[2],
            weights[1].shape[2], degree, hidden, num_local, cutoff, angular_cutoff, avg,
            q222, q1111, typewise, rows.data_ptr(), neighbors.data_ptr(), diff.data_ptr(),
            types.data_ptr(), ptrs(weights, 8), ptrs(upstream, 4), ptrs(grads, 7),
            atomic.data_ptr(), features.data_ptr(), edge.data_ptr(),
        )
        if upstream:
            return [edge, *grads]
        forces = diff.new_zeros(len(types), 3)
        if need_edge:
            forces.index_add_(0, centers, edge)
            forces.index_add_(0, neighbors, -edge)
        return atomic, edge, forces, features


def _model(backend, degree=4, typewise=False, mode="joint"):
    torch.manual_seed(74)
    dimensions = {} if mode == "skin_default" else dict(
        n_max_radial=3, n_max_angular=2, basis_size_radial=5,
        basis_size_angular={"skin_shared": 5, "skin_long_angular": 7}.get(mode, 3),
    )
    return NEP(
        species=["Si", "O"], avg_num_neighbors=3., cutoff=3. if mode == "skin" else 4.,
        angular_cutoff=4. if mode.startswith("skin") else 3.,
        num_neurons=8, l_max=degree, include_q_222=degree >= 2, include_q_1111=degree != 2,
        typewise_network=typewise, inference_backend=backend, **dimensions,
    )


def _data(device="cpu", *, empty=False):
    # Unsorted rows, repeated neighbor images, ghost 4, isolated center 3,
    # exact zeros, separate radial/angular cutoffs and an inactive padded edge.
    edges = torch.tensor([
        [1, 0], [0, 2], [0, 1], [1, 2], [2, 1], [0, 4],
        [1, 4], [1, 2], [2, 2], [1, 0], [2, 4],
    ], device=device)
    diff = torch.tensor([
        [1.2, .1, .3], [-.5, 1.5, .2], [-1.2, -.1, -.3], [-1.7, 1.4, .2],
        [1.7, -1.4, -.2], [3.9, 0, 0], [4., 0, 0], [4.1, 0, 0],
        [0., 0, 0], [3., 0., 0.], [1., .3, .1],
    ], device=device)
    if empty:
        edges, diff = edges[:0], diff[:0]
    return {
        p.Z: torch.tensor([14, 8, 14, 8, 8], device=device),
        p.n_atoms: torch.tensor([3, 1], device=device),
        p.image_idx: torch.tensor([0, 0, 0, 1], device=device),
        p.positions: torch.zeros(5, 3, device=device),
        p.edge_idx: edges, p.edge_diff: diff.requires_grad_(),
        "edge_mask": torch.arange(len(edges), device=device) < 10,
        "node_mask": torch.tensor([True, True, True, False], device=device),
    }


def _step(model, mode, device="cpu"):
    batch = _data(device, empty=mode == "empty")
    if mode.startswith("skin"):
        # Center 0 starts with three edges. After this extension it has a
        # mixed warp, an inactive warp, then a live ghost at local edge 64.
        extra = torch.tensor([[0, 4]], device=device).repeat(62, 1)
        deltas = torch.tensor([[4.3, 0., 0.]], device=device).repeat(62, 1)
        deltas[-1, 0] = 3.4
        batch[p.edge_idx] = torch.cat((batch[p.edge_idx], extra))
        batch[p.edge_diff] = torch.cat((batch[p.edge_diff].detach(), deltas)).requires_grad_()
        batch["edge_mask"] = torch.cat((batch["edge_mask"], torch.ones(62, dtype=torch.bool, device=device)))
    diff = batch[p.edge_diff]
    model.compute_edge_derivatives = mode != "energy"
    if mode == "energy" or (mode == "no_edge_grad" and model.inference_backend == "native"):
        diff.requires_grad_(False)
    result = model(batch, n_local=4)
    values = [result[p.energy], result[p.atomic_energy], result[p.node_feat]]
    loss = (result[p.energy] - 0.3).square().mean()
    if mode == "energy":
        assert p.precomputed_edge_energy_gradient not in result and p.precomputed_forces not in result
    else:
        result = GradientOutput(compute_edge_forces=True, model_outputs=[p.forces, p.virial])(result)
        values.extend(result[k] for k in (p.forces, p.virial, p.edge_forces))
        force_loss = (result[p.forces] - .1).square().sum()
        hidden_loss = (result[p.node_feat] + .1).square().mean()
        if mode == "force":
            loss = force_loss
        elif mode == "hidden":
            loss = hidden_loss
        else:
            loss = loss + force_loss + hidden_loss + .1 * result[p.virial].square().sum()
    parameters = list(model.parameters())
    variables = list(parameters)
    if mode not in {"energy", "no_edge_grad"}:
        variables.append(diff)
    gradients = torch.autograd.grad(loss, variables, create_graph=mode == "higher", allow_unused=True)
    values.append(loss)
    values.extend(gradients)
    if mode == "higher":
        values.extend(torch.autograd.grad(gradients[0].sum(), (diff, model.hidden_weight)))
    if mode == "force":
        assert model.atomic_bias is variables[-2] and gradients[-2] is None
    if mode == "hidden":
        assert gradients[-2] is None and gradients[-3] is None
    optimizer = torch.optim.SGD(model.parameters(), lr=1.e-3)
    before = model.radial_coefficients.detach().clone()
    for param, grad in zip(parameters, gradients):
        param.grad = None if grad is None else grad.detach()
    optimizer.step()
    if mode != "empty":
        assert not torch.equal(before, model.radial_coefficients)
    return [x.detach().cpu() if x is not None else None for x in (*values, *parameters)]


def _compare(expected, actual):
    for reference, result in zip(expected, actual, strict=True):
        torch.testing.assert_close(result, reference, atol=1.e-5, rtol=1.e-4)


@pytest.mark.parametrize("degree,typewise,mode", [
    (1, False, "joint"), (2, True, "joint"), (3, False, "joint"), (4, True, "joint"),
    (4, False, "energy"), (3, True, "force"), (2, False, "hidden"),
    (4, False, "higher"), (3, True, "no_edge_grad"), (4, True, "empty"),
    (4, False, "skin"), (3, True, "skin_shared"),
    (4, True, "skin_long_angular"), (4, False, "skin_short_angular"), (4, False, "skin_default"),
])
def test_cpu_native_math_and_updates(monkeypatch, host_probe, degree, typewise, mode):
    expected = _step(_model("reference", degree, typewise, mode), mode)
    monkeypatch.setattr(nep_backend, "_support_reason", lambda *_: "")
    monkeypatch.setattr(nep_backend, "_compile_extension", lambda: host_probe)
    if mode != "higher":
        monkeypatch.setattr(NEP, "_reference_atomic_outputs", _unexpected_reference)
    _compare(expected, _step(_model("native", degree, typewise, mode), mode))


def _unexpected_reference(*args):
    raise AssertionError("ordinary NEP backward unexpectedly replayed the Torch model")


@pytest.mark.parametrize("degree,typewise,mode", [
    (4, True, "joint"), (4, False, "joint"), (3, False, "energy"),
    (2, True, "force"), (4, False, "empty"), (3, True, "no_edge_grad"),
    (4, False, "skin"), (3, True, "skin_shared"),
    (4, True, "skin_long_angular"), (4, False, "skin_short_angular"),
])
@pytest.mark.skipif(os.getenv("CURATOR_TEST_CUDA") != "1", reason="set CURATOR_TEST_CUDA=1 to enable")
def test_cuda_nep_current_stream(monkeypatch, cuda_guard, degree, typewise, mode):
    values = []
    for backend in ("reference", "native"):
        stream = torch.cuda.Stream()
        with torch.cuda.stream(stream):
            if backend == "native":
                monkeypatch.setattr(NEP, "_reference_atomic_outputs", _unexpected_reference)
            values.append(_step(_model(backend, degree, typewise, mode).cuda(), mode, "cuda"))
        stream.synchronize()
        gc.collect()
        torch.cuda.empty_cache()
    _compare(*values)


@pytest.mark.parametrize("overrides,error", [
    ({"l_max": 5}, "l_max"), ({"basis_size_angular": 16}, "basis functions"),
    ({"basis_size_radial": 16}, "basis functions"), ({"num_neurons": 129}, "neurons"),
])
def test_unsupported_native_capabilities_reported(overrides, error):
    model = NEP(species=["Si", "O"], inference_backend="native", **overrides)
    with pytest.raises(RuntimeError, match=error):
        model(_data(), n_local=4)


def test_auto_only_recovers_from_extension_load_failure(monkeypatch):
    model = _model("auto")
    monkeypatch.setattr(nep_backend, "_support_reason", lambda *_: "")

    def missing():
        raise OSError("missing compiler")

    monkeypatch.setattr(nep_backend, "_compile_extension", missing)
    with pytest.warns(RuntimeWarning, match="missing compiler"):
        actual = model(_data(), n_local=4)
    reference = _model("reference")(_data(), n_local=4)
    torch.testing.assert_close(actual[p.energy], reference[p.energy])
    with pytest.raises(RuntimeError, match="missing compiler"):
        model.set_inference_backend("native")(_data(), n_local=4)

    class BrokenKernel:
        @staticmethod
        def evaluate(*args):
            raise RuntimeError("kernel failure")

    monkeypatch.setattr(nep_backend, "_compile_extension", lambda: BrokenKernel)
    with pytest.raises(RuntimeError, match="kernel failure"):
        model.set_inference_backend("auto")(_data(), n_local=4)


def test_native_scripted_checkpoint_keeps_reference_path():
    model = _model("native").eval()
    legacy = _model("reference")
    legacy.load_state_dict(model.state_dict())
    expected = legacy(_data(), n_local=4)
    scripted = torch.jit.script(model)
    result = scripted(_data(), n_local=4)
    torch.testing.assert_close(result[p.energy], expected[p.energy])


@pytest.mark.parametrize("width,typewise,cutoff,angular_order", [
    (30, False, 3., 6), (65, True, 3., 6), (30, False, 4., 6), (30, False, 4., 2),
])
@pytest.mark.skipif(os.getenv("CURATOR_TEST_CUDA") != "1", reason="set CURATOR_TEST_CUDA=1 to enable")
def test_cuda_explicit_rows_readout(cuda_guard, width, typewise, cutoff, angular_order):
    # Three local atoms with rows ordered 2, 0, 1. Atom 1 is isolated.
    # Include a ghost, a split-cutoff edge, and an inactive skin edge.
    torch.manual_seed(91)
    model = NEP(species=["O", "Si"], avg_num_neighbors=2., cutoff=cutoff, angular_cutoff=4.,
                typewise_network=typewise, num_neurons=width, n_max_angular=angular_order)
    types = torch.tensor([0, 1, 1, 0])
    edges = torch.tensor([[2, 3], [2, 0], [2, 3], [0, 2], [0, 3]])
    diff = torch.tensor([[.3, .7, .5], [-1., -.3, .1], [4.1, 0., 0.],
                         [1., .3, -.1], [3.5, .1, .2]], requires_grad=True)
    weights = nep_backend._weights(model)
    energy, _ = model._reference_atomic_outputs(edges, diff, types, 3, *weights, model.avg_num_neighbors)
    grad, = torch.autograd.grad(energy.sum(), diff)
    kernel = nep_backend._compile_extension().evaluate_edges
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        offsets = torch.tensor([0, 3, 5], device="cuda", dtype=torch.int32)
        rows = torch.tensor([2, 0, 1], device="cuda", dtype=torch.int32)
        center, neighbor = edges.T.contiguous().to("cuda", torch.int32)
        result = kernel(offsets, rows, center, neighbor, diff.detach().cuda(), types.cuda(),
                        *(w.detach().contiguous().cuda() for w in weights), 3, cutoff, 4., 2.,
                        model.l_max, model.include_q_222, model.include_q_1111, typewise, True)
        assert len(result) == 6 and result[3].numel() == 0
        actual = result[0].cpu(), result[1].cpu()
        # The active CSR prefix ends on the device. The uninitialized tail
        # may hold out-of-range indices, including when an entire list is empty.
        invalid = torch.full((7,), 999999, device="cuda", dtype=torch.int32)
        padding = torch.full((7, 3), float("nan"), device="cuda")
        args = (types.cuda(), *(w.detach().contiguous().cuda() for w in weights),
                3, 3., 4., 2., model.l_max, model.include_q_222,
                model.include_q_1111, typewise, True)
        padded = kernel(torch.tensor([0, 3, 5, 5], device="cuda", dtype=torch.int32), rows,
                        torch.cat((center, invalid)), torch.cat((neighbor, invalid)),
                        torch.cat((diff.detach().cuda(), padding)), *args)
        torch.testing.assert_close(padded[0].cpu(), actual[0])
        torch.testing.assert_close(padded[1][:5].cpu(), actual[1])
        assert torch.count_nonzero(padded[1][5:].cpu()) == 0
        empty = kernel(torch.zeros(4, device="cuda", dtype=torch.int32), rows, invalid, invalid,
                       padding, *args)
        assert torch.isfinite(empty[0].cpu()).all() and torch.count_nonzero(empty[1].cpu()) == 0
    stream.synchronize()
    _compare((energy.detach(), grad), actual)
