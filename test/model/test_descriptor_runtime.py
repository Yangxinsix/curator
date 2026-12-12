"""CPU replay, fake CUDA events and real Torch geometry derivatives."""
import json
import sys
from types import SimpleNamespace

import pytest
import torch
from ase import Atoms, units
from ase.io import write

from curator.data import properties as p
from curator.data.properties import HeadConfig
from curator.layer import GlobalRescaleShift, GradientOutput, PairwiseDistance
from curator.model import MTP, NEP, NeuralNetworkPotential
from scripts.benchmarks import descriptor_runtime as runtime


def _frames():
    a = Atoms("OH", positions=[[9.95, 1., 1.], [1., .7, 1.2]], cell=[10., 10., 10.], pbc=True)
    b = a.copy()
    b.positions[0, 0] = 0.05
    return [a, b]


def _model(kind):
    torch.manual_seed(96)
    rep = kind(species=["O", "H"], cutoff=3., avg_num_neighbors=2.)
    scale = GlobalRescaleShift([HeadConfig(
        p.energy, is_atomwise=True, atomwise_key=p.atomic_energy, reduction="sum",
        scale_by=2.5, shift_by=.3, per_species_shift={"H": .25, "O": -.7},
    )])
    return NeuralNetworkPotential(
        rep, [PairwiseDistance()], [GradientOutput(model_outputs=[p.forces, p.virial]), scale]
    ).eval()


def test_replay_wrap_and_skin(tmp_path):
    frames = _frames()
    rep = _model(MTP).representation
    graph = runtime.prepare(frames, rep)
    assert graph.skin == pytest.approx(.2)
    assert graph.rows.tolist() == [0, 1, 2]
    assert graph.geometry(0).diff[0, 0] == pytest.approx(1.05)
    assert graph.geometry(1).diff[0, 0] == pytest.approx(.95)
    torch.testing.assert_close(graph.geometry(0).diff, graph.geometry(2).diff)
    with pytest.raises(ValueError, match="skin"):
        runtime.prepare(frames, rep, .05)
    frames[1].cell *= 1.01
    with pytest.raises(ValueError, match="fixed"):
        runtime.prepare(frames, rep)
    path = tmp_path / "atoms.data"
    write(path, frames[0], format="lammps-data", specorder=["O", "H"])
    assert runtime.read_frames(path, 1, ["O", "H"])[0].get_chemical_symbols() == ["O", "H"]
    with pytest.raises(ValueError, match="specorder"):
        runtime.read_frames(path, 1, None)


@pytest.mark.parametrize("kind", [MTP, NEP])
def test_reference_replay_matches_calibrated_export(kind):
    model = _model(kind)
    rep = model.representation
    graph = runtime.prepare(_frames(), rep)
    scale, shifts = runtime.energy_transform(model)
    frame = graph.geometry(1)
    raw = runtime.bind_reference(rep, graph)(frame)
    energy, force, virial, pressure = runtime.outputs(
        raw, frame, scale, shifts[graph.types], "pressure", graph.volume,
    )
    expected = model({
        p.Z: torch.tensor([8, 1]), p.edge_idx: graph.edge, p.edge_diff: frame.diff,
        p.n_atoms: torch.tensor([2]),
    })
    assert energy.dtype == force.dtype == virial.dtype == torch.float64
    torch.testing.assert_close(energy.float(), expected[p.energy].squeeze())
    torch.testing.assert_close(force.float(), expected[p.forces])
    torch.testing.assert_close(virial.float().flatten()[[0, 4, 8, 5, 2, 1]], expected[p.virial].squeeze())
    assert pressure == pytest.approx(expected[p.virial][0, :3].mean().item() / graph.volume / units.bar)


@pytest.mark.parametrize("kind", [MTP, NEP])
@pytest.mark.parametrize("count", [1, 2])
def test_cli_uses_cdesc_arguments_and_times_all_modes(monkeypatch, tmp_path, kind, count):
    path = tmp_path / "model.pth"
    trajectory = tmp_path / "atoms.traj"
    output = tmp_path / "times.json"
    torch.save(_model(kind), path)
    write(trajectory, _frames())

    class Event:
        tick = 0

        def __init__(self, enable_timing):
            assert enable_timing

        def record(self):
            self.tick = Event.tick
            Event.tick += 1

        def elapsed_time(self, end):
            return end.tick - self.tick

    monkeypatch.setattr(runtime, "guard", lambda: (torch.device("cpu"), .45))
    monkeypatch.setattr(torch.cuda, "Event", Event)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda: "mock")
    for name in ("synchronize", "reset_peak_memory_stats", "max_memory_allocated",
                 "max_memory_reserved", "empty_cache"):
        monkeypatch.setattr(torch.cuda, name, lambda: 0)
    model = _model(kind)
    reference = runtime.bind_reference(model.representation, runtime.prepare(_frames(), model.representation))
    calls = []

    def evaluate_edges(*args):
        if kind is MTP:
            assert len(args) == 19 and args[-2:] == ((), True)
            ptr, centers, neighbors, diff, types = args[:5]
            assert ptr.tolist() == [0, 1, 2]
            assert ptr.dtype == centers.dtype == neighbors.dtype == torch.int64
        else:
            assert len(args) == 23 and args[-1] is True
            ptr, rows, centers, neighbors, diff, types = args[:6]
            assert ptr.tolist() == [0, 1] and rows.tolist() == [0, 1]
            assert ptr.dtype == rows.dtype == centers.dtype == neighbors.dtype == torch.int32
            assert args[12].shape == (1,)
        assert types.tolist() == [1, 0] and types.dtype == torch.int64
        assert diff.dtype == torch.float32
        calls.append((ptr.data_ptr(), centers.data_ptr(), neighbors.data_ptr()))
        energy, grad = reference(runtime.Frame(ptr, centers, neighbors, diff))
        return [energy, grad] if kind is MTP else [energy, grad, None, None, None, None]

    kernel = SimpleNamespace(evaluate_edges=evaluate_edges)
    if kind is MTP:
        backend = runtime.mtp_backend._NATIVE_BACKEND
        monkeypatch.setattr(backend, "_load_extension", lambda: kernel)
        monkeypatch.setattr(backend, "support_reason", lambda *_: "")
    else:
        monkeypatch.setattr(runtime.nep_backend, "_support_reason", lambda *_: "")
        monkeypatch.setattr(runtime.nep_backend, "_compile_extension", lambda: kernel)
    monkeypatch.setattr(sys, "argv", ["runtime", str(path), str(trajectory), "--steps", "3",
                                    "--warmup", "1", "--frames", str(count), "--output", str(output)])
    runtime.main()
    assert len(calls) == count + 3 * (1 + 3)
    if count == 1:
        assert len(set(calls)) == 1  # no skin or compaction
    report = json.loads(output.read_text())
    assert not any(report["max_abs_difference"].values())
    for result in report["results"].values():
        for mode, measurements in result["timings"].items():
            assert measurements["cuda_event_ms"]["step"] == {"median": 3., "p95": 3.}
            assert (measurements["last_configurational_pressure_bar"] is None) == (mode != "pressure")


def test_guard_respects_idle_device_and_memory_headroom(monkeypatch):
    monkeypatch.delenv("CURATOR_GPU_FRACTION", raising=False)
    monkeypatch.setattr(runtime.subprocess, "check_output",
                        lambda args, **kw: "24576,2048" if "gpu=" in args[1] else "")
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    fractions = []
    monkeypatch.setattr(torch.cuda, "set_per_process_memory_fraction", fractions.append)
    runtime.guard()
    assert fractions == [.45]
    monkeypatch.setenv("CURATOR_GPU_FRACTION", "0.2")
    runtime.guard()
    assert fractions[-1] == .2
    monkeypatch.setattr(runtime.subprocess, "check_output", lambda *args, **kw: "2347859")
    with pytest.raises(RuntimeError, match="idle"):
        runtime.guard()
    monkeypatch.setenv("CURATOR_GPU_FRACTION", ".6")
    with pytest.raises(ValueError, match="0.55"):
        runtime.guard()


@pytest.mark.parametrize("kind", [MTP, NEP])
def test_exact_compaction_preserves_empty_rows_and_cutoff(kind):
    first = Atoms("OHH", positions=[[0., 0., 0.], [3., 0., 0.], [4.25, 0., 0.]],
                  cell=[15., 15., 15.], pbc=True)
    second = first.copy()
    second.positions[1, 0] -= .1
    model = _model(kind)
    rep = model.representation
    graph = runtime.prepare([first, second], rep)
    scale, shifts = runtime.energy_transform(model)
    reference = runtime.bind_reference(rep, graph)
    for i, rows in enumerate(([0, 0, 1, 2], [0, 1, 3, 4])):
        frame = graph.geometry(i)
        assert frame.rows.tolist() == rows
        assert frame.diff.shape == (rows[-1], 3)
        assert frame.diff.norm(dim=1).max() < rep.cutoff
        raw = reference(frame)
        _, force, _, _ = runtime.outputs(raw, frame, scale, shifts[graph.types], "ef", graph.volume)
        # Independently build an exact graph directly for each frame.
        current = runtime.prepare([(first, second)[i]], rep)
        expected = model({p.Z: torch.tensor([8, 1, 1]), p.edge_idx: current.edge,
                          p.edge_diff: current.base_diff.float(), p.n_atoms: torch.tensor([3])})
        torch.testing.assert_close(force.float(), expected[p.forces])


def test_calibrated_edge_scatter_keeps_small_terms():
    frame = runtime.Frame(torch.tensor([0, 3, 3, 3]), torch.tensor([0, 0, 0]), torch.tensor([1, 1, 1]),
                          torch.tensor([[1., 0., 0.]]).expand(3, -1))
    values = torch.tensor([2. ** 24, 1., -(2. ** 24)])
    raw = values, values[:, None].expand(-1, 3)
    energy, force, virial, _ = runtime.outputs(raw, frame, torch.tensor(1.5), torch.zeros(3), "virial", 1.)
    assert energy.item() == 1.5
    assert force[:, 0].tolist() == [1.5, -1.5, 0.]
    assert virial[0].tolist() == [-1.5, -1.5, -1.5]
