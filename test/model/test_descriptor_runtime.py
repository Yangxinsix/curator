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
    assert graph.geometry(0)[0, 0] == pytest.approx(1.05)
    assert graph.geometry(1)[0, 0] == pytest.approx(.95)
    torch.testing.assert_close(graph.geometry(0), graph.geometry(2))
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
    diff = graph.geometry(1)
    raw = runtime.bind_reference(rep, graph)(diff)
    energy, force, virial, pressure = runtime.outputs(
        raw, diff, scale, shifts[graph.types], "pressure", graph.volume,
    )
    expected = model({
        p.Z: torch.tensor([8, 1]), p.edge_idx: graph.edge, p.edge_diff: diff,
        p.n_atoms: torch.tensor([2]),
    })
    torch.testing.assert_close(energy, expected[p.energy].squeeze())
    torch.testing.assert_close(force, expected[p.forces])
    torch.testing.assert_close(virial.flatten()[[0, 4, 8, 5, 2, 1]], expected[p.virial].squeeze())
    assert pressure == pytest.approx(expected[p.virial][0, :3].mean().item() / graph.volume / units.bar)


@pytest.mark.parametrize("kind", [MTP, NEP])
def test_cli_reuses_native_arguments_and_times_all_modes(monkeypatch, tmp_path, kind):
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

    def evaluate(ptr, centers, neighbors, diff, types, *args):
        assert args[-2:] == ((), True)
        assert types.tolist() == [1, 0]
        assert len(args) == (14 if kind is MTP else 11)
        calls.append((ptr.data_ptr(), centers.data_ptr(), neighbors.data_ptr()))
        return reference(diff)

    kernel = SimpleNamespace(evaluate=evaluate)
    if kind is MTP:
        backend = runtime.mtp_backend._NATIVE_BACKEND
        monkeypatch.setattr(backend, "_load_extension", lambda: kernel)
        monkeypatch.setattr(backend, "support_reason", lambda *_: "")
    else:
        monkeypatch.setattr(runtime.nep_backend, "_support_reason", lambda *_: "")
        monkeypatch.setattr(runtime.nep_backend, "_compile_extension", lambda: kernel)
    monkeypatch.setattr(sys, "argv", ["runtime", str(path), str(trajectory), "--steps", "3",
                                    "--warmup", "1", "--frames", "2", "--output", str(output)])
    runtime.main()
    assert len(calls) == 2 + 3 * (1 + 3) and len(set(calls)) == 1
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
