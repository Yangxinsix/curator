"""CPU replay, fake CUDA events and real Torch geometry derivatives."""
import json
import os
import sys
from types import SimpleNamespace

import pytest
import torch
from ase import Atoms, units
from ase.io import write

from curator.data import properties as p
from curator.data.properties import HeadConfig
from curator.layer import GlobalRescaleShift, GradientOutput, PairwiseDistance
from curator.model import ACE, CACE, MTP, NEP, NeuralNetworkPotential
from curator.model.dpa4c import DPA4C
from scripts.benchmarks import descriptor_runtime as runtime


def _frames():
    a = Atoms("OH", positions=[[9.95, 1., 1.], [1., .7, 1.2]], cell=[10., 10., 10.], pbc=True)
    b = a.copy()
    b.positions[0, 0] = 0.05
    return [a, b]


_REPRESENTATIONS = (MTP, NEP, ACE, CACE, DPA4C)


def _representation(kind, **options):
    settings = {
        ACE: dict(n_max=2, l_max=1, correlation=2),
        CACE: dict(num_raw_radial=2, num_radial=2, l_max=2, embedding_dim=2, readout_hidden_features=[5]),
        DPA4C: dict(channels=8, n_radial=4, readout_hidden_features=[96, 96, 96]),
    }.get(kind, {})
    if kind is not DPA4C:
        settings["avg_num_neighbors"] = 2.
    return kind(species=["O", "H"], **{"cutoff": 3., **settings, **options})


def _model(kind):
    torch.manual_seed(96)
    rep = _representation(kind)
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


@pytest.mark.parametrize("kind", _REPRESENTATIONS)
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


@pytest.mark.parametrize("kind", _REPRESENTATIONS)
@pytest.mark.parametrize("count,neighbors", [(1, "exact"), (2, "exact"), (2, "full")])
def test_cli_uses_cdesc_arguments_and_times_all_modes(monkeypatch, tmp_path, kind, count, neighbors):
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
        if kind is not NEP:
            if kind is MTP:
                assert len(args) == 19 and args[-2:] == ((), True)
            elif kind is ACE:
                assert len(args) == 24 and args[15] == 2
            elif kind is CACE:
                assert len(args) == 26 and args[14] == 2
                assert args[-1].shape == (2, model.representation.descriptor_dim)
            else:
                assert len(args) == 26 and args[21] == 2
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
        if kind is CACE:
            return grad, None
        return [energy, grad] if kind is MTP else [energy, grad, None, None, None, None]

    def descriptor(_ptr, centers, neighbors, diff, types, *_):
        edge = torch.stack((centers, neighbors), 1)
        return model.representation._descriptor_from_geometry(edge, diff, types)

    kernel = SimpleNamespace(evaluate_edges=evaluate_edges, descriptor=descriptor,
                             geometry_backward_edges=evaluate_edges)
    if kind is not NEP:
        module = {MTP: runtime.mtp_backend, ACE: runtime.ace_backend, CACE: runtime.cace_backend,
                  DPA4C: runtime.dpa4c_backend}[kind]
        backend = module._NATIVE_BACKEND
        monkeypatch.setattr(backend, "_load_extension", lambda: kernel)
        monkeypatch.setattr(backend, "support_reason", lambda *_: "")
    else:
        monkeypatch.setattr(runtime.nep_backend, "_support_reason", lambda *_: "")
        monkeypatch.setattr(runtime.nep_backend, "_compile_extension", lambda: kernel)
    options = ["--neighbors", neighbors] if neighbors == "full" else []
    monkeypatch.setattr(sys, "argv", ["runtime", str(path), str(trajectory), "--steps", "3",
                                    "--warmup", "1", "--frames", str(count), "--output", str(output), *options])
    runtime.main()
    assert len(calls) == count + 3 * (1 + 3)
    if count == 1 or neighbors == "full":
        assert len(set(calls)) == 1  # reuse all three CSR arrays
    report = json.loads(output.read_text())
    assert report["neighbors"] == neighbors
    if neighbors == "full":
        assert report["skin_A"] == .3
    assert not any(report["max_abs_difference"].values())
    for result in report["results"].values():
        for frame in result["frames"]:
            assert frame["active_edges"] == frame["processed_edges"] == report["edges"] == 2
        for mode, measurements in result["timings"].items():
            assert measurements["cuda_event_ms"]["step"] == {"median": 3., "p95": 3.}
            assert (measurements["last_configurational_pressure_bar"] is None) == (mode != "pressure")


@pytest.mark.skipif(os.getenv("CURATOR_TEST_CUDA") != "1", reason="requires CUDA and nvcc")
@pytest.mark.parametrize("kind", [ACE, CACE, DPA4C])
def test_cuda_native_replay_matches_reference(kind, cuda_guard):
    rep = _model(kind).representation.requires_grad_(False)
    graph = runtime.prepare(_frames(), rep)
    expected = runtime.bind_reference(rep, graph)(graph.geometry(1))
    with torch.no_grad():
        graph, rep = graph.to(torch.device("cuda")), rep.cuda()
        actual = runtime.bind_native(rep, graph)(graph.geometry(1))
        for result, target in zip(actual, expected, strict=True):
            torch.testing.assert_close(result.cpu(), target, atol=3e-5, rtol=3e-5)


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


@pytest.mark.parametrize("kind", _REPRESENTATIONS)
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


@pytest.mark.parametrize("kind,options", [
    (MTP, {}), (MTP, {"cutoff_fn": "cosine"}), (ACE, {}), (CACE, {}), (DPA4C, {}),
    (NEP, {"angular_cutoff": 2.}), (NEP, {"cutoff": 2., "angular_cutoff": 3.}),
])
def test_full_csr_reuses_candidates_across_radial_and_angular_cutoffs(kind, options):
    # Isolated dimers at the inner cutoff, between cutoffs, at the outer
    # cutoff, and in the skin. Motion moves two dimers across a cutoff.
    torch.manual_seed(42)
    rep = _representation(kind, **options)
    pos = [[10. * i + x, 0., 0.] for i, r in enumerate((2., 2.5, 3., 3.125)) for x in (0., r)]
    first = Atoms("OH" * 4, positions=pos)
    second = first.copy()
    second.positions[1::2, 0] -= .125
    frames = [first, second]
    full = runtime.prepare(frames, rep, skin=.3, neighbors="full")
    exact = runtime.prepare(frames, rep, skin=.3)
    full_run = runtime.bind_reference(rep, full)
    exact_run = runtime.bind_reference(rep, exact)
    for step, active in enumerate((4, 6)):
        frame, compact = full.geometry(step), exact.geometry(step)
        assert frame.rows is full.rows and frame.centers is full.centers and frame.neighbors is full.neighbors
        counts = runtime.edge_counts(frame, rep)
        assert counts["processed_edges"] == 8
        assert counts["active_edges"] == len(compact.diff) == active
        assert counts["radial_edges"] == (active if rep.cutoff == 3. else 2 * step)
        if kind is NEP:
            assert counts["angular_edges"] == (active if rep.angular_cutoff == 3. else 2 * step)
        energy, grad = full_run(frame)
        expected, expected_grad = exact_run(compact)
        keep = frame.diff.norm(dim=1) < 3.
        assert not grad[~keep].count_nonzero()
        assert grad[2:4].abs().sum() > 0  # Contribution from the longer cutoff.
        torch.testing.assert_close(energy, expected)
        torch.testing.assert_close(grad[keep], expected_grad)
        args = torch.tensor(1.5), torch.zeros(8), "virial", 0.
        torch.testing.assert_close(runtime.outputs((energy, grad), frame, *args),
                                   runtime.outputs((expected, expected_grad), compact, *args))


@pytest.mark.parametrize("kind", _REPRESENTATIONS)
@pytest.mark.parametrize("distance", [0., 3.1, 4.])
def test_full_csr_without_active_edges(kind, distance):
    rep = _model(kind).representation
    atoms = Atoms("OH", positions=[[0., 0., 0.], [distance, 0., 0.]])
    # Start with a real edge before bringing the atoms together. The native
    # neighbor search excludes coincident pairs from the initial graph.
    first = atoms.copy()
    if distance == 0.:
        first.positions[1, 0] = .125
    full = runtime.prepare([first, atoms], rep, neighbors="full")
    exact = runtime.prepare([atoms], rep, skin=.3)
    frame = full.geometry(1)
    assert len(frame.diff) == (0 if distance == 4. else 2)
    assert runtime.edge_counts(frame, rep)["active_edges"] == 0
    energy, grad = runtime.bind_reference(rep, full)(frame)
    expected, empty = runtime.bind_reference(rep, exact)(exact.geometry(0))
    torch.testing.assert_close(energy, expected)
    assert empty.shape == (0, 3)
    assert grad.shape == frame.diff.shape and not grad.count_nonzero()


def test_calibrated_edge_scatter_keeps_small_terms():
    frame = runtime.Frame(torch.tensor([0, 3, 3, 3]), torch.tensor([0, 0, 0]), torch.tensor([1, 1, 1]),
                          torch.tensor([[1., 0., 0.]]).expand(3, -1))
    values = torch.tensor([2. ** 24, 1., -(2. ** 24)])
    raw = values, values[:, None].expand(-1, 3)
    energy, force, virial, _ = runtime.outputs(raw, frame, torch.tensor(1.5), torch.zeros(3), "virial", 1.)
    assert energy.item() == 1.5
    assert force[:, 0].tolist() == [1.5, -1.5, 0.]
    assert virial[0].tolist() == [-1.5, -1.5, -1.5]


@pytest.mark.parametrize("kind", _REPRESENTATIONS)
def test_same_kernel_control_preserves_ghost_indices_and_edge_order(kind, monkeypatch):
    from scripts.benchmarks import descriptor_mliap as control

    def bind(rep, n, edge, diff, types):
        assert n == 2

        def kernel(frame, types):
            assert types.tolist() == [1, 0, 1]
            assert frame.rows.tolist() == [0, 1, 3]
            assert frame.centers.tolist() == [0, 1, 1]
            assert frame.neighbors.tolist() == [1, 2, 0]
            assert frame.rows.dtype == (torch.int32 if kind is NEP else torch.int64)
            return torch.tensor([1., .5]), frame.diff * 2

        return kernel

    monkeypatch.setattr(control, "bind_edge_kernel", bind)
    source = _model(kind)
    scale, shifts = runtime.energy_transform(source)
    wrapper = control.DescriptorMLIAP(source, ["H", "O"])
    batch = {p.Z: torch.tensor([8, 1, 8]), p.edge_idx: torch.tensor([[1, 2], [0, 1], [1, 0]]),
             p.edge_diff: torch.arange(9).float().view(3, 3)}
    result = wrapper._forward_model(batch, None, 2, 1, True)
    torch.testing.assert_close(result[p.atomic_energy], shifts[[1, 0]] + scale * torch.tensor([1., .5]))
    torch.testing.assert_close(result[p.edge_forces], batch[p.edge_diff] * 2 * scale)
    assert source.model_outputs != wrapper.model.model_outputs


def test_control_rejects_mismatched_weights_or_calibration(tmp_path):
    from curator.simulate.lammps_package import export_lammps_package
    from scripts.benchmarks.lammps_runtime import prepare

    model = _model(MTP)
    package = export_lammps_package(model, tmp_path / "package", backend="native_cuda")
    data = tmp_path / "atoms.data"
    data.touch()
    args = SimpleNamespace(data=data, directory=tmp_path, package=package, control=tmp_path / "model.pth",
                           mode="production", temperature=50., skin=.3, warmup=30, steps=100, windows=5,
                           timestep=.0002)
    module = model.output_modules[-1]
    module.shifts[0].shift.fill_(-3)
    torch.save(model, args.control)
    with pytest.raises(ValueError, match="differs"):
        prepare(args)
    torch.save(_model(MTP), args.control)
    script = prepare(args)
    assert "pair_style mliap unified" in script and "thermo 100" in script
    assert script.count("run 100 pre no") == 5 and script.count("fix integrate all nve") == 1


def test_lammps_summary_excludes_warmup_and_accounts_for_time_and_atoms(tmp_path):
    from scripts.benchmarks.lammps_runtime import summarize

    path = tmp_path / "log.lammps"
    lines = []
    for step, count, seconds in [(0, 10, 1.), (10, 100, .2), (110, 100, .3)]:
        lines += ["Step Temp PotEng KinEng TotEng Press", f"{step} 10 0 0 {step * .02} 1000",
                  f"{step+count} 10 0 0 {(step+count) * .02} 1000",
                  f"Loop time of {seconds} on 1 procs for {count} steps with 2 atoms",
                  "Pair | 0.1 | 0.1 | 0.1 | 0 | 35"]
    path.write_text("\n".join(lines))
    result = summarize(path, windows=2, steps=100, timestep=.001)
    assert result["median_ms"] == 2.5 and result["p95_ms"] == pytest.approx(2.95)
    assert result["section_medians_ms"]["Pair"] == 1.
    assert result["nve"]["samples"] == 4
    assert result["nve"]["temperature_K"] == dict(initial=10., final=10., min=10., max=10.)
    assert result["nve"]["max_delta_eV_per_atom"] == pytest.approx(2.1)
    assert result["nve"]["slope_eV_per_atom_ps"] == pytest.approx(10.)
    with pytest.raises(ValueError, match="Incomplete"):
        summarize(path, windows=3, steps=100, timestep=.001)
    path.write_text("\n".join(lines).replace("210 10 ", "210 nan "))
    with pytest.raises(ValueError, match="Non-finite"):
        summarize(path, windows=2, steps=100, timestep=.001)


def test_lammps_summary_checks_requested_protocol(tmp_path, monkeypatch):
    from scripts.benchmarks.lammps_runtime import main

    (tmp_path / "log.lammps").write_text(
        "Loop time of 1 on 1 procs for 20 steps with 2 atoms\n"
        "Loop time of 2 on 1 procs for 100 steps with 2 atoms\n")
    monkeypatch.setattr(sys, "argv", ["lammps_runtime", str(tmp_path), "summarize"])
    settings = dict(steps=100, windows=1, warmup=10, mode="drift", timestep=.001)
    path = tmp_path / "settings.json"
    path.write_text(json.dumps(settings))
    with pytest.raises(ValueError, match="warmup"):
        main()
    path.write_text(json.dumps(dict(settings, warmup=20)))
    with pytest.raises(ValueError, match="thermo"):
        main()


def test_drift_summaries_detect_close_periodic_and_coincident_atoms(tmp_path):
    from scripts.benchmarks.lammps_runtime import nve_input, summarize_contacts

    for name in ("model.json", "data"):
        (tmp_path / name).touch()
    inputs = tmp_path / "data", tmp_path / "model.json", ["Li"]
    assert "geometry.dump" in nve_input(*inputs, mode="drift")
    assert "geometry.dump" not in nve_input(*inputs, mode="production")

    def frame(step, x):
        return f"""ITEM: TIMESTEP
{step}
ITEM: NUMBER OF ATOMS
2
ITEM: BOX BOUNDS pp pp pp
0 10
0 10
0 10
ITEM: ATOMS id type x y z
1 1 0.01 0 0
2 1 {x} 0 0
"""

    path = tmp_path / "geometry.dump"
    path.write_text(frame(0, 4.))
    distant = summarize_contacts(path, atoms=2, cutoff=2., last_step=499)
    assert distant["minimum_distance_A"] is distant["step"] is None
    with pytest.raises(ValueError, match="Incomplete"):
        summarize_contacts(path, atoms=2, cutoff=2., last_step=500)
    path.write_text(frame(0, 4.) + frame(500, 9.99))
    close = summarize_contacts(path, atoms=2, cutoff=2., last_step=599)
    assert close["minimum_distance_A"] == pytest.approx(.02)
    assert close["step"] == 500 and close["samples"] == 2
    path.write_text(frame(0, .01))
    assert summarize_contacts(path, atoms=2, cutoff=2., last_step=1)["minimum_distance_A"] == 0.
