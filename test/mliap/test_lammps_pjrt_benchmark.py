"""Exercise the two LAMMPS benchmark paths without launching a simulator."""

from functools import partial
from subprocess import CompletedProcess
from types import SimpleNamespace

import pytest

from benchmarks import lammps_pjrt as bench


@pytest.fixture
def args(tmp_path, monkeypatch):
    monkeypatch.setattr(bench.subprocess, "run", fake_lammps)
    return SimpleNamespace(output=tmp_path, kokkos=tmp_path / "kk", pjrt=tmp_path / "pjrt",
                           replicate=(1, 1, 1), elements=["H"], tilt=None, skin=0.5,
                           rebuild=False, timestep=1e-4, warmup=2, blocks=2, steps=8,
                           transfers="cuda_stream")


def fake_lammps(command, *, cwd, stdout, replace=None, **kwargs):
    if "-k" in command:
        log = "Curator selected backend: jax\n  attributes: full, newton on, kokkos_device\n"
        stdout.write("CURATOR_CAPACITY 4 64 1\nCURATOR_GPU 0.12.1 0.12.1 Test device\n")
    else:
        log = "Curator selected backend: pjrt (float32 cutoff 5 max_atoms 4 max_edges 64 transfers cuda_stream)\n"
    # The pre no blocks print cumulative totals, including the warmup.
    rebuild = "neigh_modify every 1 delay 0 check no" in (cwd / "in.lammps").read_text()
    counts = [0, 2, 10, 18] if rebuild else [0, 1, 2, 4]
    for steps, seconds, builds in zip([0, 2, 8, 8], [.001, 10., .02, .06], counts):
        log += f"Loop time of {seconds} on 1 procs for {steps} steps with 2 atoms\n"
        log += f"Neighbor list builds = {builds}\n"
        log += "Dangerous builds not checked\n" if rebuild else f"Dangerous builds = {builds // 2}\n"
        if steps == 0:
            log += "CURATOR_SETUP 3.4\nCURATOR_initial -2.5 100\n"
    log += "CURATOR_final -2.6 105\n"
    (cwd / "log.lammps").write_text(log.replace(*replace) if replace else log)
    return CompletedProcess(command, 0)


@pytest.mark.parametrize("backend,rebuild", [("kokkos", False), ("pjrt", False), ("pjrt", True)])
def test_continuous_md(args, backend, rebuild):
    args.rebuild = rebuild
    result = bench.run(args, backend, 0)
    script = (args.output / f"00-{backend}" / "in.lammps").read_text()
    assert ("pair_style curator/pjrt\n" if backend == "pjrt" else "pair_style curator\n") in script
    assert "thermo 0\n" in script
    assert script.count("id type xu yu zu fx fy fz") == 2
    assert script.count("run 8 pre no") == 2
    assert script.index("initial.dump") < script.index("run 8") < script.index("final.dump")
    assert result["capacity"] == [4, 64]
    assert result["neighbor_builds"] == ([8, 8] if rebuild else [1, 2])
    assert result["dangerous_builds"] == (None if rebuild else [1, 1])
    assert result["loop_s"] == [.02, .06]
    assert result["steps_per_s"] == pytest.approx(200)
    if backend == "pjrt":
        assert result["transfers"] == "cuda_stream"


@pytest.mark.parametrize("rebuild,before,after,error", [
    (False, "cuda_stream", "pjrt_host", "transfers"),
    (False, "8 steps", "9 steps", "run lengths"),
    (False, "time of 0.02", "time of nan", "loop time"),
    (False, "SETUP 3.4", "SETUP inf", "loop time"),
    (False, "-2.6 105", "-2.6 inf", "thermodynamic"),
    (False, "builds = 4", "builds = 0", "cumulative"),
    (True, "builds = 18", "builds = 17", "rebuild per step"),
])
def test_invalid_log(args, monkeypatch, rebuild, before, after, error):
    args.rebuild = rebuild
    monkeypatch.setattr(bench.subprocess, "run", partial(fake_lammps, replace=(before, after)))
    with pytest.raises(ValueError, match=error):
        bench.run(args, "pjrt", 0)


_DUMP = """ITEM: TIMESTEP
{step}
ITEM: NUMBER OF ATOMS
2
ITEM: BOX BOUNDS pp pp pp
0 5
0 5
0 5
ITEM: ATOMS id type xu yu zu fx fy fz
1 1 1 2 3 {fx} 0 0
2 1 2 3 4 -1 0 0
"""


@pytest.mark.parametrize("error", [None, "energy_eV", "pressure_bar", "force", "nonfinite"])
def test_initial_agreement_and_final_drift(args, error):
    pair = {name: bench.run(args, name, 0) for name in ("kokkos", "pjrt")}
    for name in pair:
        folder = args.output / f"00-{name}"
        fx = {"force": 2, "nonfinite": "nan"}.get(error, 1) if name == "pjrt" else 1
        (folder / "initial.dump").write_text(_DUMP.format(step=0, fx=fx))
        (folder / "final.dump").write_text(_DUMP.format(step=18, fx=3 if name == "pjrt" else 1))
    if error in ("pressure_bar", "energy_eV"):
        pair["pjrt"]["initial"][error] += 1000
    if error:
        with pytest.raises(AssertionError if error in ("force", "pressure_bar") else ValueError):
            bench.compare(args, 0, pair, "float32")
    else:
        result = bench.compare(args, 0, pair, "float32")
        assert result["initial"]["max_force_eV_A"] == 0
        assert result["final"]["max_force_eV_A"] == 2
