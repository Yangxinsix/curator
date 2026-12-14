"""Pure host checks for the standalone multi-GPU LAMMPS acceptance driver."""
import json
from types import SimpleNamespace

import pytest

from scripts.benchmarks import lammps_multigpu as bench


def plan(tmp_path, monkeypatch, mode="both"):
    model = tmp_path / "model.json"
    model.write_text(json.dumps(dict(backend="native_cuda", payload=dict(format="cdesc"),
                                     runtime=dict(mpi=True, mpi_single_node=True),
                                     units="metal", species=["Si"], cutoff=4.0)))
    data = tmp_path / "box.data"
    data.touch()
    out = tmp_path / "run"
    args = ["--model", str(model), "--data", str(data), "--out", str(out), "--mode", mode,
            "--command", "mpirun -n {ranks} lmp -k on g {ranks}", "--windows", "3"]
    monkeypatch.setattr(bench.subprocess, "run", lambda *a, **kw: pytest.fail("must not launch"))
    assert bench.main(args) == 0
    return out, args


def test_plan_only_and_no_overwrite(tmp_path, monkeypatch):
    root, args = plan(tmp_path, monkeypatch)
    for ranks in (1, 2, 4):
        folder = root / f"r{ranks}"
        assert "3407 mom yes rot no dist gaussian loop all" in (folder / "nve/run.in").read_text()
        assert "atom_modify sort 2 " in (folder / "nve/run.in").read_text()
        assert f"processors {ranks} 1 1" in (folder / "migration/run.in").read_text()
        assert (folder / "scale/run.in").read_text().count("run 100 pre no") == 3
    with pytest.raises(FileExistsError):
        bench.main(args)
    with pytest.raises(ValueError, match="baseline"):
        bench.main(args + ["--ranks", "2", "4"])
    model = tmp_path / "model.json"
    model.write_text(json.dumps(dict(json.loads(model.read_text()), runtime={"mpi": False})))
    with pytest.raises(ValueError, match="Re-export"):
        bench.main(args)


def test_scaling_fixed_size_and_warmup(tmp_path, monkeypatch):
    root, _ = plan(tmp_path, monkeypatch, "scale")
    for ranks in (1, 2, 4):
        log = f"Curator selected backend: native_cuda\n{ranks} by 1 by 1 MPI processor grid\n"
        if ranks > 1:
            for i in range(ranks):
                log += f"Curator native_cuda MPI rank {i}/{ranks} Kokkos device 0 PCI 0000:0{i}:00.0 (gpu/aware off)\n"
        for elapsed in (900, 1, 4, 2):
            log += f"Loop time of {elapsed/ranks} on {ranks} procs for 100 steps with 250 atoms\n"
        path = root / f"r{ranks}/scale/log.lammps"
        path.write_text(log)
    report = bench.summarize(root)
    assert report["scale"][1]["p50_ms"] == 20
    assert report["scale"][4]["speedup"] == 4
    assert report["scale"][2]["efficiency"] == 1
    for replacement in (log.replace("250 atoms", "240 atoms"), log.replace("1.0 on", "nan on"),
                        log.replace("4 by", "2 by"), log.replace("native_cuda", "mliap"),
                        log.replace("0000:01", "0000:00"), log.replace("gpu/aware off", "gpu/aware on")):
        path.write_text(replacement)
        with pytest.raises(ValueError):
            bench.summarize(root)


def test_id_order_metal_units_thresholds_and_nan(tmp_path):
    cfg = SimpleNamespace(position_atol=1e-6, atol=1e-4, trajectory_atol=1e-3)
    dump = tmp_path / "atoms.dump"
    log = "Step PotEng c_q Volume\n"
    text = ""
    for step in (0, 1):
        log += f"{step} 2 1602176.5 0 0 0 0 0 1\n"
        text += (f"ITEM: TIMESTEP\n{step}\nITEM: NUMBER OF ATOMS\n2\nITEM: BOX BOUNDS pp pp pp\n"
                 f"0 1\n0 1\n0 1\nITEM: ATOMS {bench.COLUMNS}\n"
                 "2 1 0 0 0 0 0 0 0 3 2 1 1 0 0 0 0 0 0\n"
                 "1 1 0 0 0 0 0 0 0 1 2 3 1 -1602176.5 0 0 0 0 0\n")
    dump.write_text(text)
    ref = bench.frames(tmp_path, log, 1, 1)
    assert ref[0]["virial_eV"] == ref[0]["atomic_virial_eV"][:6] == [1, 0, 0, 0, 0, 0]
    assert ref[0]["forces_eV_per_A"] == [1, 2, 3, 3, 2, 1]
    test = bench.frames(tmp_path, log, 1, 1)
    test[0]["energy_eV"][0] += 1.9e-4  # normalized over two atoms
    test[1]["forces_eV_per_A"][0] += 9e-4
    assert bench.compare(ref, test, cfg)["passed"]
    test[0]["forces_eV_per_A"][0] += 2e-4
    result = bench.compare(ref, test, cfg)
    assert not result["passed"]
    assert result["max_abs"]["trajectory"]["forces_eV_per_A"] == pytest.approx(9e-4)
    dump.write_text(text.replace("-1602176.5", "nan"))
    with pytest.raises(ValueError, match="Bad atom"):
        bench.frames(tmp_path, log, 1, 1)
