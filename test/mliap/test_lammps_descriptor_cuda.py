"""Opt-in single-GPU regressions for native CDESC and ML-IAP writeback.

Set CURATOR_LAMMPS_EXECUTABLE and CURATOR_TEST_LAMMPS_CUDA=1. Run serially
on one available GPU. Only the lmp subprocess should open a CUDA context.
Set CURATOR_TEST_LAMMPS_MLIAP_CUDA=1 for builds with embedded Python.
"""
import json
import os
import re
import subprocess

import numpy as np
import pytest
from ase import Atoms
from ase.io import write
from ase.neighborlist import neighbor_list


EXECUTABLE = os.getenv("CURATOR_LAMMPS_EXECUTABLE")
pytestmark = pytest.mark.skipif(
    not EXECUTABLE or os.getenv("CURATOR_TEST_LAMMPS_CUDA") != "1" or os.getenv("CUDA_VISIBLE_DEVICES") == "",
    reason="requires CURATOR_TEST_LAMMPS_CUDA=1 and a CUDA-enabled CURATOR_LAMMPS_EXECUTABLE",
)
FAMILIES = ["mtp", "nep", "ace", "cace", "dpa4c"]
SPECIES = ["Si", "O"]  # LAMMPS and descriptor element indices are in opposite orders.
CUTOFF = 4.
BAR_A3_PER_EV = 1.6021765e6
INITIAL = Atoms("SiOSi", positions=[[1, 4, 4], [1.3, 8.6, 4.2], [22.6, 6.1, 5.2]], cell=[24] * 3, pbc=True)


def _model(family):
    import torch
    from curator.data.properties import HeadConfig
    from curator.layer import GlobalRescaleShift, GradientOutput, PairwiseDistance
    from curator.model import ACE, CACE, DPA4C, MTP, NEP, NeuralNetworkPotential

    options = dict(species=SPECIES, cutoff=CUTOFF, avg_num_neighbors=2.)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(19)
        if family == "mtp":
            rep = MTP(**options, n_max=2, max_level=8)
        elif family == "ace":
            rep = ACE(**options, n_max=2, l_max=2, correlation=3)
        elif family == "cace":
            rep = CACE(**options, num_raw_radial=3, num_radial=2, embedding_dim=2,
                       l_max=2, correlation=3, readout_hidden_features=[12, 8])
        elif family == "dpa4c":
            rep = DPA4C(species=SPECIES, cutoff=CUTOFF, channels=8, n_radial=4,
                        readout_hidden_features=[96, 96, 96])
        else:
            rep = NEP(**options, n_max_radial=2, n_max_angular=2, l_max=2,
                      angular_cutoff=3.7, num_neurons=8, typewise_network=True)
    scale = GlobalRescaleShift([HeadConfig(
        key="energy", is_atomwise=True, atomwise_key="atomic_energy", reduction="sum",
        scale_by=1.7, shift_by=.3, per_species_shift={"Si": -.5, "O": 1.2},
    )])
    gradient = GradientOutput(model_outputs=["forces", "virial"], compute_edge_forces=True)
    return NeuralNetworkPotential(rep, [PairwiseDistance()], [gradient, scale],
                                  model_outputs=["energy", "atomic_energy"]).float().eval()


def _reference(model, atoms):
    """Fresh exact ASE graph, CPU Torch model and an equal split of each edge virial."""
    import torch

    i, j, vectors = neighbor_list("ijD", atoms, CUTOFF)
    dtype = next(model.parameters()).dtype
    output = model({
        "n_atoms": torch.tensor([len(atoms)]), "atomic_numbers": torch.tensor(atoms.numbers),
        "positions": torch.tensor(atoms.positions, dtype=dtype),
        "_image_index": torch.zeros(len(atoms), dtype=torch.long),
        "_edge_index": torch.from_numpy(np.column_stack((i, j))).long(),
        "_edge_difference": torch.tensor(vectors, dtype=dtype),
    })
    grad = output["edge_forces"].detach().numpy()
    # LAMMPS order xx, yy, zz, xy, xz, yz.
    half = -.5 * vectors[:, [0, 1, 2, 0, 0, 1]] * grad[:, [0, 1, 2, 1, 2, 2]]
    local = np.zeros((len(atoms), 6))
    np.add.at(local, i, half)
    np.add.at(local, j, half)
    return len(i), {
        "energy": output["energy"].item(),
        "forces": output["forces"].detach().numpy(),
        "atomic_energy": output["atomic_energy"].detach().numpy().reshape(-1),
        "virial": output["virial"].detach().numpy().reshape(6)[[0, 1, 2, 5, 4, 3]],
        "atomic_virial": local,
    }


def _write_runs(folder, potential, runs):
    write(folder / "system.data", INITIAL, format="lammps-data", specorder=SPECIES, masses=True)
    script = f"""units metal
atom_style atomic
boundary p p p
newton on
read_data system.data
{potential}
neighbor 3.0 bin
neigh_modify every 1 delay 0 check yes
timestep 0.001
group moving id 3
compute q all pressure NULL pair
compute e all pe/atom pair
compute s all stress/atom NULL pair
thermo 1
thermo_style custom step pe c_q[1] c_q[2] c_q[3] c_q[4] c_q[5] c_q[6] vol
thermo_modify format float %.16g
"""
    for index, (change, steps) in enumerate(runs):
        script += f"""{change}
dump d all custom 1 frames.{index} id type x y z fx fy fz c_e c_s[1] c_s[2] c_s[3] c_s[4] c_s[5] c_s[6]
dump_modify d sort id first yes format float %.16g
run {steps}
undump d
"""
    (folder / "run.in").write_text(script)
    return [steps + 1 for _, steps in runs]


def _frames(folder, stdout, counts):
    lines = stdout.splitlines()
    headers = [i for i, line in enumerate(lines) if "PotEng" in line and "Volume" in line]
    assert len(headers) == len(counts), stdout
    for run, (header, count) in enumerate(zip(headers, counts)):
        frames = (folder / f"frames.{run}").read_text().split("ITEM: TIMESTEP\n")[1:]
        assert len(frames) == count
        for step, frame in enumerate(frames):
            thermo = np.fromstring(lines[header + 1 + step], sep=" ")
            rows = frame.splitlines()
            assert thermo.shape == (9,) and thermo[0] == int(rows[0])
            values = np.loadtxt(rows[8:])
            np.testing.assert_array_equal(values[:, 0], [1, 2, 3])
            actual = dict(energy=thermo[1], virial=thermo[2:8] * thermo[8] / BAR_A3_PER_EV,
                          forces=values[:, 5:8], atomic_energy=values[:, 8],
                          atomic_virial=-values[:, 9:15] / BAR_A3_PER_EV)
            yield run, step, int(rows[0]), values, actual


def _run_lammps(tmp_path, monkeypatch, family, mode, *, backend="native_cuda", fp64=False):
    env = dict(os.environ, CURATOR_DESC_NEIGHBORS=mode, CURATOR_DESC_REPORT_NEIGHBOR_STATS="1")
    fraction = float(env.get("CURATOR_CUDA_MEMORY_FRACTION", "0.55"))
    env["CURATOR_CUDA_MEMORY_FRACTION"] = str(min(fraction, 0.55))
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    import torch
    from curator.simulate.lammps_package import export_lammps_package

    model = _model(family)
    if fp64:
        model.double()
    if backend == "mliap" and (path := env.get("CURATOR_LAMMPS_PYTHONPATH")):
        env["PYTHONPATH"] = path
    export_lammps_package(model, tmp_path, species=SPECIES, backend=backend, reference_fallback=False)
    assert not torch.cuda.is_initialized()
    command = [EXECUTABLE, "-k", "on", "g", "1", "-sf", "kk", "-pk", "kokkos", "neigh", "half",
               "newton", "on", "-in", "run.in"]
    result = subprocess.run(command, cwd=tmp_path, env=env, text=True, timeout=90,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    assert result.returncode == 0, result.stdout
    assert f"Curator selected backend: {backend}" in result.stdout
    return model, result.stdout


@pytest.mark.skipif(os.getenv("CURATOR_TEST_LAMMPS_MLIAP_CUDA") != "1",
                    reason="requires a Kokkos build with ML-IAP Python support")
@pytest.mark.parametrize("fp64", [False, True])
def test_mliap_kokkos_force_writeback(tmp_path, monkeypatch, fp64):
    # Check global and per-atom virials, then force-only steps on frozen atoms.
    counts = _write_runs(tmp_path, "pair_style curator\npair_coeff * * model.json Si O", [("", 0)])
    with (tmp_path / "run.in").open("a") as script:
        script.write("""thermo_style custom step
run 2
write_dump all custom final.dump id fx fy fz modify sort id format float %.16g
""")
    model, stdout = _run_lammps(tmp_path, monkeypatch, "mtp", "exact", backend="mliap", fp64=fp64)
    frame, = _frames(tmp_path, stdout, counts)
    _, expected = _reference(model, INITIAL)
    tol = 2e-8 if fp64 else 3e-5
    for key, value in expected.items():
        np.testing.assert_allclose(frame[-1][key], value, rtol=tol, atol=tol, err_msg=key)
    forces = np.loadtxt(tmp_path / "final.dump", skiprows=9)[:, 1:]
    np.testing.assert_allclose(forces, expected["forces"], rtol=tol, atol=tol)


@pytest.mark.parametrize("family", FAMILIES)
def test_descriptor_hybrid_overlay(tmp_path, monkeypatch, family):
    # Establish the LJ term first, then load one native model on the same geometry.
    coefficients = "0.02 2.9"
    lj = f"pair_style lj/cut {CUTOFF}\npair_coeff * * {coefficients}"
    overlay = f"""pair_style hybrid/overlay curator lj/cut {CUTOFF}
pair_coeff * * curator model.json Si O
pair_coeff * * lj/cut {coefficients}"""
    counts = _write_runs(tmp_path, lj, [("", 0), (overlay, 0)])
    model, stdout = _run_lammps(tmp_path, monkeypatch, family, "exact")
    baseline, combined = [values for *_, values in _frames(tmp_path, stdout, counts)]
    _, expected = _reference(model, INITIAL)
    for key, value in expected.items():
        assert np.linalg.norm(baseline[key]) > 1e-4
        np.testing.assert_allclose(combined[key], value + baseline[key], atol=3e-5, rtol=3e-5,
                                   err_msg=key)


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("mode", ["exact", "full"])
def test_descriptor_cutoff_and_same_step_rebuild(tmp_path, monkeypatch, family, mode):
    # The moving atom crosses both cutoffs without moving half the skin. Each
    # following run 0 must rebuild, even at the same step and local atom count.
    runs = [
        ("fix sweep moving move linear -250 0 0 units box", 5),
        ("unfix sweep\nset atom 3 x 0.25", 0),
        ("set atom 3 type 2", 0),
        ("set atom 2 x 12 y 12 z 12\nset atom 3 x 1 y 16 z 18", 0),
        ("set atom 2 x 1.3 y 8.6 z 4.2\nset atom 3 x 22.6 y 6.1 z 5.2", 0),
    ]
    counts = _write_runs(tmp_path, "pair_style curator\npair_coeff * * model.json Si O", runs)
    model, stdout = _run_lammps(tmp_path, monkeypatch, family, mode)
    edge_counts = []
    for run, step, timestep, values, actual in _frames(tmp_path, stdout, counts):
        assert timestep == (5 if run else step)
        np.testing.assert_array_equal(values[:, 1], [1, 2, 2 if run >= 2 else 1])
        atoms = Atoms([SPECIES[int(t) - 1] for t in values[:, 1]], positions=values[:, 2:5],
                      cell=INITIAL.cell, pbc=True)
        edges, expected = _reference(model, atoms)
        edge_counts.append(edges)
        for key, reference in expected.items():
            np.testing.assert_allclose(actual[key], reference, atol=3.e-5, rtol=3.e-5,
                                       err_msg=f"run {run}, step {timestep}, {key}")
    # Zero physical edges with a populated skin and with an empty skin.
    assert edge_counts == [4, 4, 2, 2, 0, 0, 4, 4, 0, 4]
    records = [json.loads(line.split(" ", 1)[1]) for line in stdout.splitlines()
               if line.startswith("CURATOR_DESC_NEIGHBOR_STATS ")]
    assert len(records) == 1, stdout
    stats, = records
    assert stats["mode"] == stats["path"] == mode
    assert stats["global_rebuilds"] == len(counts)
    assert stats["full_edges"] == 6
    assert stats["processed_edges"] == (4 if mode == "exact" else 6)
    assert stats["full_skin_steps"] == (sum(counts) if mode == "full" else 0)
    assert stats["exact_compactions"] == (sum(counts) if mode == "exact" else 0)
    exact = (stats["min_exact_edges"], stats["max_exact_edges"], stats["exact_edges"])
    assert exact == ((0, 4, 4) if mode == "exact" else (None, None, None))


def _pressure_columns(name):
    return " ".join([f"c_{name}"] + [f"c_{name}[{i}]" for i in range(1, 7)])


def _pressure_rows(stdout, phase, columns, steps):
    lines = stdout.split(f"CURATOR_TEST {phase}\n", 1)[1].split("Loop time", 1)[0]
    rows = [line.split() for line in lines.splitlines() if len(line.split()) == columns
            and line.split()[0].isdigit()]
    values = np.asarray(rows, dtype=float)
    assert values.shape == (len(steps), columns), stdout
    assert np.isfinite(values).all()
    np.testing.assert_array_equal(values[:, 0], steps)
    return values


@pytest.mark.parametrize("family", ["mtp", "nep"])
def test_descriptor_device_pressure(tmp_path, monkeypatch, family):
    """Mixed requests, Nose-Hoover half-steps, same-step refreshes and uncompute."""
    write(tmp_path / "system.data", INITIAL, format="lammps-data", specorder=SPECIES, masses=True)
    h, d, conf = map(_pressure_columns, ("host", "device", "conf"))
    # Some LAMMPS versions schedule all energy and pressure computes at each
    # thermo output, even for a custom header. Leave steps between outputs
    # where FixNH is the only pressure consumer. Keep two consecutive such
    # steps to check that the next force evaluation invalidates the cache.
    (tmp_path / "run.in").write_text(f"""units metal
atom_style atomic
boundary p p p
newton on
read_data system.data
pair_style curator
pair_coeff * * model.json Si O
neighbor 0.4 bin
neigh_modify every 1 delay 0 check yes
timestep 0.0001
compute t all temp
compute host all pressure t
compute device all curator/pressure/kk t
compute conf all curator/pressure/kk NULL pair
thermo 1
thermo_style custom step {h} {d} {conf} vol
thermo_modify format float %.16g
velocity all create 10.0 437119 mom yes rot no dist gaussian
fix drift all nve
print "CURATOR_TEST mixed"
run 3
unfix drift
fix barostat all npt temp 10.0 10.0 0.1 iso 0.0 0.0 1.0
fix_modify barostat temp t press device
thermo 3
thermo_style custom step {d} {conf} vol
thermo_modify format float %.16g
print "CURATOR_TEST npt"
run 6
unfix barostat
print "CURATOR_TEST before"
run 0
thermo_style custom step {h} vol
thermo_modify format float %.16g
uncompute device
uncompute conf
print "CURATOR_TEST after"
run 0
""")
    monkeypatch.setenv("CURATOR_PRESSURE_TIMING", "1")
    model, stdout = _run_lammps(tmp_path, monkeypatch, family, "exact")
    mixed = _pressure_rows(stdout, "mixed", 23, [0, 1, 2, 3])
    np.testing.assert_allclose(mixed[:, 1:8], mixed[:, 8:15], atol=2e-6, rtol=2e-6)
    _, expected = _reference(model, INITIAL)
    np.testing.assert_allclose(mixed[0, 16:22] * mixed[0, -1] / BAR_A3_PER_EV,
                               expected["virial"], atol=3e-5, rtol=3e-5)
    assert np.linalg.norm(mixed[0, 16:22]) > 1e-4
    npt = _pressure_rows(stdout, "npt", 16, [3, 6, 9])
    for start in (1, 8):
        np.testing.assert_allclose(npt[:, start], npt[:, start + 1:start + 4].mean(axis=1),
                                   atol=1e-6, rtol=1e-6)
    before = _pressure_rows(stdout, "before", 16, [9])
    after = _pressure_rows(stdout, "after", 9, [9])
    np.testing.assert_allclose(before[:, :8], after[:, :8], atol=3e-5, rtol=3e-5)
    timing = re.search(r"refreshes=(\d+) deferred_copies=(\d+)", stdout)
    assert timing and int(timing[2]) >= 4, stdout
    # All scalar, vector and configurational consumers share one virial per
    # force call, including NPT steps without thermo output. The final run
    # after uncompute should add no refreshes.
    npt_evaluations = 1 + int(npt[-1, 0] - npt[0, 0])
    assert int(timing[1]) == len(mixed) + npt_evaluations + len(before)
