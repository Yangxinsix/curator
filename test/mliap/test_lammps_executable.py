"""End-to-end CPU checks for CURATOR_LAMMPS_EXECUTABLE built from interface/."""
import os
import subprocess

import numpy as np
import pytest
import torch
from ase import Atoms
from ase.io import read, write

from curator.commands.deploy import prepare_lammps_torchscript
from curator.data._data_reader import AseDataReader
from curator.layer import GlobalRescaleShift, GradientOutput, PairwiseDistance
from curator.model import NeuralNetworkPotential, Painn
from curator.simulate.core.context import SimContext
from curator.simulate.engines.lammps import LammpsEngine

EXECUTABLE = os.environ.get("CURATOR_LAMMPS_EXECUTABLE")
pytestmark = pytest.mark.skipif(not EXECUTABLE, reason="requires a CURATOR-enabled LAMMPS binary")


@pytest.fixture(autouse=True)
def cpu(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    monkeypatch.setenv("CURATOR_FORCE_CPU", "1")
    monkeypatch.setenv("CURATOR_ALLOW_CPU", "1")
    monkeypatch.setenv("OMP_NUM_THREADS", "1")
    if python_path := os.environ.get("CURATOR_LAMMPS_PYTHONPATH"):
        # The embedded interpreter can differ from the training environment.
        monkeypatch.setenv("PYTHONPATH", python_path)


@pytest.fixture
def model():
    torch.manual_seed(45)
    scale = GlobalRescaleShift()
    scale.scales[0].scale.fill_(1.73)
    scale.shifts[0].shift.fill_(-0.5)
    return NeuralNetworkPotential(
        Painn(1, 8, 4., num_basis=4), [PairwiseDistance()],
        [GradientOutput(model_outputs=["forces"]), scale],
    ).double().eval()


def _export(model, folder):
    script, _ = prepare_lammps_torchscript(model)
    script.save(str(folder / "raw.pt"), _extra_files={"cutoff": b"4.0"})
    return script


def _invoke(folder, atoms, *, package="raw.pt", mapping="14", newton="off", fail=None, atomic=True,
            stress=None, extra=""):
    write(folder / "system.data", atoms, format="lammps-data", specorder=["Si"], masses=True)
    atomic_output = "compute local_e all pe/atom pair" if atomic else ""
    column = "c_local_e" if atomic else ""
    if stress:
        atomic_output += f"\ncompute s all {stress} NULL pair"
        column += " " + " ".join(f"c_s[{k}]" for k in range(1, 7))
    (folder / "run.in").write_text(f"""units metal
atom_style atomic
boundary p p p
newton {newton}
read_data system.data
pair_style curator
pair_coeff * * {package} {mapping}
{extra}
compute q all pressure NULL pair
{atomic_output}
thermo_style custom step pe c_q[1] c_q[2] c_q[3] c_q[4] c_q[5] c_q[6] vol
thermo_modify format float %.16g
dump frames all custom 1 dump id fx fy fz {column}
dump_modify frames sort id format float %.16g
run 0
""")
    result = subprocess.run([EXECUTABLE, "-in", "run.in"], cwd=folder, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True, timeout=90)
    if fail:
        assert result.returncode != 0 and fail in result.stdout, result.stdout
        return
    assert result.returncode == 0, result.stdout
    lines = result.stdout.splitlines()
    header = next(i for i, line in enumerate(lines) if "PotEng" in line and "Volume" in line)
    thermo = np.fromstring(lines[header + 1], sep=" ")
    values = np.loadtxt(folder / "dump", skiprows=9, ndmin=2)
    np.testing.assert_array_equal(values[:, 0], np.arange(1, len(atoms) + 1))
    # LAMMPS units metal, pressure in bar and volume in A^3.
    virial = thermo[2:8] * thermo[8] / 1.6021765e6
    if stress:
        np.testing.assert_allclose(-values[:, -6:].sum(axis=0) / 1.6021765e6, virial, atol=1e-10, rtol=0)
    return thermo[1], values[:, 1:4], virial, values[:, 4]


def _compare(actual, expected, *, atol=2e-10):
    energy, forces, virial, local_e = actual
    np.testing.assert_allclose(energy, expected["energy"].item(), atol=atol, rtol=0.)
    np.testing.assert_allclose(forces, expected["forces"].detach(), atol=atol, rtol=0.)
    np.testing.assert_allclose(virial, expected["virial"].detach().reshape(6)[[0, 1, 2, 5, 4, 3]],
                               atol=atol, rtol=0.)
    np.testing.assert_allclose(local_e, expected["atomic_energy"].detach().reshape(-1), atol=atol, rtol=0.)


@pytest.mark.parametrize("atoms", [
    Atoms("Si", positions=[[1, 1, 1]], cell=[12] * 3, pbc=True),
    Atoms("Si", positions=[[1, 1, 1]], cell=[3] * 3, pbc=True),
    Atoms("Si2", positions=[[.2, .1, .1], [8.85, .67, .82]], cell=[10] * 3, pbc=True),
], ids=["isolated", "self_images", "periodic_pair"])
def test_raw_package_observables(model, tmp_path, atoms):
    script = _export(model, tmp_path)
    expected = script(AseDataReader(cutoff=4., default_dtype=torch.double)(atoms))
    _compare(_invoke(tmp_path, atoms), expected)


def test_missing_virial_is_not_silent(model, tmp_path):
    # A historical E+F-only artifact, before deploy automatically supplied W.
    torch.jit.script(model).save(str(tmp_path / "raw.pt"), _extra_files={"cutoff": b"4.0"})
    atoms = Atoms("Si2", positions=[[1, 1, 1], [2, 2, 2]], cell=[12] * 3, pbc=True)
    _invoke(tmp_path, atoms, fail="Missing Curator output 'virial'", atomic=False)


def test_default_nve_uses_initial_velocity(model, tmp_path):
    _export(model, tmp_path)
    atoms = Atoms("Si", positions=[[1., 1., 1.]], cell=[12] * 3, pbc=True)
    atoms.set_velocities([[0.02, 0., 0.]])
    engine = LammpsEngine(model_path=tmp_path / "raw.pt", command=[EXECUTABLE],
                          outputs={"raw_dir": tmp_path / "md"})
    engine.setup(SimContext(atoms=atoms))
    engine.run(3)
    assert engine.ctx.step == 3
    frames = read(engine.dump_file, index=":", format="lammps-dump-text")
    assert len(frames) == 4
    from ase.units import fs
    np.testing.assert_allclose(frames[-1].positions - frames[0].positions,
                               atoms.get_velocities() * 3 * fs, atol=6e-6)


@pytest.mark.parametrize("backend", ["torchscript", "mliap", "native_cuda"])
def test_v1_pair_style_and_packaged_fallback(model, tmp_path, backend):
    from curator.model import MTP
    from curator.simulate.lammps_package import export_lammps_package

    if backend == "native_cuda":
        # A CPU launch of the native package must use exactly its bundled reference.
        model = NeuralNetworkPotential(
            MTP(cutoff=4., n_max=2, max_level=8, species=["Si"]),
            [PairwiseDistance()], [GradientOutput(), GlobalRescaleShift([dict(key="energy", scale_by=1.73, shift_by=-.32)])],
        ).float().eval()
    atoms = Atoms("Si2", positions=[[.2, .1, .1], [8.85, .67, .82]], cell=[10] * 3, pbc=True)
    manifest = export_lammps_package(model, tmp_path / "package", species=["Si"], backend=backend)
    dtype = next(model.parameters()).dtype
    expected = _export(model, tmp_path)(AseDataReader(cutoff=4., default_dtype=dtype)(atoms))
    stress = None if backend == "torchscript" else "stress/atom"
    result = _invoke(tmp_path, atoms, package=manifest, mapping="Si", newton="on", stress=stress)
    _compare(result, expected, atol=3e-5 if dtype == torch.float32 else 2e-9)


def test_cpp_package_contract_is_checked_before_evaluation(model, tmp_path):
    import json
    from curator.simulate.lammps_package import export_lammps_package

    atoms = Atoms("Si2", positions=[[1, 1, 1], [2, 2, 2]], cell=[12] * 3, pbc=True)
    manifest = export_lammps_package(model, tmp_path, species=["Si"], backend="torchscript")
    original = json.loads(manifest.read_text())
    _invoke(tmp_path, atoms, package=manifest, mapping="P", newton="on", fail="type order")
    _invoke(tmp_path, atoms, package=manifest, mapping="Si", newton="off", fail="newton pair on")
    for kind, reason in [("stress/atom", "per-atom virials"),
                         ("centroid/stress/atom", "centroid/stress/atom")]:
        _invoke(tmp_path, atoms, package=manifest, mapping="Si", newton="on", stress=kind, fail=reason)
    for extra in ("neigh_modify exclude type 1 1", "group some id 1\natom_modify first some\nneigh_modify include some"):
        _invoke(tmp_path, atoms, package=manifest, mapping="Si", newton="on",
                extra=extra, fail="full neighbor list")
    for overrides, error in [
        ({"version": 2}, "version"),
        ({"cutoff": 3.5}, "cutoff"),
        ({"capabilities": {"outputs": ["energy", "forces", "atomic_energy"]}}, "global virial"),
        ({"payload": {**original["payload"], "path": "../model.pt"}}, "inside the package"),
        ({"payload": {**original["payload"], "sha256": "a" * 64}}, "checksum mismatch"),
    ]:
        manifest.write_text(json.dumps({**original, **overrides}))
        _invoke(tmp_path, atoms, package=manifest, mapping="Si", newton="on", fail=error)
    manifest.write_text('{"version": 1, "version": 2}')
    _invoke(tmp_path, atoms, package=manifest, mapping="Si", newton="on", fail="Duplicate key")


@pytest.mark.parametrize("backend,fmt,name,target,overrides,error", [
    ("jax", "python", "model.npz", None, {}, "payload format"),
    ("jax", "npz", "model.NPZ", None, {}, "lowercase .npz"),
    ("jax", "npz", "model.npz", "model.pt", {}, "lowercase .npz"),
    ("jax", "npz", "model.pt", "model.npz", {}, "lowercase .npz"),
    ("jax", "npz", "model.npz", None, {"runtime": {"mpi": True}}, "compatible halo deployment"),
    ("jax", "npz", "model.npz", None, {"head": 0}, "selected head"),
    ("jax", "npz", "model.npz", None, {"ensemble_size": 2}, "single model"),
    ("jax", "npz", "model.npz", None,
     {"runtime": {"mpi": False, "uncertainty_bridge_required": True}}, "uncertainty"),
    ("jax", "npz", "model.npz", None,
     {"capabilities": {"outputs": ["energy", "forces", "charges"]}}, "Unsupported Curator JAX output"),
    ("mliap", "python", "model.npz", None, {}, "jax backend"),
    ("mliap", "python", "model.pkl", "model.npz", {}, "jax backend"),
    ("torchscript", "torchscript", "model.npz", None, {}, "jax backend"),
])
def test_cpp_rejects_inconsistent_npz_dispatch(tmp_path, backend, fmt, name, target, overrides, error):
    import hashlib
    import json

    # No JAX, Torch or pickle loader should be invoked for a malformed package.
    data = b"invalid payload"
    (tmp_path / (target or name)).write_bytes(data)
    if target:
        (tmp_path / name).symlink_to(target)
    manifest = {
        "schema": "curator.lammps.model", "version": 1, "backend": backend,
        "units": "metal", "cutoff": 3., "species": ["Si"], "runtime": {"mpi": False},
        "capabilities": {"outputs": ["energy", "forces"]},
        "payload": {"format": fmt, "path": name, "sha256": hashlib.sha256(data).hexdigest()},
        **overrides,
    }
    (tmp_path / "model.json").write_text(json.dumps(manifest))
    atoms = Atoms("Si", positions=[[1., 1., 1.]], cell=[12] * 3, pbc=True)
    _invoke(tmp_path, atoms, package="model.json", mapping="Si", newton="on", fail=error)


@pytest.mark.parametrize("name,error", [
    ("model.npz", "requires a model.json package"),
    ("model.mlirbc", "pair_style curator/pjrt"),
    ("model.MLIRBC", "pair_style curator/pjrt"),
])
def test_cpp_rejects_raw_jax_payload_before_torchscript(tmp_path, name, error):
    (tmp_path / name).write_bytes(b"invalid payload")
    atoms = Atoms("Si", positions=[[1., 1., 1.]], cell=[12] * 3, pbc=True)
    _invoke(tmp_path, atoms, package=name, fail=error)
    (tmp_path / "alias.pt").symlink_to(name)
    _invoke(tmp_path, atoms, package="alias.pt", fail=error)
