"""Optional CPU integration checks for packaged ML-IAP uncertainty outputs."""
from copy import deepcopy
import subprocess

import numpy as np
import pytest
import torch
from ase import Atoms
from ase.io import read, write

from curator.data import AseDataReader
from curator.model import EnsembleModel
from curator.simulate.lammps_package import export_lammps_package, read_manifest
from test_lammps_executable import EXECUTABLE, cpu, model, pytestmark  # noqa: F401
from test_ensemble_ghosts import make_ensemble

SCALARS = ("energy_min", "energy_max", "energy_var", "energy_sd", "force_var", "force_sd")
PER_ATOM = ("atomic_energy_sd", "force_sd_per_atom")
SPECIES = ["Si", "O"]


@pytest.fixture
def exported(model, tmp_path):
    other = deepcopy(model)
    with torch.no_grad():
        other.representation.atom_embedding.weight.mul_(1.4)
    ensemble = EnsembleModel([model, other], per_atom_uncertainty=True)
    return _export(ensemble, tmp_path)


def _export(ensemble, tmp_path):
    path = export_lammps_package(
        ensemble, tmp_path, species=SPECIES, backend="mliap", uncertainty_spec={"method": "ensemble"}
    )
    info = read_manifest(path)
    assert info["ensemble_size"] == 2
    assert set(info["capabilities"]["scalar_uncertainty"]) == set(SCALARS)
    assert set(info["capabilities"]["per_atom_uncertainty"]) == set(PER_ATOM)
    return torch.load(path.parent / info["payload"]["path"], map_location="cpu", weights_only=False)


def _run(folder, atoms, steps, per_atom=PER_ATOM):
    write(folder / "system.data", atoms, format="lammps-data", specorder=SPECIES, masses=True)
    scalars = "\n".join(f"compute s{i} all uncertainty {key}" for i, key in enumerate(SCALARS))
    arrays = "\n".join(f"compute {key} all uncertainty/atom {key}" for key in per_atom)
    (folder / "run.in").write_text(f"""units metal
atom_style atomic
boundary p p p
newton on
read_data system.data
pair_style curator
pair_coeff * * model.json Si O
{scalars}
{arrays}
group moving id 1
fix move1 moving move linear 150 20 0 units box
thermo 1
thermo_style custom step {" ".join(f"c_s{i}" for i in range(len(SCALARS)))}
thermo_modify format float %.16g
dump frames all custom 1 dump id type x y z {" ".join(f"c_{key}" for key in per_atom)}
dump_modify frames sort id format float %.16g
run {steps}
""")
    return subprocess.run([EXECUTABLE, "-in", "run.in"], cwd=folder, stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT, text=True, timeout=90)


@pytest.mark.parametrize(("atoms", "steps"), [
    (Atoms("Si", positions=[[6, 6, 6]], cell=[12] * 3, pbc=True), 0),
    (Atoms("SiO", positions=[[.3, 2, 2], [10.6, 2.7, 2.25]], cell=[12] * 3, pbc=True), 3),
], ids=["isolated", "moving_periodic_pair"])
def test_ensemble_uncertainties_match_exported_torch(exported, tmp_path, atoms, steps):
    _check_ensemble(exported, tmp_path, atoms, steps)


@pytest.mark.parametrize("family", ["mtp", "nep"])
def test_descriptor_ensemble_moving_periodic_pair(family, tmp_path):
    exported = _export(make_ensemble(family), tmp_path)
    atoms = Atoms("SiO", positions=[[.3, 2, 2], [10.6, 2.7, 2.25]], cell=[12] * 3, pbc=True)
    _check_ensemble(exported, tmp_path, atoms, 3)


def _check_ensemble(exported, tmp_path, atoms, steps):
    result = _run(tmp_path, atoms, steps)
    assert result.returncode == 0, result.stdout
    lines = result.stdout.splitlines()
    header = next(i for i, line in enumerate(lines) if "Step" in line and "c_s0" in line)
    thermo = np.loadtxt(lines[header + 1:header + steps + 2], ndmin=2)
    np.testing.assert_array_equal(thermo[:, 0], np.arange(steps + 1))
    frames = read(tmp_path / "dump", index=":", format="lammps-dump-text", specorder=SPECIES)
    assert len(frames) == steps + 1
    reader = AseDataReader(cutoff=2 * exported.rcutfac, default_dtype=torch.double)
    for step, frame in enumerate(frames):
        assert frame.info["timestep"] == step
        np.testing.assert_array_equal(frame.numbers, atoms.numbers)
        # Rebuild a fresh ASE graph at each actual position, independent of the
        # LAMMPS neighbor list, ghost ownership and C++ uncertainty storage.
        expected = exported.model(reader(frame))
        for i, key in enumerate(SCALARS):
            np.testing.assert_allclose(thermo[step, i + 1], expected[key].item(), atol=2e-10, rtol=0.,
                                       err_msg=f"{key} at step {step}")
        for key in PER_ATOM:
            np.testing.assert_allclose(frame.arrays["c_" + key].reshape(-1), expected[key].reshape(-1),
                                       atol=2e-10, rtol=0., err_msg=f"{key} at step {step}")
    assert thermo[0, 1 + SCALARS.index("energy_sd")] > 0.
    if not steps:
        assert thermo[0, 1 + SCALARS.index("force_sd")] == 0.
    else:
        # Different per-atom values expose atom reordering. A changing force
        # uncertainty exposes stale storage between successive timesteps.
        assert np.ptp(frames[0].arrays["c_atomic_energy_sd"]) > 1.e-6
        assert np.ptp(thermo[:, 1 + SCALARS.index("force_sd")]) > 1.e-6


def test_missing_per_atom_uncertainty_fails(exported, tmp_path):
    atoms = Atoms("Si", positions=[[6, 6, 6]], cell=[12] * 3, pbc=True)
    result = _run(tmp_path, atoms, 0, per_atom=("not_exported",))
    assert result.returncode != 0, result.stdout
    assert "Missing Curator per-atom uncertainty 'not_exported'" in result.stdout, result.stdout
