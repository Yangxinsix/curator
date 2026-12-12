"""Optional CPU regression for Curator as a LAMMPS hybrid substyle."""
import subprocess

import numpy as np
import pytest
from ase import Atoms
from ase.io import write

from curator.simulate.lammps_package import export_lammps_package
from test_lammps_executable import EXECUTABLE, cpu, model, pytestmark  # noqa: F401


def _run(folder, commands, stress=False, fail=False):
    (folder / "run.in").write_text(f"""units metal
atom_style atomic
newton on
read_data system.data
{commands}
compute p all pressure NULL pair
compute e all pe/atom pair
{"compute s all stress/atom NULL pair" if stress else ""}
thermo_style custom step pe c_p[*] vol
thermo_modify format float %.16g
dump frames all custom 1 dump id fx fy fz c_e {"c_s[*]" if stress else ""}
dump_modify frames sort id format float %.16g
run 0
""")
    result = subprocess.run([EXECUTABLE, "-in", "run.in"], cwd=folder, text=True, timeout=90,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    if fail:
        assert result.returncode != 0 and "all type pairs" in result.stdout, result.stdout
        return
    assert result.returncode == 0, result.stdout
    lines = result.stdout.splitlines()
    header = next(i for i, line in enumerate(lines) if "PotEng" in line and "Volume" in line)
    thermo = np.fromstring(lines[header + 1], sep=" ")
    rows = np.loadtxt(folder / "dump", skiprows=9)
    np.testing.assert_array_equal(rows[:, 0], [1, 2, 3])
    values = dict(energy=thermo[1], virial=thermo[2:8] * thermo[8] / 1.6021765e6,
                  forces=rows[:, 1:4], atomic_energy=rows[:, 4])
    if stress:
        values["atomic_virial"] = -rows[:, 5:11] / 1.6021765e6
        np.testing.assert_allclose(values["atomic_virial"].sum(0), values["virial"], atol=2e-10, rtol=0)
    return values


@pytest.mark.parametrize("backend", ["mliap", "torchscript"])
def test_hybrid_overlay_is_additive(model, tmp_path, backend):
    # One neighbor is across the periodic boundary. A missing Curator list
    # used to leave a finite ML-IAP energy but no forces or atomic energies.
    atoms = Atoms("SiOSi", cell=[12] * 3, pbc=True,
                  positions=[[.2, 1., 1.], [10.8, 1.4, 1.3], [1.7, 2.1, 1.5]])
    write(tmp_path / "system.data", atoms, format="lammps-data", specorder=["Si", "O"], masses=True)
    export_lammps_package(model, tmp_path, species=["Si", "O"], backend=backend)
    stress = backend == "mliap"
    standalone = _run(tmp_path, "pair_style curator\npair_coeff * * model.json Si O", stress)
    lj = _run(tmp_path, "pair_style lj/cut 4\npair_coeff * * 0.02 1.5", stress)
    overlay = _run(tmp_path, """pair_style hybrid/overlay curator lj/cut 4
pair_coeff * * curator model.json Si O
pair_coeff * * lj/cut 0.02 1.5""", stress)
    for key, value in standalone.items():
        assert np.linalg.norm(value) > 1e-6 and np.linalg.norm(lj[key]) > 1e-6
        np.testing.assert_allclose(overlay[key], value + lj[key], atol=2e-10, rtol=0, err_msg=key)

    # Explicit "none" can look like implicit mixing to LAMMPS' skip-list logic.
    _run(tmp_path, """pair_style hybrid/overlay curator
pair_coeff * * curator model.json Si O
pair_coeff 1 2 none""", fail=True)
