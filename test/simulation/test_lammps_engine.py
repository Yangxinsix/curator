from types import SimpleNamespace

import numpy as np
import pytest
from ase import Atoms
from ase.io import read

from curator.simulate.core.context import SimContext
from curator.simulate.engines.lammps import LammpsEngine


@pytest.fixture
def system():
    atoms = Atoms("OH", positions=[[0, 0, 0], [0.9, 0, 0]], cell=[10, 10, 10], pbc=True)
    atoms.set_velocities([[0.01, 0, 0], [0, -0.01, 0]])
    return SimContext(atoms=atoms)


@pytest.fixture
def raw_engine(tmp_path, monkeypatch):
    # Exercise the generated files without requiring a LAMMPS installation.
    import torch

    model = tmp_path / "legacy.pt"
    torch.jit.script(torch.nn.Identity()).save(str(model))
    monkeypatch.setattr(
        "curator.simulate.engines.lammps.engine.subprocess.run",
        lambda *args, **kwargs: SimpleNamespace(returncode=0),
    )

    def build(**kwargs):
        return LammpsEngine(model_path=model, outputs={"raw_dir": tmp_path}, **kwargs)

    return build


def test_default_input_distinguishes_md_from_single_point(raw_engine, system):
    engine = raw_engine()
    engine.setup(system)
    data = read(engine.data_file, format="lammps-data", atom_style="atomic")
    np.testing.assert_allclose(data.get_velocities(), system.atoms.get_velocities())

    engine.run(3)
    lines = engine.input_file.read_text().splitlines()
    assert lines[-3:] == ["timestep 0.001", "fix curator_nve all nve", "run 3"]
    assert sum(line.startswith("fix ") for line in lines) == 1
    assert "newton off" in lines
    assert f"pair_coeff * * {engine.model_path} 8 1" in lines

    engine.run(0)
    lines = engine.input_file.read_text().splitlines()
    assert lines[-1] == "run 0"
    assert not any(line.startswith(("fix ", "timestep ")) for line in lines)


@pytest.mark.parametrize("steps", [-1, 0.25, True])
def test_invalid_steps_are_rejected(raw_engine, system, steps):
    engine = raw_engine()
    engine.setup(system)
    with pytest.raises(ValueError, match="non-negative integer"):
        engine.run(steps)


@pytest.mark.parametrize("inline", [True, False])
def test_custom_script_keeps_its_own_integrator(raw_engine, system, tmp_path, inline):
    script = "pair_style curator\ntimestep 0.002\n{integration}\nrun {steps}\n"
    thermostat = "fix thermostat all nvt temp 300 300 0.1"
    path = tmp_path / "user.in"
    path.write_text(script)
    source = {"input_text": script} if inline else {"input": str(path)}
    engine = raw_engine(**source, input_variables={"integration": thermostat})
    engine.setup(system)
    engine.run(2)
    assert engine.input_file.read_text() == script.format(integration=thermostat, steps=2)
    assert "Velocities" not in engine.data_file.read_text()
