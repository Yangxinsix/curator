import hashlib
import json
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
    assert engine.ctx.step == 3
    lines = engine.input_file.read_text().splitlines()
    assert lines[-3:] == ["timestep 0.001", "fix curator_nve all nve", "run 3"]
    assert sum(line.startswith("fix ") for line in lines) == 1
    assert "newton off" in lines
    assert f'pair_coeff * * "{engine.model_path}" 8 1' in lines

    engine.run(0)
    assert engine.ctx.step == 0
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
    assert engine.ctx.step == 0
    assert engine.input_file.read_text() == script.format(integration=thermostat, steps=2)
    assert "Velocities" not in engine.data_file.read_text()


@pytest.fixture
def package(tmp_path):
    root = tmp_path / "package with spaces"
    root.mkdir()

    def entry(backend):
        fmt = {"mliap": "python", "native_cuda": "cdesc", "torchscript": "torchscript",
               "pjrt": "stablehlo"}[backend]
        payload = root / ("model.mlirbc" if backend == "pjrt" else f"model.{fmt}")
        payload.write_bytes(b"payload")
        runtime = {"mpi": False, "newton": "on"}
        if backend == "pjrt":
            runtime.update(pjrt_abi=1, max_atoms=2, max_edges=8, platform="cuda",
                           python_required=False, libtorch_required=False, kokkos_required=False,
                           required_lammps_packages=["CURATOR"])
        return {
            "backend": backend,
            "runtime": runtime,
            "payload": {"format": fmt, "path": payload.name, "sha256": hashlib.sha256(b"payload").hexdigest()},
        }

    def build(backend="mliap", fallback=False, runtime=None, **capabilities):
        manifest = {
            "schema": "curator.lammps.model", "version": 1, "units": "metal", "species": ["H", "O"],
            "cutoff": 4.0, "dtype": "float32",
            "capabilities": {"outputs": ["energy", "atomic_energy", "forces", "virial"], **capabilities},
            **entry(backend),
        }
        if runtime:
            manifest["runtime"].update(runtime)
        if fallback:
            manifest["fallback"] = entry("mliap")
        filename = root / "model.json"
        filename.write_text(json.dumps(manifest))
        return filename

    return build


@pytest.mark.parametrize("backend", ["native_cuda", "mliap", "torchscript", "pjrt"])
def test_package_uses_manifest_order_for_missing_species(package, system, tmp_path, backend):
    filename = package(backend, fallback=backend == "native_cuda")
    engine = LammpsEngine(model_path=[filename.parent], outputs={"raw_dir": tmp_path / "raw dir"})
    system.atoms = system.atoms[:1]  # Only oxygen, which must still be type 2.
    engine.setup(system)
    assert system.state["lammps"]["model_manifest"]["backend"] == backend
    assert system.state["lammps"]["specorder"] == ["H", "O"]
    assert engine._build_command()[:2] == ["lmp", "-in"]
    engine._materialize_input(steps=3)
    lines = engine.input_file.read_text().splitlines()
    style = "curator/pjrt" if backend == "pjrt" else "curator"
    assert "newton on" in lines and f"pair_style {style}" in lines
    assert f'pair_coeff * * "{filename}" H O' in lines
    assert lines.count("fix curator_nve all nve") == 1
    data = read(engine.data_file, format="lammps-data", atom_style="atomic")
    assert data.arrays["type"].tolist() == [2]


def test_package_must_cover_system_and_match_type_order(package, system, tmp_path):
    filename = package()
    with pytest.raises(ValueError, match="species order"):
        LammpsEngine(model_path=filename, outputs={"raw_dir": tmp_path}, specorder=["O", "H"]).setup(system)
    system.atoms.symbols[0] = "C"
    with pytest.raises(ValueError, match="absent"):
        LammpsEngine(model_path=filename, outputs={"raw_dir": tmp_path}).setup(system)


def test_package_does_not_skip_payload_verification_or_requirements(package, system, tmp_path):
    filename = package(outputs=["forces", "energy"])
    engine = LammpsEngine(model_path=filename, outputs={"raw_dir": tmp_path})
    with pytest.raises(ValueError, match="virial"):
        engine.setup(system)
    (filename.parent / "model.python").write_bytes(b"broken")
    with pytest.raises(ValueError, match="checksum"):
        engine.setup(system)
    engine.model_path = [filename, tmp_path / "other.pt"]
    with pytest.raises(ValueError, match="only model_path"):
        engine.setup(system)


CUSTOM = """units metal
atom_style {atom_style}
newton {setting}
read_data "{data_file}"
pair_style curator
pair_coeff * * "{model_file}" &
  {elements}
timestep 0.002
fix thermostat all nvt temp 300 300 0.1
run {steps}
"""


@pytest.mark.parametrize("old,new,match", [
    ("units metal", "units real", "units metal"),
    ("newton {setting}", "newton off\nnewton {setting}", "newton on"),
    ("pair_style curator", "pair_style mliap unified", "pair_style curator"),
    ("pair_coeff", "# pair_coeff", "pair_coeff"),
    ("{elements}", "{atomic_numbers}", "species order"),
    ("{model_file}", "other.json", "model.json"),
    ("run {steps}", "run 3", "run 0"),
    ("run {steps}", "compute s all stress/atom NULL pair", "atomic_virial"),
    ("run {steps}", "compute s all centroid/stress/atom NULL", "centroid/stress/atom"),
])
def test_package_rejects_incompatible_rendered_input(package, system, tmp_path, old, new, match):
    engine = LammpsEngine(
        model_path=package(production_md=False), outputs={"raw_dir": tmp_path},
        input_text=CUSTOM.replace(old, new), input_variables={"setting": "on"},
    )
    with pytest.raises(ValueError, match=match):
        engine.setup(system)


def test_package_custom_template_keeps_user_integrator(package, system, tmp_path):
    engine = LammpsEngine(
        model_path=package(), outputs={"raw_dir": tmp_path},
        input_text=CUSTOM.replace("curator", "curator/kk"), input_variables={"setting": "on"},
    )
    engine.setup(system)
    engine._materialize_input(steps=3)
    text = engine.input_file.read_text()
    assert "timestep 0.002\nfix thermostat all nvt temp 300 300 0.1\nrun 3" in text
    assert "nve" not in text
    assert engine._build_command()[1:13] == "-k on g 1 -sf kk -pk kokkos neigh half newton on".split()


@pytest.mark.parametrize("command", [
    "mpirun -np 2 lmp", "mpiexec -n 2 lmp", "srun --ntasks=2 lmp", "srun -n2 lmp",
])
def test_package_respects_single_rank_fallback(package, system, tmp_path, command):
    engine = LammpsEngine(
        model_path=package("native_cuda", fallback=True), outputs={"raw_dir": tmp_path}, command=command,
    )
    with pytest.raises(ValueError, match="MPI rank"):
        engine.setup(system)


@pytest.mark.parametrize("flags,expected", [
    ("-sf kk", "-sf kk -k on g 2 -pk kokkos neigh half newton on gpu/aware off"),
    ("-k on", "-k on g 2 -sf kk -pk kokkos neigh half newton on gpu/aware off"),
    ("-k on g 1 -pk kokkos gpu/aware off", "-k on g 1 -pk kokkos gpu/aware off neigh half newton on -sf kk"),
])
def test_native_mpi_device_visibility_and_host_staging(package, system, tmp_path, flags, expected):
    path = package("native_cuda")
    doc = json.loads(path.read_text())
    doc["runtime"].update(mpi=True, mpi_single_node=True, kokkos_required=True)
    path.write_text(json.dumps(doc))
    engine = LammpsEngine(model_path=path, outputs={"raw_dir": tmp_path}, command=f"mpirun -n 2 lmp {flags}")
    engine.setup(system)
    assert engine._build_command()[:-4] == f"mpirun -n 2 lmp {expected}".split()


@pytest.mark.parametrize("flags", ["gpu/aware on", "cuda/aware yes", "comm host", "comm/reverse host"])
def test_native_mpi_unsupported_kokkos_flags(package, flags):
    from curator.simulate.engines.lammps.runtime import package_command

    doc = json.loads(package("native_cuda").read_text())
    doc["runtime"].update(mpi=True, mpi_single_node=True, kokkos_required=True)
    with pytest.raises(ValueError, match="multi-GPU"):
        package_command(f"srun --ntasks=2 lmp -pk kokkos {flags}".split(), doc, True)


@pytest.mark.parametrize("command, expected", [
    ("mpirun -np 2 lmp", "mpirun -np 2 lmp"),
    ("lmp -sf kk", "lmp -sf kk -k on g 1 -pk kokkos neigh half newton on"),
    ("mpirun -n 2 lmp -sf kk",
     "mpirun -n 2 lmp -sf kk -k on g 2 -pk kokkos neigh half newton on comm no gpu/aware off"),
    ("srun --ntasks=4 lmp -k on",
     "srun --ntasks=4 lmp -k on g 4 -sf kk -pk kokkos neigh half newton on comm no gpu/aware off"),
    ("lmp -kokkos on threads 1", "lmp -kokkos on threads 1 -sf kk -pk kokkos neigh half newton on"),
    ("mpirun -np 2 lmp -k on t 1",
     "mpirun -np 2 lmp -k on t 1 -sf kk -pk kokkos neigh half newton on comm no gpu/aware off"),
    ("mpiexec -n 2 lmp -k on g 1 -pk kokkos comm no cuda/aware off",
     "mpiexec -n 2 lmp -k on g 1 -pk kokkos comm no cuda/aware off neigh half newton on -sf kk"),
])
def test_mliap_mpi_launch_options(package, system, tmp_path, command, expected):
    from curator.simulate.engines.lammps.runtime import package_command

    path = package(runtime={"mpi": True})
    engine = LammpsEngine(model_path=path, outputs={"raw_dir": tmp_path}, command=command)
    engine.setup(system)
    launch = engine._build_command()[:-4]
    assert launch == expected.split()
    assert package_command(launch, engine.model_manifest, False) == launch
    assert engine.command == command.split()


@pytest.mark.parametrize("flags", [
    "gpu/aware on", "cuda/aware true", "comm host", "comm/pair/reverse device", "comm no comm no",
])
def test_mliap_mpi_rejects_conflicting_communication(package, system, tmp_path, flags):
    path = package(runtime={"mpi": True})
    command = "mpirun -np 2 lmp"
    engine = LammpsEngine(model_path=path, outputs={"raw_dir": tmp_path},
                          command=f"{command} -pk kokkos {flags}")
    with pytest.raises(ValueError, match="gpu/aware off|comm no"):
        engine.setup(system)
    # The rendered input can override -pk after initialization.
    engine = LammpsEngine(model_path=path, outputs={"raw_dir": tmp_path}, command=command,
                          input_text=f"package kokkos neigh half newton on {flags}\n{CUSTOM}",
                          input_variables={"setting": "on"})
    with pytest.raises(ValueError, match="gpu/aware off|comm no"):
        engine.setup(system)


@pytest.mark.parametrize("runtime, error", [
    ({"mpi": False}, "one MPI rank"), ({"mpi": True, "mpi_host_only": True}, "host brick"),
])
def test_legacy_mliap_preserves_mpi_restrictions(package, system, tmp_path, runtime, error):
    path = package(runtime=runtime)
    engine = LammpsEngine(model_path=path, outputs={"raw_dir": tmp_path}, command="srun -n2 lmp -sf kk")
    with pytest.raises(ValueError, match=error):
        engine.setup(system)


def test_native_package_requires_kokkos_or_fallback(package, system, tmp_path):
    engine = LammpsEngine(model_path=package("native_cuda"), outputs={"raw_dir": tmp_path})
    with pytest.raises(ValueError, match="fallback"):
        engine.setup(system)


@pytest.mark.parametrize("command,expected", [
    ("lmp -k on g 2", "lmp -k on g 2 -sf kk -pk kokkos neigh half newton on"),
    ("lmp -sf kk", "lmp -sf kk -k on g 1 -pk kokkos neigh half newton on"),
    ("lmp -kokkos on g 2 -suffix kk -package kokkos comm device neigh half",
     "lmp -kokkos on g 2 -suffix kk -package kokkos comm device neigh half newton on"),
    ("lmp -k on g 1 -sf kk -pk kokkos neigh half newton on",
     "lmp -k on g 1 -sf kk -pk kokkos neigh half newton on"),
])
def test_kokkos_options_are_completed_once(package, system, tmp_path, command, expected):
    engine = LammpsEngine(model_path=package("native_cuda"), outputs={"raw_dir": tmp_path}, command=command)
    engine.setup(system)
    assert engine._build_command()[:-4] == expected.split()
    assert engine.command == command.split()


@pytest.mark.parametrize("flags", [
    "-k off -sf kk", "-k on -sf gpu", "-k on -pk kokkos neigh full", "-sf kk -pk kokkos newton off",
    "-k on g", "-k on g 2 g 2",
])
def test_conflicting_kokkos_options_fail_before_launch(package, system, tmp_path, flags):
    engine = LammpsEngine(model_path=package(), outputs={"raw_dir": tmp_path}, command=f"lmp {flags}")
    with pytest.raises(ValueError, match="Kokkos"):
        engine.setup(system)


def test_charge_packages_are_unsupported(package, system, tmp_path):
    engine = LammpsEngine(model_path=package(charges=True), outputs={"raw_dir": tmp_path})
    with pytest.raises(ValueError, match="QEq"):
        engine.setup(system)
    with pytest.raises(RuntimeError, match="setup"):
        engine.run(0)


def test_diagnostic_package_rejects_positive_steps(package, system, tmp_path):
    engine = LammpsEngine(model_path=package(production_md=False), outputs={"raw_dir": tmp_path})
    engine.setup(system)
    with pytest.raises(ValueError, match="run 0"):
        engine.run(1)


def test_relative_package_outside_run_directory(package, system, tmp_path, monkeypatch):
    filename = package()
    monkeypatch.chdir(tmp_path)
    engine = LammpsEngine(model_path=filename.parent.name, outputs={"raw_dir": "raw"})
    engine.setup(system)
    assert system.state["lammps"]["model_file"] == str(filename)


@pytest.mark.parametrize("use_zip,protocol", [(True, 2), (True, 5), (False, 2)])
def test_legacy_wrapper_is_recognized_without_executing_it(tmp_path, monkeypatch, use_zip, protocol):
    import torch
    from curator.simulate.engines.lammps.io import detect_model_kind
    from curator.simulate.lammps_mliap_interface import LAMMPS_MLIAP

    wrapper = object.__new__(LAMMPS_MLIAP)
    root, nested = tmp_path / "wrapper.pt", tmp_path / "checkpoint.pt"
    for value, name in [(wrapper, root), ({"model": wrapper}, nested)]:
        torch.save(value, name, pickle_protocol=protocol, _use_new_zipfile_serialization=use_zip)
    monkeypatch.setattr(torch, "load", lambda *a, **kw: pytest.fail("must not deserialize"))
    assert detect_model_kind(root) == "mliap"
    assert detect_model_kind(nested) == "unknown"
    assert detect_model_kind(tmp_path) == "unknown"


@pytest.mark.parametrize("style", ["curator/pjrt", "{pair_style}", "hybrid/overlay curator/pjrt zero 5.0"])
def test_pjrt_custom_input_selects_a_single_program(package, system, tmp_path, style):
    source = CUSTOM.replace("pair_style curator", f"suffix off\npair_style {style}")
    if style.startswith("hybrid"):
        source = source.replace("pair_coeff * *", "pair_coeff * * zero\npair_coeff * * curator/pjrt")
    engine = LammpsEngine(model_path=package("pjrt"), input_text=source, input_variables={"setting": "on"},
                          outputs={"raw_dir": tmp_path})
    engine.setup(system)
    assert "curator/pjrt" in engine.input_file.read_text()
    assert engine._build_command()[:2] == ["lmp", "-in"]


@pytest.mark.parametrize("backend,style,extra,match", [
    ("pjrt", "curator", "", "curator/pjrt"),
    ("pjrt", "curator/kk", "", "curator/pjrt"),
    ("pjrt", "hybrid/overlay curator/pjrt curator", "", "curator/pjrt"),
    ("mliap", "curator/pjrt", "", "pair_style curator"),
    ("pjrt", "curator/pjrt", "atom_style charge", "atom_style atomic"),
    ("pjrt", "curator/pjrt", "suffix kk", "Kokkos"),
    ("pjrt", "curator/pjrt", "package kokkos", "Kokkos"),
    ("pjrt", "curator/pjrt", "package kokkos neigh half newton on", "Kokkos"),
])
def test_pjrt_rejects_incompatible_scripts(package, system, tmp_path, backend, style, extra, match):
    source = CUSTOM.replace("pair_style curator", f"{extra}\npair_style {style}")
    engine = LammpsEngine(model_path=package(backend), input_text=source, input_variables={"setting": "on"},
                          outputs={"raw_dir": tmp_path})
    with pytest.raises(ValueError, match=match):
        engine.setup(system)


@pytest.mark.parametrize("command", [
    "lmp -k on g 1", "lmp -sf kk", "lmp -pk kokkos neigh half newton on", "mpirun -np 2 lmp",
    "lmp -k yes g 1", "lmp -kokkos true", "lmp -sf hybrid kk omp",
])
def test_pjrt_rejects_incompatible_launchers(package, system, tmp_path, command):
    engine = LammpsEngine(model_path=package("pjrt"), command=command, outputs={"raw_dir": tmp_path})
    with pytest.raises(ValueError, match="Kokkos|one MPI rank"):
        engine.setup(system)


def test_pjrt_requires_a_manifest_and_sufficient_atom_capacity(package, system, tmp_path):
    path = package("pjrt")
    with pytest.raises(ValueError, match="model.json"):
        LammpsEngine(model_path=path.with_suffix(".mlirbc"), outputs={"raw_dir": tmp_path}).setup(system)
    system.atoms += system.atoms[:1]
    with pytest.raises(ValueError, match="max_atoms=2"):
        LammpsEngine(model_path=path, outputs={"raw_dir": tmp_path}).setup(system)


def test_pjrt_mpi_defers_atom_capacity_to_lammps(package, system, tmp_path):
    path = package("pjrt")
    system.atoms += system.atoms[:1]
    launch = "mpirun -np 2 lmp"
    engine = LammpsEngine(model_path=path, outputs={"raw_dir": tmp_path}, command=launch)
    # Legacy single-program packages still reject MPI even for large systems.
    with pytest.raises(ValueError, match="one MPI rank"):
        engine.setup(system)

    doc = json.loads(path.read_text())
    doc["runtime"].update(mpi=True, mpi_ghost_semantics="owned_energy_ghost_reverse")
    halo = path.parent / "halo.mlirbc"
    halo.write_bytes(b"halo")
    doc["halo_payload"] = dict(format="stablehlo", path=halo.name, max_width=64,
                               sha256=hashlib.sha256(b"halo").hexdigest())
    path.write_text(json.dumps(doc))
    engine.setup(system)
    assert engine._build_command()[:-4] == launch.split()
    assert "pair_style curator/pjrt" in engine.input_file.read_text()
    # The very same package still needs the full system to fit on one rank.
    engine = LammpsEngine(model_path=path, outputs={"raw_dir": tmp_path}, command="mpirun -np 1 lmp")
    with pytest.raises(ValueError, match="max_atoms=2"):
        engine.setup(system)
