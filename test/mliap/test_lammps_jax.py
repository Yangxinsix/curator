"""Opt-in, single-rank tests of the public JAX deployment and a real LAMMPS.

Set CURATOR_LAMMPS_EXECUTABLE and CURATOR_TEST_LAMMPS_JAX=cpu, gpu or pjrt.
For gpu and pjrt expose one GPU and run serially with JAX_PLATFORMS=cpu
in pytest. Only the LAMMPS child uses CUDA. For pjrt set CURATOR_PJRT_PLUGIN
and use the standalone C++ build. For cpu and gpu, CURATOR_LAMMPS_PYTHONPATH
can supply the embedded Python dependencies.

To replay trained H/O runs for the FP32 cases,
point CURATOR_TEST_LAMMPS_JAX_CHECKPOINTS at their parent directory containing
<family>/checkpoints/best.npz, with a 5 Angstrom cutoff. All FP64 cases use
seeded double-precision weights.
"""
import os
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pytest
from ase import Atoms
from ase.neighborlist import neighbor_list

TARGET = os.getenv("CURATOR_TEST_LAMMPS_JAX")
BACKEND = "pjrt" if TARGET == "pjrt" else "jax"
STYLES = {"cpu": "curator", "gpu": "curator/kk", "pjrt": "curator/pjrt"}
pytestmark = pytest.mark.skipif(not TARGET, reason="set CURATOR_TEST_LAMMPS_JAX=cpu, gpu or pjrt")
pjrt_only = pytest.mark.skipif(TARGET != "pjrt", reason="requires standalone curator/pjrt")
BOX = 14.
BAR_A3_PER_EV = 1.6021765e6  # LAMMPS metal units
OPTIONS = {
    "dpa4c": {"channels": 8, "l_max": 2, "n_radial": 4, "readout_hidden_features": [16] * 3},
    "painn": {"num_features": 8, "num_interactions": 2, "num_basis": 4},
    # Keep the full cubic, lmax=3 paths in the CPU vs CUDA comparison.
    "mace": {"num_features": 32, "num_interactions": 3, "num_basis": 8, "lmax": 3, "correlation": 3},
    "nequip": {"num_features": 4, "num_interactions": 2, "num_basis": 4, "radial_mlp_width": 8},
    # Exercise the derivative of a shared scalar projection through degree two.
    "allegro": {
        "num_features": 4, "num_interactions": 3, "num_basis": 4, "lmax": 2,
        "feature_dim": 8, "radial_mlp_width": 8,
    },
    "esen": {"feature_dim": 8, "num_interactions": 2, "num_basis": 4, "lmax": 1},
    "mtp": {"n_max": 2, "max_level": 8},
    "nep": {"n_max_radial": 2, "n_max_angular": 2, "l_max": 2, "num_neurons": 8, "typewise_network": True},
}


def _checkpoint(folder, family, dtype):
    from curator.backends.jax import checkpoint
    from curator.backends.jax.models import enable_x64, model_from_spec
    from curator.backends.jax.tasks.calibration import Calibration

    if dtype == "float32" and (root := os.getenv("CURATOR_TEST_LAMMPS_JAX_CHECKPOINTS")):
        path = Path(root).resolve() / family / "checkpoints" / "best.npz"
        if family == "dpa4c" and not path.is_file():
            pytest.skip(f"External checkpoint set has no DPA4C model at {path}")
        return path

    # The input script lists H first. Exercise species remapping for models
    # that retain their training vocabulary in its original order.
    spec = {
        "name": family, "species": [8, 1], "domains": ["default"], "avg_num_neighbors": 2.,
        "representation": {"cutoff": 5., **OPTIONS[family]},
    }
    model = model_from_spec(spec)
    with enable_x64(dtype == "float64"):
        ema = model.initialize(31, dtype)
    refs = np.zeros(119)
    refs[[1, 8]] = [.27, -1.15]
    calibration = Calibration(scale=1.73, shift=-.35, atomic_energies=refs)
    info = {
        "format": checkpoint.FORMAT, "model": spec, "dtype": dtype, "calibration": asdict(calibration),
        "topology": {"cutoff": 5., "max_neighbors": None}, "weights_only": True,
    }
    path = folder / "run" / "checkpoints" / "best.npz"
    path.parent.mkdir(parents=True)
    # Distinct raw and EMA weights catch a package that exports the wrong set.
    checkpoint.save(path, info, {k: np.zeros_like(v) for k, v in ema.items()}, ema, None)
    return path.parent.parent if family == "painn" else path


@dataclass(frozen=True)
class _System:
    box: float
    sites: tuple[tuple[int, float, float, float], ...]
    runs: tuple[tuple[str, int], ...]
    edge_counts: tuple[int, ...]

    @property
    def moving(self):
        return any(steps for _, steps in self.runs)


# The same pair instance sees a periodic triplet, a single interacting pair,
# no edges, and the original neighbors again, all at the same final timestep.
TRIPLET = _System(
    BOX, ((1, 0.60, 7., 7.), (1, 13.35, 7.85, 7.10), (2, 13.65, 7., 7.)),
    (
        ("", 2),
        ("displace_atoms second move -6 0 0 units box", 0),
        ("displace_atoms first move 0 6 0 units box", 0),
        ("displace_atoms first move 0 -6 0 units box\ndisplace_atoms second move 6 0 0 units box", 0),
    ),
    (6, 6, 6, 2, 0, 6),
)
SELF_IMAGES = _System(4., ((2, 2., 2., 2.),), (("", 0),), (6,))


def _script(style, dtype, system=TRIPLET):
    sites = "\n".join(f"create_atoms {typ} single {x} {y} {z} units box" for typ, x, y, z in system.sites)
    source = ("a trained H/O checkpoint" if dtype == "float32" and os.getenv("CURATOR_TEST_LAMMPS_JAX_CHECKPOINTS")
              else "a seeded checkpoint generated by this test")
    script = f"""units metal
atom_style atomic
boundary p p p
newton on
region cube block 0 {system.box} 0 {system.box} 0 {system.box} units box
create_box 2 cube
{sites}
mass 1 1.008
mass 2 15.999
pair_style {style}
# The test exported these JAX weights from {source}.
pair_coeff * * package/model.json H O
neighbor 0.3 bin
neigh_modify delay 0 every 1 check yes
compute q all pressure NULL pair
compute e all pe/atom pair
compute s all stress/atom NULL pair
thermo 1
thermo_style custom step pe c_q[1] c_q[2] c_q[3] c_q[4] c_q[5] c_q[6] vol
thermo_modify norm no format float %.16g
"""
    if system.moving:
        script += """group first id 1
group second id 2
velocity first set 1.0 -0.1 0.2 units box
timestep 0.00001
fix motion all nve
"""
    for index, (change, steps) in enumerate(system.runs):
        script += f"""{change}
dump d all custom 1 frames.{index} id type x y z fx fy fz c_e c_s[1] c_s[2] c_s[3] c_s[4] c_s[5] c_s[6]
dump_modify d sort id first yes format float %.16g
run {steps}
undump d
"""
    if not system.moving:
        return script
    # No thermo energy, per-atom computes or time integration on these steps.
    script += """unfix motion
thermo_style custom step
run 2
write_dump all custom forces.only id fx fy fz modify sort id format float %.16g
"""
    if style == "curator/pjrt":
        return script  # The standalone executable has no embedded Python.
    return script + """python source here "import gc, sys, weakref; assert 'torch' not in sys.modules"
python source here "active, = [weakref.ref(m) for m in gc.get_objects() if type(m).__name__ == 'JAXUnified']"
pair_style zero 5.0
pair_coeff * *
python source here "assert active() is None"
"""


def _snapshots(folder, stdout, system=TRIPLET):
    lines = stdout.splitlines()
    headers = [i for i, line in enumerate(lines) if "PotEng" in line and "Volume" in line]
    assert len(headers) == len(system.runs), stdout
    ids = [[i, site[0]] for i, site in enumerate(system.sites, start=1)]
    for index, (_, steps) in enumerate(system.runs):
        frames = (folder / f"frames.{index}").read_text().split("ITEM: TIMESTEP\n")[1:]
        assert len(frames) == steps + 1
        for step, frame in enumerate(frames):
            thermo = np.fromstring(lines[headers[index] + 1 + step], sep=" ")
            rows = frame.splitlines()
            assert thermo.shape == (9,) and thermo[0] == int(rows[0]), stdout
            values = np.loadtxt(rows[8:], ndmin=2)
            np.testing.assert_array_equal(values[:, :2], ids)
            # Curator uses xx yy zz yz xz xy, LAMMPS xx yy zz xy xz yz.
            yield {
                "positions": values[:, 2:5],
                "energy": thermo[1],
                "forces": values[:, 5:8],
                "virial": thermo[[2, 3, 4, 7, 6, 5]] * thermo[8] / BAR_A3_PER_EV,
                "atomic_energy": values[:, 8],
                "atomic_virial": -values[:, 9:15] / BAR_A3_PER_EV,
            }


def _reference(source, positions, system=TRIPLET):
    """Reconstruct periodic geometry independently and differentiate the physical energy."""
    import jax

    from curator.backends.jax.data import Frame, collate
    from curator.backends.jax.models import enable_x64, load_model
    from curator.backends.jax.tasks import observables
    from curator.core.batching import Bucket

    model, params, calibration, info = load_model(source)
    frames, vectors = [], []
    symbols = [("H", "O")[site[0] - 1] for site in system.sites]
    for xyz in positions:
        atoms = Atoms(symbols, positions=xyz, cell=[system.box] * 3, pbc=True)
        i, j, shifts, dr = neighbor_list("ijSD", atoms, info["topology"]["cutoff"])
        frames.append(Frame.from_atoms(atoms, model.cutoff, topology=(np.column_stack((i, j)), shifts)))
        vectors.append(dr)
    assert frames[0].shifts.any()
    assert tuple(len(f.edges) for f in frames) == system.edge_counts
    dr = np.concatenate(vectors)
    natoms = len(system.sites)
    n = natoms * len(frames)
    batch = collate(frames, [Bucket(len(frames) + 1, n + 1, len(dr) + 1)], info["dtype"])

    @jax.jit
    def evaluate(params, batch):
        keys = ("energy", "atomic_energy", "forces", "virial")
        result = observables.predict(model, params, batch, outputs=keys)

        def energy(shifts):
            graph = dict(batch, _cell_shift=shifts)
            raw = model.energy(params, graph, graph["positions"])
            return observables.physical({"energy": raw}, graph, calibration)["energy"].sum()

        # dr = x_j - x_i + shift * box. Split the edge virial equally between
        # its endpoints, independently of LAMMPS ghost atom tallying.
        shifts = batch["_cell_shift"].astype(batch["positions"].dtype)
        return observables.physical(result, batch, calibration), jax.grad(energy)(shifts) / system.box

    with enable_x64(info["dtype"] == "float64"):
        result, grad = jax.device_get(evaluate(params, batch))
    half = -.5 * dr[:, [0, 1, 2, 0, 0, 1]] * grad[:len(dr), [0, 1, 2, 1, 2, 2]]
    local = np.zeros((n, 6))
    for endpoint in batch["_edge_index"][:len(dr)].T:
        np.add.at(local, endpoint, half)
    return {
        "energy": result["energy"][:len(frames)],
        "virial": result["virial"][:len(frames)],
        "atomic_energy": result["atomic_energy"][:n].reshape(-1, natoms),
        "forces": result["forces"][:n].reshape(-1, natoms, 3),
        "atomic_virial": local.reshape(-1, natoms, 6),
    }


@pytest.fixture
def lammps(tmp_path, monkeypatch):
    """Keep export and the independent ASE/JAX reference on CPU in every mode."""
    assert TARGET in STYLES, "Set CURATOR_TEST_LAMMPS_JAX to cpu, gpu or pjrt"
    env = dict(os.environ, OMP_NUM_THREADS="1", XLA_PYTHON_CLIENT_PREALLOCATE="false")
    assert env.get("CURATOR_LAMMPS_EXECUTABLE"), "Set CURATOR_LAMMPS_EXECUTABLE to the LAMMPS executable"
    command = [env["CURATOR_LAMMPS_EXECUTABLE"]]
    if TARGET == "pjrt":
        for key in ("PYTHONPATH", "PYTHONHOME", "CURATOR_LAMMPS_PYTHONPATH"):
            env.pop(key, None)
    elif path := env.get("CURATOR_LAMMPS_PYTHONPATH"):
        env["PYTHONPATH"] = path
    if TARGET in ("gpu", "pjrt"):
        env.pop("CURATOR_FORCE_CPU", None)
        env.pop("JAX_PLATFORM_NAME", None)
        env["JAX_PLATFORMS"] = "cuda"
        env["JAX_DEFAULT_MATMUL_PRECISION"] = "highest"
        if not {"XLA_CLIENT_MEM_FRACTION", "XLA_PYTHON_CLIENT_MEM_FRACTION"}.intersection(env):
            env["XLA_CLIENT_MEM_FRACTION"] = "0.30"
        if TARGET == "gpu":
            command += ["-k", "on", "g", "1", "-sf", "kk", "-pk", "kokkos", "neigh", "half", "newton", "on"]
    else:
        env.update(CUDA_VISIBLE_DEVICES="", JAX_PLATFORMS="cpu", CURATOR_FORCE_CPU="1", CURATOR_ALLOW_CPU="1")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    monkeypatch.setenv("JAX_PLATFORMS", "cpu")
    monkeypatch.setenv("JAX_PLATFORM_NAME", "cpu")
    import jax

    assert jax.default_backend() == "cpu"

    def invoke(script, *, validate_only=False):
        child = env.copy()
        if validate_only:
            # Reject a bad physical contract before even opening a plugin.
            child.update(CUDA_VISIBLE_DEVICES="", JAX_PLATFORMS="cpu", JAX_PLATFORM_NAME="cpu",
                         CURATOR_PJRT_PLUGIN=str(tmp_path / "missing.so"))
        elif TARGET in ("gpu", "pjrt"):
            visible = env.get("CUDA_VISIBLE_DEVICES", "")
            assert visible and visible != "-1" and "," not in visible, "Expose one GPU"
            if TARGET == "pjrt":
                assert env.get("CURATOR_PJRT_PLUGIN"), "Set CURATOR_PJRT_PLUGIN to the CUDA PJRT library"
        (tmp_path / "run.in").write_text(script)
        return subprocess.run([*command, "-in", "run.in"], cwd=tmp_path, env=child, check=False,
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=180)

    return invoke


def _deploy(tmp_path, family, dtype, *, max_atoms=4, max_edges=8):
    from curator.api import deploy

    source = _checkpoint(tmp_path, family, dtype)
    package = tmp_path / "package"
    capacity = {"max_atoms": max_atoms, "max_edges": max_edges} if TARGET == "pjrt" else {}
    deployed = deploy(source, format="lammps", out=package, backend=BACKEND, element_types=["H", "O"], **capacity)
    assert Path(deployed["artifacts"]["model"]) == package / "model.json"
    return source


def _check_observables(tmp_path, lammps, source, dtype, system):
    result = lammps(_script(STYLES[TARGET], dtype, system))
    assert result.returncode == 0 and f"Curator selected backend: {BACKEND}" in result.stdout, result.stdout
    snapshots = list(_snapshots(tmp_path, result.stdout, system))
    positions = [s["positions"] for s in snapshots]
    expected = _reference(source, positions, system)
    tol = 1e-10 if dtype == "float64" else 1e-4
    for key, reference in expected.items():
        actual = np.asarray([snapshot[key] for snapshot in snapshots])
        assert np.isfinite(actual).all() and np.isfinite(reference).all(), key
        np.testing.assert_allclose(actual, reference, atol=tol, rtol=tol, err_msg=key)
    if system.moving:
        assert np.max(np.abs(positions[0] - positions[2])) > 1e-8
        final = np.loadtxt(tmp_path / "forces.only", skiprows=9, ndmin=2)
        np.testing.assert_array_equal(final[:, 0], np.arange(1, len(system.sites) + 1))
        np.testing.assert_allclose(final[:, 1:], expected["forces"][-1], atol=tol, rtol=tol)
    return expected


@pytest.mark.parametrize("family", OPTIONS)
@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_jax_package_observables(tmp_path, lammps, family, dtype):
    source = _deploy(tmp_path, family, dtype)
    _check_observables(tmp_path, lammps, source, dtype, TRIPLET)


@pjrt_only
def test_pjrt_periodic_self_images(tmp_path, lammps):
    # All six images have the same owner. At exact capacity the atomic
    # force vanishes, but using positions times forces would lose the virial.
    source = _deploy(tmp_path, "painn", "float64", max_atoms=1, max_edges=6)
    expected = _check_observables(tmp_path, lammps, source, "float64", SELF_IMAGES)
    np.testing.assert_allclose(expected["forces"], 0., atol=1e-12)
    assert np.max(np.abs(expected["virial"])) > 1e-8


@pjrt_only
@pytest.mark.parametrize("atoms,edges,field", [(2, 8, "max_atoms"), (4, 5, "max_edges")])
def test_pjrt_capacity(tmp_path, lammps, atoms, edges, field):
    # The initial HHO triplet has three owned atoms and six directed edges.
    _deploy(tmp_path, "painn", "float32", max_atoms=atoms, max_edges=edges)
    result = lammps(_script("curator/pjrt", "float32"), validate_only=field == "max_atoms")
    # The startup banner also includes both limits, even for a successful load.
    assert result.returncode > 0 and any(
        "ERROR" in line and field in line for line in result.stdout.splitlines()
    ), result.stdout


@pjrt_only
@pytest.mark.parametrize("original,invalid,error", [
    ("units metal", "units real", "requires units metal"),
    ("newton on", "newton off", "requires newton pair on"),
    ("model.json H O", "model.json O H", "type order must match manifest species"),
    ("pair_coeff * *", "neigh_modify exclude type 1 2\npair_coeff * *", "full neighbor list without exclusions"),
])
def test_pjrt_rejects_invalid_input(tmp_path, lammps, original, invalid, error):
    _deploy(tmp_path, "painn", "float32")
    script = _script("curator/pjrt", "float32").replace(original, invalid, 1)
    result = lammps(script, validate_only=True)
    assert result.returncode > 0 and error in result.stdout, result.stdout
