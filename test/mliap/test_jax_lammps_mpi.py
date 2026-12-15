"""Opt-in JAX ML-IAP host MPI tests. Set CURATOR_TEST_LAMMPS_JAX=cpu,
CURATOR_LAMMPS_EXECUTABLE and CURATOR_LAMMPS_MPIEXEC (launcher plus options).
"""

import os
import shlex
import subprocess

import numpy as np
import pytest

from test_lammps_jax import OPTIONS, TARGET, _System, _check_observables, _deploy


MPIEXEC = os.getenv("CURATOR_LAMMPS_MPIEXEC")
EXECUTABLE = os.getenv("CURATOR_LAMMPS_EXECUTABLE")
pytestmark = pytest.mark.skipif(
    not (TARGET == "cpu" and MPIEXEC and EXECUTABLE),
    reason="requires CPU JAX LAMMPS and an MPI launcher",
)

# Atoms 2..6 form a chain. Edge 3--4 crosses the x=32 partition and the
# periodic y seam. Translation migrates atom 3 to the other owner. With four
# ranks the isolated atom supplies a ghost to one of the two empty partitions.
CHAIN = _System(
    64.,
    ((1, 18., 25., 26.), (2, 28., 1.4, 30.55), (1, 30.8, .5, 31.2),
     (2, 33.35, 63.85, 30.38), (1, 36.2, 63., 31.43), (2, 38.9, 63.35, 31.83)),
    (("", 0), ("displace_atoms all move 1.6 0 0 units box", 0)),
    (8, 8),
)


def _launch(folder, ranks, script):
    script = f"processors {ranks} 1 1\n" + script + """write_dump all custom owners id proc modify sort id
python source here "import sys; assert 'torch' not in sys.modules"
"""
    (folder / "run.in").write_text(script)
    # The FP64 checkpoint must work even when XLA callback threads start
    # with JAX's default precision and do not inherit the caller's x64 scope.
    env = dict(os.environ, JAX_ENABLE_X64="false")
    if path := env.get("CURATOR_LAMMPS_PYTHONPATH"):
        env["PYTHONPATH"] = path
    command = [*shlex.split(MPIEXEC), "-np", str(ranks), EXECUTABLE, "-in", "run.in"]
    log = folder / "mpi.log"
    with log.open("w") as stdout, subprocess.Popen(
        command, cwd=folder, env=env, stdout=stdout, stderr=subprocess.STDOUT,
    ) as process:
        try:
            process.wait(timeout=120)
        except subprocess.TimeoutExpired:
            # Let the launcher shut down its workers if one rank stalled.
            process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
            pytest.fail(f"JAX MPI run stalled on {ranks} ranks\n{log.read_text()}")
    output = log.read_text()
    assert process.returncode == 0 and f"{ranks} by 1 by 1 MPI processor grid" in output, output
    return subprocess.CompletedProcess(command, process.returncode, output)


@pytest.mark.parametrize("family,ranks", [("painn", 2), ("mace", 2), ("painn", 4)])
def test_jax_host_mpi_matches_periodic_jax(tmp_path, monkeypatch, family, ranks):
    for key, value in dict(CUDA_VISIBLE_DEVICES="", JAX_PLATFORMS="cpu", JAX_PLATFORM_NAME="cpu",
                           CURATOR_FORCE_CPU="1", CURATOR_ALLOW_CPU="1", OMP_NUM_THREADS="1",
                           MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1").items():
        monkeypatch.setenv(key, value)
    import jax

    from curator.simulate.lammps_package import read_manifest, validate_capabilities

    options = dict(num_interactions=3, num_features=6, num_basis=4)
    if family == "mace":
        options.update(lmax=1, correlation=2, radial_MLP=[6])
    monkeypatch.setitem(OPTIONS, family, options)
    with jax.default_device(jax.devices("cpu")[0]):
        source = _deploy(tmp_path, family, "float64")
        validate_capabilities(read_manifest(tmp_path / "package"), mpi_ranks=ranks, kokkos=False)
        _check_observables(tmp_path, lambda script: _launch(tmp_path, ranks, script), source, "float64", CHAIN)
    owners = np.loadtxt(tmp_path / "owners", skiprows=9, dtype=int)
    np.testing.assert_array_equal(owners[:, 1], [ranks // 2 - 1] * 2 + [ranks // 2] * 4)
