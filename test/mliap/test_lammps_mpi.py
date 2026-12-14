"""Optional host ML-IAP MPI regression on one machine.

Set CURATOR_LAMMPS_EXECUTABLE and CURATOR_LAMMPS_MPIEXEC (launcher plus
options, without the rank count). CURATOR_LAMMPS_PYTHONPATH, if provided,
is the import path for the embedded LAMMPS Python interpreter.
"""
import json
import os
import shlex
import subprocess

import numpy as np
import pytest
import torch
from ase import Atoms

from curator.commands.deploy import prepare_lammps_torchscript
from curator.data._data_reader import AseDataReader
from curator.layer import GlobalRescaleShift, GradientOutput, PairwiseDistance
from curator.model import NeuralNetworkPotential, Painn
from curator.simulate.lammps_package import export_lammps_package, read_manifest, validate_capabilities
from test_lammps_executable import EXECUTABLE, _compare, _invoke, cpu  # noqa: F401


MPIEXEC = os.environ.get("CURATOR_LAMMPS_MPIEXEC")
pytestmark = pytest.mark.skipif(
    not (EXECUTABLE and MPIEXEC),
    reason="requires CURATOR_LAMMPS_EXECUTABLE and CURATOR_LAMMPS_MPIEXEC",
)


def _distributed(folder, ranks, natoms):
    # Use the exact system, package, observables and precision from _invoke.
    (folder / "parallel.in").write_text(f"processors {ranks} 1 1\ninclude run.in\n")
    command = [*shlex.split(MPIEXEC), "-np", str(ranks), EXECUTABLE, "-in", "parallel.in"]
    log = folder / f"mpi-{ranks}.log"
    with log.open("w") as stdout, subprocess.Popen(
        command, cwd=folder, stdout=stdout, stderr=subprocess.STDOUT,
    ) as process:
        try:
            process.wait(timeout=110)
        except subprocess.TimeoutExpired:
            # Give the launcher a chance to close its workers before killing it.
            process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
            raise
    output = log.read_text()
    assert process.returncode == 0, output
    assert f"{ranks} by 1 by 1 MPI processor grid" in output, output
    lines = output.splitlines()
    header = next(i for i, line in enumerate(lines) if "PotEng" in line and "Volume" in line)
    thermo = np.fromstring(lines[header + 1], sep=" ")
    values = np.loadtxt(folder / "dump", skiprows=9, ndmin=2)
    np.testing.assert_array_equal(values[:, 0], np.arange(1, natoms + 1))
    return thermo[1], values[:, 1:4], thermo[2:8] * thermo[8] / 1.6021765e6, values[:, 4]


def _edge_derivatives(folder, ranks):
    # The dump uses the launcher-provided node-local rank. All ranks run on
    # one host. Atom IDs 3 and 4 interact across x slabs and the periodic y seam.
    empty = []
    ghost_pairs = set()
    derivatives = {}
    for rank in range(ranks):
        stem = folder / f"rank{rank}" / "step001_batch"
        meta = json.loads(stem.with_suffix(".json").read_text())
        assert meta["use_ghost_exchange"] == (ranks > 1)
        if not meta["nlocal"]:
            empty.append(meta["ntotal"])
            assert meta["npairs"] == 0
            continue
        with np.load(stem.with_suffix(".npz")) as graph:
            i, j, tags = graph["raw_pair_i"], graph["raw_pair_j"], graph["raw_tags"]
            remote = j >= meta["nlocal"]
            ghost_pairs.update(zip(tags[i[remote]], tags[j[remote]]))
            # All cell lengths exceed twice the cutoff. A directed tag pair
            # identifies an edge uniquely, even when LAMMPS sorts the atoms.
            with np.load(stem.with_name("step001_outputs.npz")) as outputs:
                forces = outputs["edge_forces"]
                assert forces.shape == (meta["npairs"], 3)
                for pair, derivative in zip(zip(tags[i], tags[j]), forces):
                    assert pair not in derivatives
                    derivatives[pair] = derivative
    if ranks > 1:
        assert {(3, 4), (4, 3)} <= ghost_pairs
    if ranks == 4:
        assert len(empty) == 2 and min(empty) == 0 and max(empty) > 0
    return derivatives


def test_host_painn_mpi_matches_single_rank(tmp_path, monkeypatch):
    if path := os.environ.get("CURATOR_LAMMPS_PYTHONPATH"):
        monkeypatch.setenv("PYTHONPATH", path)
    monkeypatch.setenv("MKL_THREADING_LAYER", "GNU")
    monkeypatch.setenv("OPENBLAS_NUM_THREADS", "1")
    monkeypatch.setenv("MKL_NUM_THREADS", "1")
    monkeypatch.setenv("JAX_PLATFORMS", "cpu")
    graphs = tmp_path / "graphs"
    monkeypatch.setenv("CURATOR_MLIAP_DUMP_DIR", str(graphs))
    # x=32 is a processor boundary for both 2 and 4 ranks. At 4 ranks the
    # isolated atom at 17.2 supplies a ghost to one otherwise empty partition.
    atoms = Atoms("Si6", cell=[64., 14., 14.], pbc=True, positions=[
        [17.2, 6., 6.], [28.8, 1.2, 6.4], [30.9, .2, 6.9],
        [32.4, 13.5, 7.6], [34.6, 12.9, 6.5], [37., 12.7, 7.5],
    ])
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(45)
        model = NeuralNetworkPotential(
            Painn(3, 8, 4., num_basis=4), [PairwiseDistance()],
            [GradientOutput(), GlobalRescaleShift(heads=[
                dict(key="energy", scale_by=1.73, shift_by=-.5),
            ])],
        ).double().eval()

    # All launches share a single ML-IAP payload. Script the original weights
    # after export for an independent check of calibration and force signs.
    path = export_lammps_package(model, tmp_path, backend="mliap", species=["Si"])
    validate_capabilities(read_manifest(path), mpi_ranks=4, kokkos=False)
    script, _ = prepare_lammps_torchscript(model)
    expected = script(AseDataReader(cutoff=4., default_dtype=torch.double)(atoms))
    single = _invoke(tmp_path, atoms, package=path.name, mapping="Si", newton="on")
    reference_edges = _edge_derivatives(graphs, 1)
    (tmp_path / "log.lammps").rename(tmp_path / "single.log")
    (tmp_path / "dump").rename(tmp_path / "dump-1")
    graphs.rename(tmp_path / "graphs-1")
    _compare(single, expected)
    assert np.linalg.norm(reference_edges[3, 4]) > 1e-6
    for ranks in (2, 4):
        distributed = _distributed(tmp_path, ranks, len(atoms))
        edges = _edge_derivatives(graphs, ranks)
        assert edges.keys() == reference_edges.keys()
        for pair, derivative in edges.items():
            np.testing.assert_allclose(derivative, reference_edges[pair], atol=2e-10, rtol=0.,
                                       err_msg=f"{ranks} ranks: edge {pair}")
        (tmp_path / "dump").rename(tmp_path / f"dump-{ranks}")
        graphs.rename(tmp_path / f"graphs-{ranks}")
        for key, actual, reference in zip(("energy", "forces", "virial", "atomic_energy"),
                                          distributed, single):
            np.testing.assert_allclose(actual, reference, atol=2e-10, rtol=0.,
                                       err_msg=f"{ranks} ranks: {key}")
