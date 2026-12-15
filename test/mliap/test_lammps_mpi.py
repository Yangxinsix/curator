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
from curator.data import properties as p
from curator.data._data_reader import AseDataReader
from curator.layer import GlobalRescaleShift, GradientOutput, PairwiseDistance
from curator.model import MACE, NeuralNetworkPotential, Nequip, Painn
from curator.simulate.lammps_package import export_lammps_package, read_manifest, validate_capabilities
from test_lammps_executable import EXECUTABLE, _compare, _invoke, cpu  # noqa: F401


MPIEXEC = os.environ.get("CURATOR_LAMMPS_MPIEXEC")
BAR_A3_PER_EV = 1.6021765e6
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
    assert "Curator selected backend: mliap" in output, output
    assert f"{ranks} by 1 by 1 MPI processor grid" in output, output
    lines = output.splitlines()
    header = next(i for i, line in enumerate(lines) if "PotEng" in line and "Volume" in line)
    thermo = np.fromstring(lines[header + 1], sep=" ")
    values = np.loadtxt(folder / "dump", skiprows=9, ndmin=2)
    assert thermo.shape == (9,) and values.shape == (natoms, 11)
    np.testing.assert_array_equal(values[:, 0], np.arange(1, natoms + 1))
    return thermo[1], values[:, 1:4], thermo[2:8] * thermo[8] / BAR_A3_PER_EV, values[:, 4]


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


def _model(family):
    options = dict(num_interactions=3, num_features=8, cutoff=4., num_basis=4,
                   heads=[dict(key="energy", write_atomwise=True)])
    if family == "painn":
        rep = Painn(**options)
    elif family == "mace":
        rep = MACE(**options, species=["Si"], lmax=1, radial_MLP=[8], correlation=2,
                   avg_num_neighbors=2.)
    else:
        rep = Nequip(**options, species=["Si"], lmax=1, radial_mlp_width=8, resnet=True)
    return NeuralNetworkPotential(
        rep, [PairwiseDistance()],
        [GradientOutput(model_outputs=[p.forces, p.virial]), GlobalRescaleShift(heads=[
            dict(key="energy", scale_by=1.73, shift_by=-.5),
        ])],
        model_outputs=[p.atomic_energy],
    ).double().eval()


def _reference(model, atoms):
    # Differentiate the ordinary, calibrated potential before export. No
    # deployment code, ghost indices or LAMMPS neighbor list enter this graph.
    batch = AseDataReader(cutoff=4., default_dtype=torch.double)(atoms)
    expected = model(batch)
    idx, dr = batch[p.edge_idx], batch[p.edge_diff]
    tags = [tuple(pair) for pair in (idx + 1).tolist()]
    assert {tuple(sorted(pair)) for pair in tags} == {(2, 3), (3, 4), (4, 5), (5, 6)}
    # Atom 2 can see atom 5 only after three hops through the processor
    # boundary. MACE gathers at the second endpoint, PaiNN/NequIP at the first.
    far = (5, 4) if isinstance(model.representation, MACE) else (4, 5)
    sensitivity, = torch.autograd.grad(expected[p.atomic_energy][1], dr, retain_graph=True)
    assert sensitivity[tags.index(far)].norm() > 1e-9
    gradient, = torch.autograd.grad(expected[p.energy].sum(), dr)
    edges = dict(zip(tags, gradient.numpy(), strict=True))
    assert np.linalg.norm(edges[3, 4]) > 1e-6
    assert np.linalg.norm(edges[3, 4] + edges[4, 3]) > 1e-6

    # LAMMPS splits each -dr ⊗ dE/ddr equally across its two endpoints,
    # including contributions returned from remote and periodic ghosts.
    half = -.5 * dr.detach()[:, [0, 1, 2, 0, 0, 1]] * gradient[:, [0, 1, 2, 1, 2, 2]]
    local = half.new_zeros((len(atoms), 6))
    for endpoint in idx.T:
        local.index_add_(0, endpoint, half)
    return expected, edges, local.numpy()


@pytest.mark.parametrize("family", ["painn", "mace", "nequip"])
def test_host_mpi_matches_single_rank(tmp_path, monkeypatch, family):
    monkeypatch.setenv("MKL_THREADING_LAYER", "GNU")
    monkeypatch.setenv("OPENBLAS_NUM_THREADS", "1")
    monkeypatch.setenv("MKL_NUM_THREADS", "1")
    monkeypatch.setenv("JAX_PLATFORMS", "cpu")
    graphs = tmp_path / "graphs"
    monkeypatch.setenv("CURATOR_MLIAP_DUMP_DIR", str(graphs))
    # x=32 is a processor boundary for both 2 and 4 ranks. At 4 ranks the
    # isolated atom at 17.2 supplies a ghost to one otherwise empty partition.
    atoms = Atoms("Si6", cell=[64., 14., 14.], pbc=True, positions=[
        [17.2, 6., 6.], [28.65, 1.2, 6.3], [30.9, .2, 6.9],
        [32.4, 13.5, 7.6], [34.9, 12.9, 6.5], [37., 12.7, 7.5],
    ])
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(45)
        model = _model(family)
    expected, reference_edges, atomic_virial = _reference(model, atoms)
    path = export_lammps_package(model, tmp_path, backend="mliap", species=["Si"])
    validate_capabilities(read_manifest(path), mpi_ranks=4, kokkos=False)

    # All launches share the exported weights and the single-rank LAMMPS input.
    single = _invoke(tmp_path, atoms, package=path.name, mapping="Si", newton="on",
                     stress="stress/atom")
    if family == "painn":
        # Retain the original PaiNN TorchScript calibration regression.
        script, _ = prepare_lammps_torchscript(model)
        _compare(single, script(AseDataReader(cutoff=4., default_dtype=torch.double)(atoms)))
    for ranks in (1, 2, 4):
        actual = single if ranks == 1 else _distributed(tmp_path, ranks, len(atoms))
        edges = _edge_derivatives(graphs, ranks)
        assert edges.keys() == reference_edges.keys()
        for (i, j), derivative in edges.items():
            # The host bridge exposes local centers as i. Distributed MACE
            # evaluates the incoming (j,i) edge at -dr, so apply the chain rule.
            target = (-reference_edges[j, i] if family == "mace" and ranks > 1
                      else reference_edges[i, j])
            np.testing.assert_allclose(derivative, target, atol=2e-10, rtol=0.,
                                       err_msg=f"{ranks} ranks: edge {i} -> {j}")
        dump = (tmp_path / "dump").rename(tmp_path / f"dump-{ranks}")
        logfile = "single.log" if ranks == 1 else f"lammps-{ranks}.log"
        (tmp_path / "log.lammps").rename(tmp_path / logfile)
        graphs.rename(tmp_path / f"graphs-{ranks}")
        local = -np.loadtxt(dump, skiprows=9)[:, 5:] / BAR_A3_PER_EV
        np.testing.assert_allclose(local, atomic_virial, atol=2e-10, rtol=0.,
                                   err_msg=f"{ranks} ranks: atomic virial")
        _compare(actual, expected)
        if ranks == 1:
            single_virial = local
            continue
        for key, value, reference in zip(
            ("energy", "forces", "virial", "atomic_energy", "atomic_virial"),
            (*actual, local), (*single, single_virial), strict=True,
        ):
            np.testing.assert_allclose(value, reference, atol=2e-10, rtol=0.,
                                       err_msg=f"{ranks} ranks vs single: {key}")
