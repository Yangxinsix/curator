"""Model-package portability and deployment contracts. No running LAMMPS required."""
import hashlib
import json

import pytest

from curator.simulate.lammps_package import (
    is_lammps_package, manifest_path, read_manifest, validate_capabilities,
)


@pytest.fixture
def package(tmp_path):
    def entry(backend, filename, format):
        (tmp_path / filename).write_bytes(b"payload")
        return dict(backend=backend, runtime={"mpi": False, "newton": "on"},
                    payload=dict(path=filename, format=format, sha256=hashlib.sha256(b"payload").hexdigest()))

    manifest = dict(schema="curator.lammps.model", version=1, species=["H", "O"], units="metal",
                    cutoff=4.5, capabilities={"outputs": ["energy", "forces", "virial"]},
                    **entry("native_cuda", "model.cdesc", "cdesc"),
                    fallback=entry("mliap", "reference.pt", "python"))
    manifest_path(tmp_path).write_text(json.dumps(manifest))
    return tmp_path


def test_package_selection_and_requirements(package):
    assert is_lammps_package(package) and is_lammps_package(package / "model.json")
    assert not is_lammps_package(package / "model.cdesc")
    info = read_manifest(package)
    validate_capabilities(info, species=["H", "O"], kokkos=True, required_outputs=["virial"])
    validate_capabilities(info, use_fallback=True, kokkos=False)
    with pytest.raises(ValueError, match="type order"):
        validate_capabilities(info, species=["O", "H"])
    with pytest.raises(ValueError, match="units metal"):
        validate_capabilities(info, units="real")
    with pytest.raises(ValueError, match="one MPI rank"):
        validate_capabilities(info, mpi_ranks=2, use_fallback=True)
    with pytest.raises(ValueError, match="Kokkos"):
        validate_capabilities(info, kokkos=False)
    with pytest.raises(ValueError, match="required LAMMPS outputs"):
        validate_capabilities(info, required_outputs=["atomic_charge"])


@pytest.mark.parametrize("filename", ["model.cdesc", "reference.pt"])
def test_package_checks_every_payload(package, filename):
    (package / filename).write_bytes(b"modified")
    with pytest.raises(ValueError, match="checksum"):
        read_manifest(package)
    read_manifest(package, verify=False)
    (package / filename).unlink()
    with pytest.raises(FileNotFoundError):
        read_manifest(package, verify=False)


@pytest.mark.parametrize("name", ["../escape", "/outside", r"C:\outside", r"..\outside", "x\x00.pt", "symlink"])
def test_payload_stays_inside_package(package, name):
    info = read_manifest(package)
    info["fallback"]["payload"]["path"] = name
    (package / "symlink").symlink_to(package.parent / "outside")
    manifest_path(package).write_text(json.dumps(info))
    with pytest.raises(ValueError, match="stay inside"):
        read_manifest(package, verify=False)


@pytest.mark.parametrize("key,value", [
    ("version", True), ("version", 2), ("cutoff", 0), ("cutoff", float("inf")), ("species", ["H", "H"]),
    ("model_species", ["H", "Cu"]), ("energy_derivative_scaling_version", 0), ("dtype", "float16"),
    ("capabilities", {"outputs": ["energy"]}),
    ("species", ["Invalid"]), ("units", "real"), ("backend", "torchscript"), ("runtime", {"mpi": "no"}),
])
def test_package_rejects_invalid_manifest_fields(package, key, value):
    info = read_manifest(package)
    info[key] = value
    manifest_path(package).write_text(json.dumps(info))
    with pytest.raises(ValueError):
        read_manifest(package)


@pytest.mark.parametrize("digest", [None, "F" * 64, "a" * 63, "z" * 64])
def test_skip_verification_still_requires_valid_checksum_syntax(package, digest):
    info = read_manifest(package)
    info["payload"]["sha256"] = digest
    manifest_path(package).write_text(json.dumps(info))
    with pytest.raises(ValueError, match="SHA-256"):
        read_manifest(package, verify=False)


@pytest.mark.parametrize("unsupported", [dict(charges=True), dict(force_closure=False)])
def test_incomplete_electrostatics_cannot_run_on_this_bridge(package, unsupported):
    info = read_manifest(package)
    info["capabilities"].update(unsupported)
    with pytest.raises(ValueError, match="QEq"):
        validate_capabilities(info)


def _potential():
    import torch
    from curator.layer import GlobalRescaleShift, GradientOutput, PairwiseDistance
    from curator.model import NeuralNetworkPotential, Painn

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(127)
        rep = Painn(1, 6, 4., num_basis=3)
        rep.species = ["H", "O"]
        scale = GlobalRescaleShift(heads=[dict(key="energy", scale_by=2.5, shift_by=-.4)])
        return NeuralNetworkPotential(rep, [PairwiseDistance()], [GradientOutput(), scale]).double()


@pytest.mark.parametrize("backend", ["auto", "torchscript"])
def test_eager_and_scripted_payloads_preserve_calibrated_outputs_and_type_order(tmp_path, backend):
    from types import SimpleNamespace
    import torch
    from curator.simulate.lammps_package import export_lammps_package

    model = _potential()
    path = export_lammps_package(model, tmp_path, species=["O", "H"], backend=backend)
    assert model.training
    assert model.output_modules[0].model_outputs == ["forces"]
    info = read_manifest(path)
    assert info["backend"] == ("mliap" if backend == "auto" else "torchscript")
    assert info["species"] == ["O", "H"] and info["model_species"] == ["H", "O"]
    assert info["dtype"] == "float64" and info["energy_derivative_scaling_version"] == 1
    assert len(info["parameter_sha256"]) == 64
    outputs = ["energy", "atomic_energy", "forces", "virial"]
    if backend == "auto":
        outputs.append("atomic_virial")
    assert info["capabilities"]["outputs"] == outputs
    assert info["runtime"]["mpi"] is (backend == "auto")
    if backend == "auto":
        validate_capabilities(info, mpi_ranks=4, kokkos=False)
        validate_capabilities(info, mpi_ranks=2, kokkos=True)
        # A package exported with the old host-only bridge keeps its limit.
        info["runtime"]["mpi_host_only"] = True
        with pytest.raises(ValueError, match="brick"):
            validate_capabilities(info, mpi_ranks=2, kokkos=True)
        info["runtime"]["mpi_host_only"] = False
    payload = tmp_path / info["payload"]["path"]
    vectors = torch.tensor([[.7, -.28, .3], [-.7, .28, -.3]], dtype=torch.double)
    edges = torch.tensor([[0, 1], [1, 0]])
    graph = {"n_atoms": torch.tensor([2]), "atomic_numbers": torch.tensor([8, 1]),
             "_edge_index": edges, "_edge_difference": vectors, "_n_pairs": torch.tensor([2])}
    reference = model.eval()(graph)
    if backend == "auto":
        wrapper = torch.load(payload, map_location="cpu", weights_only=False)
        assert wrapper.dtype == torch.float64
        captured = []
        data = SimpleNamespace(nlocal=2, ntotal=2, elems=torch.arange(2), npairs=2, tags=torch.arange(2),
                               pair_i=edges[:, 0], pair_j=edges[:, 1], rij=vectors.detach(),
                               update_pair_forces=captured.append)
        wrapper.compute_forces(data)
        assert data.energy == pytest.approx(reference["energy"].item(), abs=1e-10)
        derivatives = torch.as_tensor(captured[0])
        forces = derivatives - derivatives.flip(0)
    else:
        meta = {"cutoff": b""}
        scripted = torch.jit.load(str(payload), _extra_files=meta)
        assert float(meta["cutoff"]) == 4.
        actual = scripted(graph)
        torch.testing.assert_close(actual["energy"], reference["energy"])
        torch.testing.assert_close(actual["atomic_energy"].sum(), reference["energy"].sum())
        assert actual["virial"].shape == (1, 6)
        forces = actual["forces"]
    torch.testing.assert_close(forces, reference["forces"])


def test_domain_selection_is_required_and_persisted(tmp_path):
    import torch
    from curator.model import convert_single_to_multi_domain
    from curator.simulate.lammps_package import export_lammps_package

    model = convert_single_to_multi_domain(_potential(), domains=["0", "1"]).double()
    with torch.no_grad():
        model.representation.readout.domain_modules["1"].readout_mlp[-1].linear.bias.add_(1.)
    with pytest.raises(ValueError, match="require --head"):
        export_lammps_package(model, tmp_path, species=["H", "O"])
    with pytest.raises(ValueError, match="Unknown head"):
        export_lammps_package(model, tmp_path, head=4, species=["H", "O"])
    path = export_lammps_package(model, tmp_path, head=1, species=["H", "O"])
    info = read_manifest(path)
    wrapper = torch.load(path.parent / info["payload"]["path"], map_location="cpu", weights_only=False)
    assert info["head"] == wrapper.head == 1


def test_ensemble_keeps_uncertainty_and_rejects_unsupported_executors(tmp_path):
    import torch
    from curator.model import EnsembleModel
    from curator.simulate.lammps_package import export_lammps_package

    ensemble = EnsembleModel([_potential(), _potential()], per_atom_uncertainty=True)
    path = export_lammps_package(ensemble, tmp_path, uncertainty_spec={"method": "ensemble"})
    info = read_manifest(path)
    assert info["runtime"]["uncertainty_bridge_required"]
    assert "energy_sd" in info["capabilities"]["scalar_uncertainty"]
    assert "force_sd_per_atom" in info["capabilities"]["per_atom_uncertainty"]
    validate_capabilities(info, required_outputs=["energy_sd", "force_sd_per_atom"])
    wrapper = torch.load(path.parent / info["payload"]["path"], map_location="cpu", weights_only=False)
    assert wrapper.require_uncertainty_bridge
    for backend in ("torchscript", "native"):
        with pytest.raises(ValueError, match="cannot drop"):
            export_lammps_package(ensemble, tmp_path, backend=backend)
    assert read_manifest(path) == info


def test_mahalanobis_is_present_after_fitting_and_export(tmp_path):
    from ase import Atoms
    from ase.io import write
    from curator.simulate.lammps_package import export_lammps_package

    dataset = tmp_path / "sample.traj"
    write(dataset, [Atoms("H2", positions=[[0., 0., 0.], [d, 0., 0.]]) for d in (.7, 1., 1.5)])
    path = export_lammps_package(_potential().float(), tmp_path,
                                 uncertainty_spec={"method": "mahalanobis", "dataset": str(dataset)})
    info = read_manifest(path)
    assert info["capabilities"]["scalar_uncertainty"] == ["maha_dist"]
    assert info["runtime"]["uncertainty_bridge_required"]


def test_no_deployment_of_nonconservative_or_charge_models(tmp_path):
    from curator.layer import ChargeEquilibration
    from curator.simulate.lammps_package import export_lammps_package

    source = _potential()
    source.set_energy_derivative_scaling(0)
    with pytest.raises(ValueError, match="version 1"):
        export_lammps_package(source, tmp_path)
    source.set_energy_derivative_scaling(1)
    source.output_modules[0].grad_on_edge_diff = False
    with pytest.raises(ValueError, match="conservative"):
        export_lammps_package(source, tmp_path)
    source.output_modules.append(ChargeEquilibration(num_features=6))
    with pytest.raises(ValueError, match="QEq"):
        export_lammps_package(source, tmp_path)
    assert not is_lammps_package(tmp_path)


_DESCRIPTORS = ("mtp", "nep", "ace", "cace", "dpa4c")


def _descriptor_potential(family):
    from curator.layer import GradientOutput, PairwiseDistance
    from curator.model import ACE, CACE, MTP, NEP, NeuralNetworkPotential
    from curator.model.dpa4c import DPA4C

    options = dict(species=["O", "H"], cutoff=4., avg_num_neighbors=4.5)
    if family == "mtp":
        rep = MTP(**options, n_max=2, max_level=8)
    elif family == "ace":
        rep = ACE(**options, n_max=2, l_max=1, correlation=2)
    elif family == "cace":
        rep = CACE(**options, num_raw_radial=2, num_radial=2, embedding_dim=2, readout_hidden_features=[6])
    elif family == "dpa4c":
        rep = DPA4C(species=["O", "H"], cutoff=4., channels=8, n_radial=4, readout_hidden_features=[96] * 3)
    else:
        rep = NEP(**options, n_max_radial=1, n_max_angular=2, l_max=2, num_neurons=4, angular_cutoff=5.)
    return NeuralNetworkPotential(rep, [PairwiseDistance()], [GradientOutput()]).float()


@pytest.mark.parametrize("family", _DESCRIPTORS)
def test_descriptor_torchscript_package(tmp_path, family):
    import torch
    from curator.simulate.lammps_package import export_lammps_package

    model = _descriptor_potential(family)
    model.representation.set_inference_backend("native")
    path = export_lammps_package(model, tmp_path, species=["O", "H"], backend="torchscript")
    info = read_manifest(path)
    assert info["backend"] == "torchscript" and info["family"] == family
    assert model.representation.inference_backend == "native"
    torch.jit.load(str(path.parent / info["payload"]["path"]), map_location="cpu")


@pytest.mark.parametrize("family", _DESCRIPTORS)
def test_native_is_explicit_and_can_bundle_a_cpu_reference(tmp_path, family):
    import torch
    from curator.simulate.lammps_package import export_lammps_package

    source = _descriptor_potential(family)
    path = export_lammps_package(source, tmp_path, species=["O", "H"], backend="native")
    info = read_manifest(path)
    assert info["backend"] == "native_cuda" and info["runtime"]["kokkos_required"]
    assert info["runtime"]["mpi"] and info["runtime"]["mpi_single_node"]
    validate_capabilities(info, mpi_ranks=2, kokkos=True)
    with pytest.raises(ValueError, match="requires Kokkos"):
        validate_capabilities(info, mpi_ranks=2, kokkos=False)
    with pytest.raises(ValueError, match="host brick"):
        validate_capabilities(info, mpi_ranks=2, kokkos=True, use_fallback=True)
    assert info["model_species"] == ["H", "O"] and info["species"] == ["O", "H"]
    assert info["cutoff"] == (5. if family == "nep" else 4.)
    assert info["family"] == family
    assert (tmp_path / info["payload"]["path"]).read_bytes().startswith(b"CDESC")
    fallback = info["fallback"]
    assert fallback["backend"] == "mliap" and fallback["runtime"]["python_required"]
    wrapper = torch.load(tmp_path / fallback["payload"]["path"], map_location="cpu", weights_only=False)
    assert wrapper.element_types == info["species"]
    assert wrapper.rcutfac * 2 == info["cutoff"]
    for key, tensor in source.state_dict().items():
        torch.testing.assert_close(wrapper.model.state_dict()[key], tensor)

    direct = export_lammps_package(source, tmp_path / "direct", backend="native_cuda", reference_fallback=False)
    assert "fallback" not in read_manifest(direct)
    assert not list(direct.parent.glob("reference*.pt"))


def test_neighbor_limit_checked_before_lammps_disables_internal_graph(tmp_path):
    from curator.simulate.lammps_package import export_lammps_package

    model = _potential()
    from curator.data import BatchNeighborList
    from curator.layer import PairwiseDistance

    model.input_modules[0] = PairwiseDistance(
        compute_neighbor_list=True, cutoff=4., batch_neighbor_list=BatchNeighborList(4., max_neighbors=8),
    )
    with pytest.raises(ValueError, match="max_neighbors"):
        export_lammps_package(model, tmp_path)


def test_multiple_exports_are_isolated_from_source_and_each_other(tmp_path):
    from curator.simulate.lammps_package import export_lammps_package

    source = tmp_path / "model.pt"
    source.write_bytes(b"original checkpoint")
    first = export_lammps_package(_potential(), tmp_path / "first.json")
    other = _potential()
    other.output_modules[-1].shifts[0].shift.fill_(23.0)
    second = export_lammps_package(other, tmp_path / "second.json")
    assert source.read_bytes() == b"original checkpoint"
    assert read_manifest(first)["payload"]["path"] != read_manifest(second)["payload"]["path"]
