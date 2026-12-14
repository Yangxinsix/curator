"""Exercise the minimal edge-only contract accepted by the pair style."""

import pytest
import torch

from curator.commands.deploy import deploy, prepare_lammps_torchscript
from curator.layer import GlobalRescaleShift, GradientOutput, PairwiseDistance, Strain
from curator.layer.utils import find_layer_by_name_recursive
from curator.model import MTP, NEP, NeuralNetworkPotential, Painn


def _model(kind, *, outputs=("forces",), scale_first=False):
    torch.manual_seed(43)
    if kind == "painn":
        rep = Painn(1, 6, 4., num_basis=4)
    elif kind == "mtp":
        rep = MTP(cutoff=4., n_max=2, max_level=8, species=["Si"])
    else:
        rep = NEP(cutoff=4., n_max_radial=2, n_max_angular=2, num_neurons=6, species=["Si"])
    scale = GlobalRescaleShift()
    scale.scales[0].scale.fill_(1.7)
    scale.shifts[0].shift.fill_(-0.32)
    scale.atomic_shifts[0].values[14] = 0.73
    scale.atomic_shifts[0].enabled.fill_(True)
    gradient = GradientOutput(model_outputs=list(outputs))
    layers = [scale, gradient] if scale_first else [gradient, scale]
    return NeuralNetworkPotential(rep, [PairwiseDistance()], layers).double().eval()


def _edges(vectors, *, self_image=False):
    atoms = 1 if self_image else 2
    edges = torch.tensor([[0, atoms - 1], [atoms - 1, 0]])[:len(vectors)]
    return {
        "n_atoms": torch.tensor([atoms]),
        "atomic_numbers": torch.full((atoms,), 14),
        "_n_pairs": torch.tensor([len(edges)]),
        "_edge_index": edges,
        "_edge_difference": vectors.clone(),
    }


VECTORS = torch.tensor([[1.23, -0.72, 0.34], [-1.23, 0.72, -0.34]], dtype=torch.double)


def _strain_virial(model):
    # Strain the already image-corrected vectors. No unwrapped coordinates needed.
    step = 2e-6
    values = []
    for i, j in ((0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1)):
        delta = torch.zeros_like(VECTORS)
        delta[:, j] = step * VECTORS[:, i]
        left = model(_edges(VECTORS - delta))["energy"]
        right = model(_edges(VECTORS + delta))["energy"]
        values.append((left - right).detach() / (2 * step))
    return torch.stack(values, dim=-1)


@pytest.mark.parametrize("kind", ["painn", "mtp", "nep"])
def test_deploy_energy_force_adds_scaled_virial(kind, tmp_path):
    model = _model(kind)
    reference = model(_edges(VECTORS))
    assert set(reference) == {"energy", "forces"}
    expected = _strain_virial(model)
    assert expected.abs().min() > 1e-8
    source = tmp_path / "potential.pth"
    target = tmp_path / "export.pt"
    torch.save(model.train(), source)
    deploy(str(source), target_path=str(target), device="cpu")
    loaded = torch.jit.load(str(target), map_location="cpu")
    result = loaded(_edges(VECTORS))
    for key, value in reference.items():
        torch.testing.assert_close(result[key], value)
    torch.testing.assert_close(result["virial"], expected, atol=2e-9, rtol=2e-7)


@pytest.mark.parametrize("kind", ["painn", "mtp", "nep"])
def test_lammps_probe_includes_atomic_energy_and_self_image_virial(kind, tmp_path):
    model = _model(kind, outputs=("forces", "stress"), scale_first=True)
    expected = model(_edges(VECTORS, self_image=True))
    # A training-time strain input needs a cell, absent from the LAMMPS graph.
    model.input_modules.insert(0, Strain())
    scripted, outputs = prepare_lammps_torchscript(model)
    assert set(outputs) == {"energy", "atomic_energy", "forces", "virial"}
    target = tmp_path / "package.pt"
    cutoff = str(find_layer_by_name_recursive(scripted, "cutoff")).encode("ascii")
    scripted.save(str(target), _extra_files={"cutoff": cutoff})
    metadata = {"cutoff": b""}
    loaded = torch.jit.load(str(target), map_location="cpu", _extra_files=metadata)
    assert float(metadata["cutoff"]) == 4.
    result = loaded(_edges(VECTORS, self_image=True))
    assert set(result) == set(outputs)
    torch.testing.assert_close(result["energy"], expected["energy"])
    torch.testing.assert_close(result["atomic_energy"], result["energy"])
    torch.testing.assert_close(result["forces"], torch.zeros((1, 3), dtype=torch.double))
    assert result["virial"].abs().min() > 1e-8
    pair = loaded(_edges(VECTORS))
    torch.testing.assert_close(pair["atomic_energy"].sum(), pair["energy"].sum())
    empty = loaded(_edges(VECTORS[:0]))
    torch.testing.assert_close(empty["atomic_energy"].sum(), empty["energy"].sum())
    assert torch.count_nonzero(empty["forces"]) == torch.count_nonzero(empty["virial"]) == 0


def test_public_export_preserves_stress_and_derives_virial_without_cell(tmp_path):
    model = _model("painn", outputs=("forces", "stress"))
    target = tmp_path / "stress.pt"
    deploy(model, target_path=str(target), device="cpu")
    loaded = torch.jit.load(str(target))
    result = loaded(dict(_edges(VECTORS), cell=3. * torch.eye(3, dtype=torch.double)))
    torch.testing.assert_close(result["stress"] * -27., result["virial"])
    torch.testing.assert_close(loaded(_edges(VECTORS))["virial"], result["virial"])


def test_non_derivative_output_stays_unchanged_on_public_export(tmp_path):
    model = _model("painn")
    model = NeuralNetworkPotential(model.representation, [PairwiseDistance()], []).eval()
    target = tmp_path / "energy.pt"
    deploy(model, target_path=str(target), device="cpu")
    assert set(torch.jit.load(str(target))(_edges(VECTORS))) == {"energy"}
    with pytest.raises(ValueError, match="edge gradients"):
        prepare_lammps_torchscript(model)


def test_lammps_rejects_legacy_derivative_scaling():
    model = _model("painn")
    model.set_energy_derivative_scaling(0)
    with pytest.raises(ValueError, match="version 1"):
        prepare_lammps_torchscript(model)


@pytest.mark.parametrize("backend", ["auto", "torchscript", "native_cuda"])
def test_lammps_package_cli(tmp_path, backend):
    from curator.commands.deploy import deploy_main
    from curator.simulate.lammps_package import read_manifest

    source = tmp_path / "source.pth"
    potential = _model("mtp").float()
    potential.output_modules[-1] = GlobalRescaleShift([dict(key="energy", scale_by=1.73, shift_by=-.32)])
    torch.save(potential, source)
    target = tmp_path / "package"
    argv = [str(source), "--target", "lammps", "--target-path", str(target)]
    if backend != "auto":
        argv += ["--backend", backend]
    if backend == "native_cuda":
        argv.append("--no-reference-fallback")
    manifest = deploy_main(argv)
    assert manifest == target / "model.json"
    info = read_manifest(manifest)
    assert info["backend"] == ("mliap" if backend == "auto" else backend)
    assert info["species"] == ["Si"] and "fallback" not in info


@pytest.mark.parametrize("flags", [
    ["--target", "lammps", "--mliap"],
    ["--target", "lammps", "--python-object"],
    ["--target", "lammps", "--backend", "torchscript", "--no-reference-fallback"],
    ["--no-reference-fallback"], ["--backend", "mliap"], ["--head", "0"],
])
def test_target_specific_cli_flags(flags):
    from curator.commands.deploy import _parse_args

    with pytest.raises(SystemExit):
        _parse_args(["source.pth", *flags])


@pytest.mark.parametrize("arguments, configured", [
    (["--dataset", "cli.traj"], {"method": "mahalanobis"}),
    (["--uncertainty", "mahalanobis"], {"dataset": "cli.traj"}),
])
def test_package_cli_combines_uncertainty_overrides_and_configuration(
    tmp_path, monkeypatch, arguments, configured,
):
    from omegaconf import OmegaConf
    from curator.commands.deploy import deploy_main

    configured["maha"] = {"kernel": "local-gnn", "regularization": .012}
    cfg = OmegaConf.create({"deploy": {"uncertainty": configured}})
    monkeypatch.setattr("curator.config_utils.read_user_config", lambda *args, **kwargs: cfg)
    monkeypatch.setattr("curator.utils.load_models", lambda *args, **kwargs: [_model("painn")])
    captured = {}
    monkeypatch.setattr(
        "curator.simulate.lammps_package.export_lammps_package",
        lambda *args, **kwargs: captured.update(kwargs),
    )
    deploy_main(["training.ckpt", "--target", "lammps", "--cfg_path", str(tmp_path / "u.yaml"), *arguments])
    spec = captured["uncertainty_spec"]
    assert spec["dataset"] == "cli.traj" and spec["method"] == "mahalanobis"
    assert spec["maha"]["kernel"] == "local-gnn" and spec["maha"]["regularization"] == .012
