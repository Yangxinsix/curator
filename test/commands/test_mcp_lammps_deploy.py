"""Exercise the local deploy_model tool without starting or contacting a server."""
import json
from pathlib import Path
import subprocess

import pytest

from curator_mcp import server


@pytest.mark.parametrize("backend,head,reference", [
    ("auto", 1, True),
    ("native_cuda", None, True),
    ("native_cuda", None, False),
])
def test_mcp_uses_the_deployment_subprocess(tmp_path, monkeypatch, backend, head, reference):
    import torch
    from curator.layer import GradientOutput, PairwiseDistance
    from curator.model import MTP, NeuralNetworkPotential, Painn, convert_single_to_multi_domain
    from curator.simulate.lammps_package import read_manifest

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    if head is not None:
        model = NeuralNetworkPotential(Painn(1, 6, 4., num_basis=3), [PairwiseDistance()], [GradientOutput()])
        model = convert_single_to_multi_domain(model, domains=["0", "1"])
    else:
        rep = MTP(cutoff=4., n_max=2, max_level=8, species=["Si"])
        model = NeuralNetworkPotential(rep, [PairwiseDistance()], [GradientOutput()])
    source = tmp_path / "source.pth"
    torch.save(model.float().eval(), source)
    out = tmp_path / "package"
    result = server.deploy_model(str(source), format="lammps", out=str(out), element_types=["Si"],
                                 backend=backend, head=head, reference_fallback=reference)
    assert result["ok"], Path(result["artifacts"]["stderr"]).read_text()
    assert result["model_path"] == result["artifacts"]["model"] == str(out / "model.json")
    info = read_manifest(result["model_path"])
    capabilities = result["capabilities"]
    assert capabilities["backend"] == info["backend"] == ("mliap" if backend == "auto" else backend)
    assert capabilities["head"] == info["head"] == head
    assert capabilities["outputs"] == info["capabilities"]["outputs"]
    assert capabilities["runtime"] == info["runtime"]
    assert capabilities["species"] == ["Si"]
    assert Path(result["artifacts"]["payload"]) == out / info["payload"]["path"]
    expect_reference = backend == "native_cuda" and reference
    assert capabilities["reference_fallback"] is expect_reference
    if expect_reference:
        assert Path(result["artifacts"]["reference"]) == out / info["fallback"]["payload"]["path"]
    else:
        assert "fallback" not in info and "reference" not in result["artifacts"]
    recorded = json.loads((out / "deploy_manifest.json").read_text())
    assert recorded["ok"] and recorded["capabilities"] == capabilities


@pytest.mark.parametrize("format,target,mliap", [
    ("torchscript", "torchscript_model.pt", False),
    ("lammps_pair_curator", "pair_curator_model.pt", False),
    ("lammps-mliap", "mliap_model.pt", True),
    ("mliap_kk", "mliap_model.pt", True),
])
def test_legacy_requests_stay_unchanged(format, target, mliap, tmp_path, monkeypatch):
    def run(command, **kwargs):
        (tmp_path / target).write_bytes(b"model")
        return subprocess.CompletedProcess(command, 0, "", "")

    monkeypatch.setattr(subprocess, "run", run)
    result = server.deploy_model("source.ckpt", format, ["Si"], str(tmp_path))
    assert result["ok"]
    assert json.loads(Path(result["artifacts"]["request"]).read_text()) == {
        "model_path": "source.ckpt", "target_path": str(tmp_path / target), "device": "cpu",
        "load_weights_only": False, "cfg_path": None, "return_model": False,
        "lammps_mliap": mliap, "element_types": ["Si"],
    }


def test_mcp_rejects_damaged_package_even_after_successful_exit(tmp_path, monkeypatch):
    def run(command, **kwargs):
        (tmp_path / "weights.pt").write_bytes(b"damaged")
        (tmp_path / "model.json").write_text(json.dumps({
            "schema": "curator.lammps.model", "version": 1, "backend": "torchscript",
            "species": ["Si"], "units": "metal", "cutoff": 4., "runtime": {"mpi": False},
            "capabilities": {"outputs": ["energy", "forces"]},
            "payload": {"path": "weights.pt", "format": "torchscript", "sha256": "0" * 64},
        }))
        return subprocess.CompletedProcess(command, 0, "", "")

    monkeypatch.setattr(subprocess, "run", run)
    result = server.deploy_model("source.ckpt", format="lammps", backend="torchscript", out=str(tmp_path))
    assert not result["ok"] and result["error_info"]["type"] == "InvalidLammpsPackage"
    assert "checksum" in result["error_info"]["message"]
    assert not json.loads(Path(result["artifacts"]["manifest"]).read_text())["ok"]


def test_mcp_package_options_and_reservation(tmp_path, monkeypatch):
    monkeypatch.setattr(subprocess, "run", lambda *a, **kw: pytest.fail("unexpected subprocess"))
    result = server.deploy_model("source.ckpt", backend="mliap", out=str(tmp_path))
    assert not result["ok"] and "format='lammps'" in result["error_info"]["message"]
    manifest = tmp_path / "model.json"
    manifest.write_text("previous")
    result = server.deploy_model("source.ckpt", format="lammps", out=str(tmp_path))
    assert result["error_info"]["type"] == "OutputDirectoryInUse"
    assert manifest.read_text() == "previous"
