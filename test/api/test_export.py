"""Exercise the public export functions through Python and the console boundary."""

import json
from pathlib import Path

import pytest

from curator.api import convert_checkpoint, deploy
from curator.commands.convert import convert_main
from curator.commands.deploy import deploy_main


@pytest.mark.parametrize(
    ("mode", "filename"),
    [
        ("update", "input_converted.ckpt"), ("e3nn-to-cueq", "input_cueq.ckpt"),
        ("cueq-to-e3nn", "input_e3nn.ckpt"), ("mace-to-curator", "input_converted.ckpt"),
        ("curator-to-mace", "input_mace.ckpt"), ("single-to-multi", "input_multi.ckpt"),
        ("multi-to-single", "input_single.ckpt"),
    ],
)
def test_convert_preview_matches_cli(tmp_path, capsys, mode, filename):
    source = tmp_path / "input.ckpt"
    expected = convert_checkpoint(source, mode=mode, dry_run=True)
    assert expected["status"] == "preview" and expected["device"] == "cpu"
    assert expected["artifacts"]["model"] == str(tmp_path / filename)
    assert convert_main([str(source), "--" + mode, "--dry-run", "--json"]) == 0
    assert json.loads(capsys.readouterr().out) == expected
    assert not list(tmp_path.iterdir())


def test_scaling_and_domain_previews(tmp_path, capsys):
    source = tmp_path / "input.pt"
    result = convert_checkpoint(
        source, mode="upgrade-energy-scaling", comparison_data="test.traj@0:2", dry_run=True,
    )
    assert result["artifacts"] == {
        "model": str(tmp_path / "input_scaling_v1.model"),
        "comparison_report": str(tmp_path / "input_scaling_v1.comparison.json"),
    }
    assert convert_main([str(source), "--multi-to-single", "--domains", "0,1", "last", "--dry-run", "--json"]) == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["domains"] == [0, 1, "last"]
    assert plan["artifacts"]["model"] == str(tmp_path / "input_domains.pt")
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize(
    ("flags", "format", "filename"),
    [
        ([], "torchscript", "compiled_model.pt"),
        (["--mliap", "--element-types", "H", "O"], "mliap", "mliap_model.pt"),
        (["--python-object"], "python-object", "python_model.pth"),
    ],
)
def test_deploy_preview(tmp_path, capsys, monkeypatch, flags, format, filename):
    monkeypatch.chdir(tmp_path)
    argv = ["first.ckpt", "second.ckpt", "--uncertainty", "ensemble", *flags, "--dry-run", "--json"]
    assert deploy_main(argv) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["format"] == format and result["status"] == "preview"
    assert result["sources"] == ["first.ckpt", "second.ckpt"]
    assert result["uncertainty"]["method"] == "ensemble"
    assert result["artifacts"]["model"] == filename
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize(
    ("main", "flags", "message"),
    [
        (convert_main, ["--mode", "missing"], "mode"),
        (convert_main, ["--update", "--single-to-multi"], "only one"),
        (convert_main, ["--upgrade-energy-scaling"], "comparison-data"),
        (deploy_main, ["--mliap"], "element-types"),
        (deploy_main, ["--mliap", "--python-object"], "only one"),
        (deploy_main, ["--uncertainty", "mahalanobis"], "dataset"),
    ],
)
def test_invalid_request_emits_one_error_document(main, flags, message, tmp_path, capsys):
    out = tmp_path / "new" / "out.pt"
    assert main(["input.ckpt", *flags, "--out", str(out), "--json"]) != 0
    result = json.loads(capsys.readouterr().out)
    assert not result["ok"] and message in result["error"]["message"]
    assert not out.parent.exists()


def test_preserve_source(tmp_path):
    source = tmp_path / "input.ckpt"
    source.write_bytes(b"original")
    with pytest.raises(ValueError, match="preserve"):
        convert_checkpoint(source, mode="update", out=source)
    with pytest.raises(ValueError, match="preserve"):
        deploy([source, "second.ckpt"], out=source)
    assert source.read_bytes() == b"original"


def test_domain_round_trip_and_export(tmp_path, capsys):
    import torch
    from curator.model import NeuralNetworkPotential, Painn
    from curator.utils import load_model

    source = tmp_path / "original.ckpt"
    model = NeuralNetworkPotential(Painn(num_features=4, num_interactions=1, num_basis=3, cutoff=3.)).eval()
    torch.save(model, source)
    capsys.readouterr()
    multi = convert_checkpoint(source, mode="single-to-multi")
    assert multi["ok"] and multi["status"] == "completed"
    assert convert_main([multi["artifacts"]["model"], "--multi-to-single", "--domains", "0", "--json"]) == 0
    single = json.loads(capsys.readouterr().out)
    out = tmp_path / "nested" / "model.pth"
    assert deploy_main([single["artifacts"]["model"], "--python-object", "--target_path", str(out), "--json"]) == 0
    deployed = json.loads(capsys.readouterr().out)
    assert deployed["ok"] and deployed["status"] == "completed"
    assert Path(deployed["artifacts"]["model"]) == out
    restored = load_model(out, device="cpu")
    torch.testing.assert_close(restored.state_dict(), model.state_dict(), atol=0., rtol=0.)

    exported = deploy(source, out=tmp_path / "scripted.pt")
    assert exported["format"] == "torchscript" and exported["status"] == "completed"
    scripted = torch.jit.load(exported["artifacts"]["model"], map_location="cpu")
    torch.testing.assert_close(scripted.state_dict(), model.state_dict(), atol=0., rtol=0.)


def test_preview_merges_cfg_with_deploy_overrides(tmp_path):
    cfg = tmp_path / "deployment.yaml"
    cfg.write_text(
        "deploy:\n  uncertainty:\n    method: mahalanobis\n    dataset: default.traj\n"
        "    maha:\n      regularization: 0.01\n"
    )
    plan = deploy(
        "input.ckpt", cfg_path=cfg, dataset="chosen.traj", format="python-object",
        out=tmp_path / "new" / "export.pth", dry_run=True,
    )
    assert plan["uncertainty"]["dataset"] == "chosen.traj"
    assert plan["uncertainty"]["maha"]["regularization"] == 0.01
    assert plan["uncertainty"]["maha"]["kernel"] == "local-full-g"
    assert not (tmp_path / "new").exists()
    json.dumps(plan, allow_nan=False)


def test_never_publish_partial_or_overwrite_existing_export(tmp_path, monkeypatch):
    def fail(**kwargs):
        Path(kwargs["target_path"]).write_bytes(b"partial")
        raise RuntimeError("interrupted")

    monkeypatch.setattr("curator.commands.deploy.deploy", fail)
    target = tmp_path / "model.pt"
    with pytest.raises(RuntimeError, match="interrupted"):
        deploy("input.ckpt", out=target)
    assert not list(tmp_path.iterdir())
    target.write_bytes(b"existing")
    with pytest.raises(FileExistsError):
        deploy("input.ckpt", out=target)
    with pytest.raises(FileExistsError):
        convert_checkpoint("input.ckpt", mode="update", out=target)
    assert target.read_bytes() == b"existing"


@pytest.mark.parametrize("main", [convert_main, deploy_main])
def test_argument_error_is_json(main, capsys):
    with pytest.raises(SystemExit) as exc:
        main(["--json"])
    assert exc.value.code == 2
    result = json.loads(capsys.readouterr().out)
    assert not result["ok"] and result["error"]["type"] == "ArgumentError"


def test_lammps_json_preview_and_manifest_publish(tmp_path, capsys):
    import torch
    from curator.layer import GradientOutput, PairwiseDistance
    from curator.model import MTP, NeuralNetworkPotential
    from curator.simulate.lammps_package import read_manifest

    source = tmp_path / "potential.pth"
    out = tmp_path / "bundle"
    argv = [str(source), "--target", "lammps", "--backend", "native_cuda",
            "--no-reference-fallback", "-o", str(out), "--json"]
    assert deploy_main([*argv, "--dry-run"]) == 0
    preview = json.loads(capsys.readouterr().out)
    assert preview == deploy(source, format="lammps", out=out, backend="native_cuda",
                             reference_fallback=False, dry_run=True)
    assert preview["artifacts"]["model"] == str(out / "model.json")
    assert not out.exists()

    model = NeuralNetworkPotential(MTP(cutoff=4., n_max=2, max_level=8, species=["Si"]),
                                   [PairwiseDistance()], [GradientOutput()])
    torch.save(model.float().eval(), source)
    assert deploy_main(argv) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["status"] == "completed"
    path = Path(result["artifacts"]["model"])
    before = path.read_bytes()
    info = read_manifest(path)
    assert info["backend"] == "native_cuda" and "fallback" not in info
    with pytest.raises(FileExistsError):
        deploy(source, format="lammps", out=out)
    assert path.read_bytes() == before
