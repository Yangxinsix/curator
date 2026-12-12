"""CPU evaluation and command round trips using tiny labeled structures."""
import json
from pathlib import Path

import numpy as np
import pytest
import torch
from ase import Atoms
from ase.calculators.singlepoint import SinglePointCalculator
from ase.io import write

from curator.api import evaluate, evaluate_config, prepare_config
from curator.commands.evaluate import evaluate_main


class Zero(torch.nn.Module):
    model_outputs = ["energy", "forces"]

    def forward(self, graph):
        assert not self.training and "energy" not in graph and "forces" not in graph
        return {"energy": torch.zeros_like(graph["n_atoms"], dtype=torch.float),
                "forces": torch.zeros_like(graph["positions"])}


@pytest.fixture
def data(tmp_path):
    first = Atoms("HH", positions=[[0, 0, 0], [1, 0, 0]])
    first.calc = SinglePointCalculator(first, energy=4., forces=np.ones((2, 3)))
    path = tmp_path / "sample.traj"
    write(path, [first, Atoms("H")])
    return path


def test_loaded_module_and_checkpoint_agree_without_overwriting(tmp_path, data):
    module = Zero()
    checkpoint = tmp_path / "best_epoch=1.ckpt"
    torch.save({"model": module}, checkpoint)
    memory = evaluate(module, data)
    assert memory["ok"] and memory["status"] == "completed" and memory["artifacts"] == {}
    assert memory["metrics"]["num_structures"] == 2
    assert memory["label_counts"] == {"energy": 1, "forces": 2}
    assert memory["metrics"]["energy"]["mae_per_atom"] == 2.
    assert memory["metrics"]["forces"]["mae"] == 1.
    out = tmp_path / "out"
    disk = evaluate(checkpoint, [data], out=out, save_data=True)
    assert disk["metrics"] == memory["metrics"]
    path = Path(disk["artifacts"]["metrics"])
    assert path == out / "sample" / "metrics.json"
    assert json.loads(path.read_text()) == disk["metrics"]
    with np.load(disk["artifacts"]["results"]) as stored:
        assert stored["energy_frame_index"].tolist() == [0]
    with pytest.raises(FileExistsError):
        evaluate(module, data, out=out)
    assert json.loads(path.read_text()) == disk["metrics"]
    json.dumps(disk, allow_nan=False)


def test_no_labels_or_nonfinite_metrics_are_not_success(tmp_path, data):
    bare = tmp_path / "bare.traj"
    write(bare, Atoms("H"))
    out = tmp_path / "out"
    with pytest.raises(ValueError, match="No reference labels"):
        evaluate(Zero(), bare, out=out)

    class Nonfinite(Zero):
        def forward(self, graph):
            result = super().forward(graph)
            result["energy"][0] = float("nan")
            return result

    with pytest.raises(ValueError, match="Non-finite"):
        evaluate(Nonfinite(), data, out=out, save_data=True)
    assert not list(out.iterdir())


def test_jax_config_preserves_run_path_and_uses_domain(tmp_path, monkeypatch):
    from curator.backends.jax import runner

    out = tmp_path / "jax"
    config = prepare_config("evaluate", {
        "model_path": "selected.npz", "datapath": "input.traj", "run_path": str(out),
        "training_backend": "jax", "jax": {"domain": "first", "properties": ["energy"]},
    })

    def fake_jax(cfg):
        assert cfg.device == "cpu" and cfg.jax.domain == "first" and cfg.jax.properties == ["energy"]
        metrics = {"num_structures": 1, "energy": {"count": 1, "mae": 0.25}}
        root = Path(cfg.run_path)
        (root / "metrics.json").write_text(json.dumps(metrics))
        (root / "evaluation.json").write_text("{}")
        return metrics

    monkeypatch.setattr(runner, "evaluate", fake_jax)
    result = evaluate_config(config)
    assert config.run_path == str(out)
    assert result["training_backend"] == "jax" and result["label_counts"] == {"energy": 1}
    assert Path(result["artifacts"]["metrics"]) == out / "metrics.json"
    assert Path(result["artifacts"]["evaluation"]).is_file()


@pytest.mark.parametrize("flag", ["-h", "--help"])
def test_help_shows_explicit_options(flag, capsys):
    with pytest.raises(SystemExit) as exc:
        evaluate_main([flag])
    assert exc.value.code == 0
    message = capsys.readouterr().out
    assert "--training-backend" in message and "--dry-run" in message


def test_dry_run_cli_styles_are_lightweight(tmp_path, capsys):
    out = tmp_path / "missing"
    for args in (
        ["--model", "best.npz", "--data", "samples.traj", "--training-backend", "jax", "--out", str(out)],
        ["model_path=best.npz", "datapath=samples.traj", "training_backend=jax", f"run_path={out}"],
    ):
        assert evaluate_main([*args, "--dry-run", "--json"]) == 0
        result = json.loads(capsys.readouterr().out)
        assert result["status"] == "preview" and not result["missing"]
        assert result["config"]["device"] == "cpu"
    assert not out.exists()


def test_cli_json_returns_measurements_and_errors(tmp_path, capsys, data):
    checkpoint = tmp_path / "best_val=3.ckpt"
    torch.save({"model": Zero()}, checkpoint)
    args = [str(data), str(checkpoint), "--device", "cpu", "--out", str(tmp_path / "out"),
            "--no-plot", "--json"]
    assert evaluate_main(args) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["metrics"]["energy"]["mae"] == 4.
    assert evaluate_main(args) == 1
    assert json.loads(capsys.readouterr().out)["error"]["type"] == "FileExistsError"


def test_json_syntax_errors_are_machine_readable(capsys):
    with pytest.raises(SystemExit) as exc:
        evaluate_main(["--batch-size", "invalid", "--json"])
    assert exc.value.code == 2
    assert json.loads(capsys.readouterr().out)["error"]["type"] == "ArgumentError"


def test_jax_nonfinite_results_never_reach_output(tmp_path, monkeypatch):
    from curator.backends.jax import runner

    def invalid(cfg):
        assert cfg.model_path == "model.npz" and cfg.jax.properties == ["energy"]
        assert cfg.device == "cpu" and cfg.jax.domain == "a"
        metrics = {"energy": {"count": 1, "mae": float("nan")}}
        (Path(cfg.run_path) / "metrics.json").write_text(json.dumps(metrics))
        return metrics

    monkeypatch.setattr(runner, "evaluate", invalid)
    with pytest.raises(ValueError, match="nonfinite"):
        evaluate(Path("model.npz"), "data.traj", training_backend="jax", domain="a",
                 properties="energy", out=tmp_path)
    assert not list(tmp_path.iterdir())
