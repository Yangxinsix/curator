"""CPU exercises of the public operation APIs and the config-driven CLI bridge."""
import json
import logging
import os
from pathlib import Path

import pytest

from curator.api import extract_features, label, prepare_config, select, simulate, train
from curator.api.operations import run_operation


@pytest.fixture
def pool(tmp_path):
    from ase import Atoms
    from ase.calculators.singlepoint import SinglePointCalculator
    from ase.io import write

    path = tmp_path / "bonds.traj"
    frames = []
    for distance in (.7, .8, .9, 1., 1.1, 1.2):
        atoms = Atoms("H2", positions=[[0, 0, 0], [0, 0, distance]])
        atoms.calc = SinglePointCalculator(
            atoms, energy=distance ** 2 / 2, forces=[[0, 0, distance], [0, 0, -distance]],
        )
        frames.append(atoms)
    write(path, frames)
    return path


def check_result(result, command):
    assert result["command"] == command
    assert result["ok"] and result["status"] == "completed"
    assert Path(result["artifacts"]["config"]).is_file()
    for value in result["artifacts"].values():
        for path in value if isinstance(value, list) else [value]:
            assert Path(path).is_absolute() and Path(path).is_file()
    json.dumps(result, allow_nan=False)


def _training_config(run, pool):
    return {
        "run_path": str(run), "device": "cpu", "deploy_model": False,
        "data": {"datapath": str(pool), "num_train": 4, "num_val": 2, "batch_size": 2,
                 "train_val_split": "sequential"},
        "model": {"representation": {"num_interactions": 1, "num_features": 8, "num_basis": 4}},
        "trainer": {"accelerator": "cpu", "max_epochs": 1, "enable_progress_bar": False,
                    "enable_model_summary": False},
    }


def test_temporary_training(pool, tmp_path):
    result = train(_training_config(tmp_path, pool), temporary=True)
    check_result(result, "tmptrain")
    assert result["training"]["engine"] == "temporary"
    assert result["best_checkpoint"] == str(tmp_path / "best_model.pth")
    assert result["last_checkpoint"] is None


def test_train_select_and_extract_features(pool, tmp_path):
    from curator.api import load_model

    run = tmp_path / "training"
    run.mkdir()
    (run / "compiled_model.pt").write_bytes(b"old file")
    config = _training_config(run, pool)
    fitted = train(config)
    check_result(fitted, "train")
    assert "compiled_model" not in fitted["artifacts"]
    assert fitted["training"] == json.loads((run / "manifest.json").read_text())["training"]
    assert fitted["metrics"]["val_total_loss"] >= 0
    assert fitted["best_checkpoint"] == fitted["artifacts"]["best_checkpoint"]
    assert fitted["last_checkpoint"] == fitted["artifacts"]["last_checkpoint"]

    options = {"feature_specs": [{"preset": "gnn-id"}], "save_images": True}
    selected = select(Path(fitted["best_checkpoint"]), pool, budget=2, method="max_diag",
                      out=tmp_path / "selection", cfg=options)
    check_result(selected, "select")
    recorded = json.loads(Path(selected["artifacts"]["selection"]).read_text())
    assert selected["selected"] == recorded["selected"]
    assert len(set(selected["selected"])) == selected["count"] == 2
    assert "images" in selected["artifacts"]

    model = load_model(run)

    def hook_counts():
        return [(len(m._forward_hooks), len(m._forward_pre_hooks)) for m in model.modules()]

    before = hook_counts()
    features = extract_features(model, pool, out=tmp_path / "features", cfg=options)
    assert hook_counts() == before
    check_result(features, "extract_features")
    assert features["compute_features_only"] and features["selected"] == []
    assert features["features"] == str(tmp_path / "features" / "features.h5")
    assert "images" not in features["artifacts"]
    assert "compute_features_only" not in options
    via_config = run_operation("select", {
        **options, "run_path": str(tmp_path / "cli"), "device": "cpu",
        "model_path": fitted["best_checkpoint"], "pool_set": str(pool), "train_set": str(pool),
    }, ["compute_features_only=true"])
    check_result(via_config, "select")
    assert via_config["artifacts"]["train_features"] == str(tmp_path / "cli" / "features_train.h5")
    with pytest.raises(ValueError, match="Unknown selection method"):
        select(model, pool, budget=1, method="unknown", out=tmp_path / "bad", cfg=options)
    assert hook_counts() == before
    with pytest.raises(FileExistsError, match="Output already exists"):
        select(run, pool, budget=1, out=tmp_path / "selection")
    assert json.loads(Path(selected["artifacts"]["selection"]).read_text()) == recorded


@pytest.mark.parametrize("file", ["features.h5", "features_train.h5", "selected.json", "selected.traj"])
def test_protect_existing_selection_outputs(file, tmp_path):
    path = tmp_path / file
    path.write_bytes(b"preserve")
    with pytest.raises(FileExistsError, match=file):
        select("model", "data", budget=1, out=tmp_path,
               cfg={"save_features": True, "save_images": True, "train_set": "train.traj"})
    assert path.read_bytes() == b"preserve"
    assert not (tmp_path / "config.yaml").exists()


def test_selection_rejects_conflicting_outputs(tmp_path):
    with pytest.raises(ValueError, match="distinct paths"):
        select("model", "data", budget=1, out=tmp_path, cfg={"save_images": "${run_path}/selected.json"})
    assert not list(tmp_path.iterdir())


def test_default_simulation_writes_uncertainty_into_run_directory(tmp_path):
    config = prepare_config("simulate", {"run_path": str(tmp_path)})
    thermo = next(cb for cb in config.simulator.callbacks if "save_path" in cb)
    assert thermo.save_path == str(tmp_path / "warning_struct.traj")
    assert thermo.save_path == config.outputs.uncertain_set


def test_protect_existing_simulation_trajectory(tmp_path):
    output = tmp_path / "trajectory_sys0.traj"
    output.write_bytes(b"preserve")
    with pytest.raises(FileExistsError, match=output.name):
        simulate({"run_path": str(tmp_path), "device": "cpu"})
    assert output.read_bytes() == b"preserve"
    assert not (tmp_path / "config.yaml").exists()


def test_simulate_with_ase_reports_only_current_outputs(pool, tmp_path):
    old = tmp_path / "trajectory_sys5.traj"
    old.write_bytes(b"old")
    (tmp_path / "warning_struct.traj").write_bytes(b"old")
    result = simulate({
        "run_path": str(tmp_path), "device": "cpu",
        "simulator": {
            "init_traj": str(pool), "start_index": 0, "run_kwargs": {"steps": 1},
            "callbacks": [
                {"_target_": "curator.simulate.callbacks.calc.CalculatorAssign",
                 "calculator": {"_target_": "ase.calculators.emt.EMT"}},
                {"_target_": "curator.simulate.callbacks.trajectory.TrajectoryWriter",
                 "path": "${run_path}/trajectory_sys{i}.traj", "per_system": True},
            ],
        },
    })
    check_result(result, "simulate")
    assert result["steps"] == 1 and not result["early_stopped"]
    assert result["artifacts"]["trajectories"] == [str(tmp_path / "trajectory_sys0.traj")]
    assert "uncertain_set" not in result["artifacts"]


def test_label_and_resume_uses_actual_job(pool, tmp_path):
    from ase.io import read

    target = tmp_path / "dataset.traj"
    config = {
        "run_path": str(tmp_path), "pool_set": str(pool), "datapath": str(target),
        "indices": [2, 1, 3, 0], "split_jobs": 2, "job_order": 1,
    }
    overrides = ["annotator.inspector=null", "~annotator.calculator", "++annotator.calculator._target_=ase.calculators.emt.EMT"]
    first = label(config, overrides=overrides)
    check_result(first, "label")
    assert first["count"] == first["appended"] == first["converged"] == 2
    second = run_operation("label", config, overrides)
    check_result(second, "label")
    assert second["skipped"] == 2 and second["appended"] == 0
    assert "dataset" not in second["artifacts"]
    assert len(read(target, index=":")) == 2
    with pytest.raises(ValueError, match="separate run_path"):
        label({**config, "job_order": 0}, overrides=overrides)


@pytest.mark.parametrize("command", ["train", "tmptrain"])
def test_stale_manifest_is_rejected(command, tmp_path, monkeypatch):
    from curator.commands import train as commands

    monkeypatch.setenv("SLURM_NTASKS", "4")
    log = logging.getLogger("curator")
    handlers = log.handlers
    (tmp_path / "manifest.json").write_text("{}")

    def no_training(config, *, temporary):
        assert temporary == (command == "tmptrain")
        assert "SLURM_NTASKS" not in os.environ

    monkeypatch.setattr(commands, "_torch_train", no_training)
    with pytest.raises(RuntimeError, match="new manifest"):
        run_operation(command, {"run_path": str(tmp_path), "device": "cpu"})
    assert os.environ["SLURM_NTASKS"] == "4"
    assert log.handlers is handlers


def test_invalid_operation_and_budget():
    with pytest.raises(ValueError, match="Unsupported operation"):
        run_operation("unknown")
    for invalid in (0, -1, True, 1.1):
        with pytest.raises(ValueError, match="budget"):
            select("model", "data", budget=invalid)


def test_training_preserves_input_yaml_in_output_directory(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    config = tmp_path / "config.yaml"
    config.write_text("device: cpu\n")
    with pytest.raises(FileExistsError, match="config.yaml"):
        train(config)
    assert config.read_text() == "device: cpu\n"
    assert not (tmp_path / "training.log").exists()
