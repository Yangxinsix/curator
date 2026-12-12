"""Exercise the public Hydra selectors through model construction, updates and reload."""

import json
from pathlib import Path

import numpy as np
import pytest
from ase import Atoms
from ase.calculators.singlepoint import SinglePointCalculator
from ase.io import write

from curator.backends.jax import runner
from curator.backends.jax.registry import TARGETS
from curator.config_utils import read_user_config


@pytest.fixture
def trajectory(tmp_path):
    frames = []
    for i in range(6):
        r = .8 + .05 * i
        atoms = Atoms("HO", positions=[[0., 0., 0.], [r, 0., 0.]], cell=[6.] * 3)
        atoms.calc = SinglePointCalculator(atoms, energy=r*r, forces=[[2*r, 0., 0.], [-2*r, 0., 0.]],
                                           stress=[r/100, 0., 0., 0., 0., 0.])
        frames.append(atoms)
    path = tmp_path / "input.traj"
    write(path, frames)
    return str(path)


def config(path, out, *selectors, **overrides):
    return read_user_config({
        "run_path": str(out), "training_backend": "jax",
        "data": {"datapath": path, "num_train": 4, "num_val": 2, "batch_size": 2,
                 "train_val_split": "sequential", "normalization": False},
        "trainer": {"max_epochs": 1}, **overrides,
    }, overrides=list(selectors))


@pytest.mark.parametrize("name", [*TARGETS.values(), "qeq"])
def test_registry_preset_and_checkpoint_spec(trajectory, tmp_path, name):
    pytest.importorskip("jax")
    pytest.importorskip("optax")
    pytest.importorskip("e3nn_jax")
    from curator.backends.jax.data.datasets import training_domains
    from curator.backends.jax.models import build_model, model_from_spec

    selector = "model=qeq" if name == "qeq" else "model/representation=" + name
    cfg = runner.validate_config(config(trajectory, tmp_path, selector))
    model, spec = build_model(cfg, training_domains(cfg["data"]))
    other = model_from_spec(json.loads(json.dumps(spec)))
    assert spec.get("name", "painn") == name
    assert type(other) is type(model) and other.shapes() == model.shapes()


def test_all_output_presets_compose(trajectory, tmp_path):
    root = Path(__file__).resolve().parents[3] / "curator" / "configs" / "task" / "outputs"
    for preset in sorted(root.glob("*.yaml")):
        selectors = ["task/outputs=" + preset.stem]
        if "residual" in preset.stem:
            selectors.append("model=qeq")
        if "distill" in preset.stem:
            selectors.extend(["task/distill=online", "task.distill.teacher_model_path=teacher.npz"])
        cfg = runner.validate_config(config(trajectory, tmp_path, *selectors))
        names = {t["name"] for t in cfg["task"]["outputs"]}
        assert {"energy", "forces"} <= names
        if "virial" in preset.stem:
            assert "virial" in names


@pytest.mark.parametrize("preset", ["energy_force_stress", "energy_force_projected_hessian_distill"])
def test_qeq_accepts_derivative_output_overrides(trajectory, tmp_path, preset):
    cfg = config(trajectory, tmp_path, "model=qeq", "task/outputs=" + preset)
    outputs = runner.validate_config(cfg)["model"]["output_modules"]
    assert any(m["_target_"] == "curator.layer.ChargeEquilibration" for m in outputs)
    if "hessian" in preset:
        assert any(m["_target_"] == "curator.layer.EnergyHessianOutput" for m in outputs)
    else:
        assert "stress" in outputs[0]["model_outputs"]


def test_domain_readouts_and_evaluation(trajectory, tmp_path):
    pytest.importorskip("jax")
    pytest.importorskip("optax")
    from curator.backends.jax.models import load_model

    paths = {"target": trajectory, "replay": {"datapath": trajectory, "weight": .3}}
    cfg = config(paths, tmp_path / "domains", "data=multi_domain", "task/outputs=energy_force_virial_per_species",
                 "model.representation.num_features=4", "model.representation.num_interactions=1",
                 "trainer.accumulate_grad_batches=2")
    result = runner.train(cfg)
    model, weights, _, info = load_model(result["last_model_path"], raw=True)
    assert result["step"] == 1 and model.names == ("replay", "target")
    assert info["sampler"]["replay"]["weight"] == .3
    assert set(result["metrics"]["domains"]) == set(paths)
    assert "mae_per_atom" in result["metrics"]["domains"]["target"]["virial"]
    assert "per_species" in result["metrics"]["domains"]["target"]["forces"]
    assert any(k.startswith("readout.domain1.") for k in weights)
    evaluate = {"model_path": result["last_model_path"], "datapath": trajectory, "run_path": str(tmp_path)}
    with pytest.raises(ValueError, match="jax.domain"):
        runner.evaluate(evaluate)
    scores = runner.evaluate(dict(evaluate, jax={"domain": "target", "properties": ["energy", "stress"]},
                                  evaluator={"save_data": True}))
    assert scores["stress"]["component_count"] == 36
    with np.load(tmp_path / "results.npz") as values:
        assert values["stress_pred"].shape == (6, 6)
        assert np.all(values["_domain"] == 1)


def test_pretrained_model_finetune_and_resume_without_source(trajectory, tmp_path):
    pytest.importorskip("jax")
    pytest.importorskip("optax")
    from curator.backends.jax.models import load_model, save_weights
    from curator.backends.jax.models.painn import PaiNN
    from curator.backends.jax.tasks.calibration import Calibration

    base = PaiNN(num_features=4, num_interactions=1, num_basis=3)
    initial = base.initialize(11, "float32")
    source = tmp_path / "original.npz"
    save_weights(source, base, initial, Calibration(shift=.2, scale=2.), "float32")
    first = config(trajectory, tmp_path / "first", "trainer.max_steps=1",
                   finetune="head_only", model_path=str(source))
    result = runner.train(first)
    model, params, cal, _ = load_model(result["last_model_path"], raw=True)
    assert model.base == base and cal.scale == 2.
    changed = {k for k in initial if not np.array_equal(params[k], initial[k])}
    assert changed and all(k.startswith("readout.") for k in changed)
    source.unlink()
    resumed = config(trajectory, tmp_path / "next", "finetune=head_only",
                     "jax.resume=" + result["last_model_path"])
    assert runner.train(resumed)["step"] == 2
    tuned = config(trajectory, tmp_path / "lora", "finetune=lora", "task/scheduler=exponential",
                   model_path=result["last_model_path"])
    result = runner.train(tuned)
    model, params, _, _ = load_model(result["last_model_path"], raw=True)
    assert result["lr"] == pytest.approx(.0005 * .99)
    assert model.mode == "lora" and any(np.any(v) for k, v in params.items() if k.endswith("lora_B"))


def test_lightning_csv_and_early_stopping(trajectory, tmp_path):
    import csv

    pytest.importorskip("jax")
    pytest.importorskip("optax")
    cfg = config(
        trajectory, tmp_path, "jax.lightning_logger=true", "jax.torchmetrics=true",
        "trainer/logger=csv", "trainer.log_every_n_steps=2",
        "trainer.callbacks.early_stopping.monitor=val_energy_mae",
        "trainer.callbacks.early_stopping.patience=1", "trainer.callbacks.early_stopping.min_delta=1e5",
        "trainer.callbacks.model_checkpoint.monitor=val_forces_rmse",
        "trainer.callbacks.learning_rate_monitor.logging_interval=step",
        "model.representation.num_features=4", "model.representation.num_interactions=1",
    )
    cfg.trainer.max_epochs = 5
    cfg.trainer.min_epochs = 3
    result = runner.train(cfg)
    assert result["epoch"] == 3
    assert result["step"] == 6
    with (tmp_path / "logs/curator-train/version_0/metrics.csv").open() as f:
        rows = list(csv.DictReader(f))
    updates = [r for r in rows if r["train_total_loss_step"]]
    assert [int(r["step"]) for r in updates] == [2, 4, 6]
    assert all(float(r["lr"]) > 0 for r in updates)
    epochs = [r for r in rows if r["val_total_loss"]]
    assert len(epochs) == 3
    assert result["best"] == min(float(r["val_forces_rmse"]) for r in epochs)
    assert result["stop_best"] == float(epochs[0]["val_energy_mae"])
    metrics = result["metrics"]
    last = epochs[-1]
    assert float(last["val_energy_mae_pa"]) == metrics["energy"]["mae_per_atom"]
    assert float(last["val_forces_rmse"]) == metrics["forces"]["torchmetrics"]["rmse"]
    assert int(last["val_forces_count"]) == metrics["forces"]["component_count"]
    assert float(last["val_total_loss"]) == metrics["total_loss"]
    assert float(last["train_total_loss"]) == pytest.approx(
        float(last["train_energy_loss"]) + float(last["train_forces_loss"])
    )
