"""Exercise the public Hydra selectors through model construction, updates and reload."""

import csv
import json
from pathlib import Path

import numpy as np
import pytest
from ase import Atoms
from ase.calculators.singlepoint import SinglePointCalculator
from ase.io import read, write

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
        if "residual" in preset.stem or "charge" in preset.stem:
            selectors.append("model=qeq")
        if "distill" in preset.stem:
            selectors.extend(["task/distill=online", "task.distill.teacher_model_path=teacher.npz"])
        if preset.stem in {
            "energy_force_charge_residual", "energy_force_chemical_potential_residual",
            "energy_force_node_feature_distill", "energy_force_gradient_distill",
        }:
            # Torch-only heads must be rejected before training starts.
            with pytest.raises(ValueError, match=r"Unsupported JAX task.outputs prediction|model.output_modules"):
                runner.validate_config(config(trajectory, tmp_path, *selectors))
            continue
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

    # Give the two domains unequal component counts and distinct error scales.
    replay_path = tmp_path / "replay.traj"
    replay = read(trajectory, ":")
    replay[-1].calc.results["forces"][0, :2] = [np.nan, 5.]
    write(replay_path, replay)
    paths = {"target": trajectory, "replay": {"datapath": str(replay_path), "weight": .3}}
    root = tmp_path / "domains"
    monitor = "val_forces_rmse_global"
    cfg = config(paths, root, "data=multi_domain", "task/outputs=energy_force_virial_per_species",
                 "model.representation.num_features=4", "model.representation.num_interactions=1",
                 "trainer.accumulate_grad_batches=2", f"monitor={monitor}")
    assert cfg.task.scheduler_monitor == monitor
    assert [c.monitor for c in cfg.trainer.callbacks if "monitor" in c] == [monitor, monitor]
    result = runner.train(cfg)
    model, weights, _, info = load_model(result["last_model_path"], raw=True)
    assert result["step"] == 1 and model.names == ("replay", "target")
    assert info["sampler"]["replay"]["weight"] == .3
    assert set(result["metrics"]["domains"]) == set(paths)
    assert "mae_per_atom" in result["metrics"]["domains"]["target"]["virial"]
    assert "per_species" in result["metrics"]["domains"]["target"]["forces"]
    assert any(k.startswith("readout.domain1.") for k in weights)

    manifest = json.loads((root / "manifest.json").read_text())
    training = manifest["training"]
    assert training == result["training"]
    assert training["domains"] == {"replay": .3, "target": 1.}
    assert training["progress"] == dict(epoch=1, batches=2, updates=1, global_step=1,
                                        validation=1, eligible=True)
    scalars = training["metrics"]
    squared = 0.
    for domain, count in (("replay", 11), ("target", 12)):
        domain_metrics = result["metrics"]["domains"][domain]
        assert domain_metrics["units"] == {"energy": "eV", "forces": "eV/Angstrom", "virial": "eV"}
        forces = domain_metrics["forces"]
        assert forces["component_count"] == count
        assert scalars[f"val_forces_component_count/domain/{domain}"] == count
        assert scalars[f"val_forces_rmse/domain/{domain}"] == forces["rmse"]
        assert scalars[f"val_forces_component_count_H/domain/{domain}"] == count - 6
        squared += forces["rmse"] ** 2 * count
    pooled = np.sqrt(squared / 23)
    assert scalars["val_forces_component_count_global"] == 23
    assert scalars["val_forces_component_count_H_global"] == 11
    assert scalars["val_forces_component_count_O_global"] == 12
    assert scalars["val_energy_component_count_pa_global"] == 4
    assert scalars["val_virial_component_count_pa_global"] == 24
    assert scalars[monitor] == pytest.approx(pooled)
    assert training["monitor"] == dict(name=monitor, mode="min", value=scalars[monitor],
                                       best=scalars[monitor], best_validation=1, count=23,
                                       unit="eV/Angstrom", aggregation="valid_components")
    assert training["early_stopping"]["name"] == monitor
    assert info["settings"]["scheduler_monitor"] == monitor
    assert result["best"] == result["stop_best"] == result["lr_best"] == scalars[monitor]
    with (root / training["artifacts"]["metrics_csv"]).open() as f:
        row = next(csv.DictReader(f))
    assert float(row[monitor]) == scalars[monitor]
    assert int(row["val_forces_component_count/domain/replay"]) == 11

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
    # A max_steps interruption gets diagnostics and a resumable checkpoint,
    # but cannot select a best model, advance patience or update the plateau.
    partial = json.loads((tmp_path / "first/manifest.json").read_text())
    assert partial["training"] == result["training"]
    assert partial["training"]["progress"] == dict(epoch=1, batches=1, updates=1, global_step=1,
                                                   validation=0, eligible=False)
    assert partial["training"]["monitor"]["value"] == result["metrics"]["total_loss"]
    assert partial["training"]["monitor"]["best_validation"] is None
    assert partial["training"]["artifacts"]["best_checkpoint"] is None
    assert partial["training"]["artifacts"]["last_checkpoint"] == "checkpoints/last.npz"
    assert partial["best_model_path"] is result["best_model_path"] is None
    assert result["best"] is result["stop_best"] is result["lr_best"] is None
    assert result["bad_epochs"] == result["lr_bad_epochs"] == 0
    assert not (tmp_path / "first/checkpoints/best.npz").exists()
    # Reusing a directory must not silently load another run's previous best.
    (tmp_path / "first/checkpoints/best.npz").write_bytes(b"stale")
    assert load_model(tmp_path / "first")[-1]["progress"]["step"] == 1
    changed = {k for k in initial if not np.array_equal(params[k], initial[k])}
    assert changed and all(k.startswith("readout.") for k in changed)
    source.unlink()
    resumed = config(trajectory, tmp_path / "next", "finetune=head_only",
                     "jax.resume=" + result["last_model_path"])
    complete = runner.train(resumed)
    assert complete["step"] == 2
    assert complete["training"]["progress"] == dict(epoch=1, batches=2, updates=2, global_step=2,
                                                    validation=1, eligible=True)
    assert complete["best_validation"] == 1
    assert Path(complete["best_model_path"]) == tmp_path / "next/checkpoints/best.npz"
    assert Path(complete["best_model_path"]).is_file()
    tuned = config(trajectory, tmp_path / "lora", "finetune=lora", "task/scheduler=exponential",
                   model_path=result["last_model_path"])
    result = runner.train(tuned)
    model, params, _, _ = load_model(result["last_model_path"], raw=True)
    assert result["lr"] == pytest.approx(.0005 * .99)
    assert model.mode == "lora" and any(np.any(v) for k, v in params.items() if k.endswith("lora_B"))


def test_lightning_csv_and_early_stopping(trajectory, tmp_path):
    pytest.importorskip("jax")
    pytest.importorskip("optax")
    cfg = config(
        trajectory, tmp_path,
        "trainer/logger=csv", "trainer.log_every_n_steps=2",
        "trainer.callbacks.early_stopping.monitor=val_energy_mae",
        "trainer.callbacks.early_stopping.patience=1", "trainer.callbacks.early_stopping.min_delta=1e5",
        "trainer.callbacks.model_checkpoint.monitor=val_forces_rmse",
        "trainer.callbacks.learning_rate_monitor.logging_interval=step",
        "model.representation.num_features=4", "model.representation.num_interactions=1",
    )
    assert cfg.jax.lightning_logger is cfg.jax.torchmetrics is None
    cfg.trainer.max_epochs = 5
    cfg.trainer.min_epochs = 3
    result = runner.train(cfg)
    assert result["epoch"] == 3
    assert result["step"] == 6
    manifest = json.loads((tmp_path / "manifest.json").read_text())
    assert manifest["reporting"] == {"logger": "CSVLogger", "torchmetrics": True}
    assert manifest["training"] == result["training"]
    training = result["training"]
    assert training["status"] == "completed"
    assert training["monitor"]["name"] == "val_forces_rmse"
    assert training["monitor"]["unit"] == "eV/Angstrom"
    assert training["early_stopping"]["name"] == "val_energy_mae"
    assert training["early_stopping"]["wait_count"] == 2
    assert training["early_stopping"]["min_epochs"] == 3
    assert training["artifacts"]["metrics_csv"] == "logs/curator-train/version_0/metrics.csv"
    with (tmp_path / training["artifacts"]["metrics_csv"]).open() as f:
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


def test_dpa4c_small_force_training_preserves_frozen_constants(trajectory, tmp_path):
    pytest.importorskip("jax")
    pytest.importorskip("optax")
    pytest.importorskip("e3nn_jax")
    from curator.backends.jax.models import load_model

    cfg = config(trajectory, tmp_path / "small", "model/representation=dpa4c_small",
                 "task.optimizer.weight_decay=0.1")
    result = runner.train(cfg)
    model, params, _, info = load_model(result["last_model_path"], raw=True)
    assert info["model"]["name"] == "dpa4c"
    assert model.descriptor_dim == 155
    assert result["step"] == 2 and np.isfinite(result["metrics"]["total_loss"])
    for name, value in model._frozen.items():
        np.testing.assert_array_equal(params[name], value.astype(params[name].dtype))
