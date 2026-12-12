"""The JAX workflow must be safe to inspect without importing a training stack."""

import json

import numpy as np
import pytest
from ase import Atoms
from ase.calculators.singlepoint import SinglePointCalculator
from ase.io import write

from curator.backends.jax import runner


@pytest.mark.parametrize("options, field", [
    ({"deploy_model": True}, "deploy_model"),
    ({"model": {"representation": {"_target_": "curator.model.Unknown"}}}, "model.representation"),
    ({"trainer": {"devices": 0}}, "trainer.devices"),
    ({"wrapper": {"adapter": "lora"}}, "wrapper"),
    ({"task": {"distill": {"teacher": "other"}}}, "task.distill"),
    ({"data": {"heads": ["energy", "other"]}}, "data.heads"),
    ({"jax": {"buckets": [{"graphs": 1, "atoms": 2, "edges": 8}]}}, "jax.buckets"),
    ({"model_path": "mace:other"}, "model_path"),
    ({"trainer": {"strategy": "ddp"}}, "trainer.strategy"),
    ({"model": {"output_modules": [{"_target_": "curator.layer.DirectForce"}]}}, "output_modules"),
    ({"task": {"optimizer": {"lr": 0}}}, "task.optimizer"),
    ({"data": {"max_neighbors": -1}}, "max_neighbors"),
])
def test_incompatible_config_fails_before_dataset_access(options, field):
    with pytest.raises(ValueError, match=field):
        runner.train({"data": {"datapath": "does-not-exist.traj"}, **options})


def test_checkpoint_resume_and_evaluation(tmp_path):
    pytest.importorskip("jax")
    pytest.importorskip("optax")
    frames = []
    for i in range(7):
        distance = 0.7 + 0.05 * i
        atoms = Atoms("H2", positions=[[0, 0, 0], [0, 0, distance]])
        targets = {}
        if i != 1:
            targets["energy"] = distance ** 2
        if i != 2:
            targets["forces"] = [[0., 0., 2 * distance], [0., 0., -2 * distance]]
            if i in (1, 5):
                targets["forces"][0][0] = np.nan
        atoms.calc = SinglePointCalculator(atoms, **targets)
        frames.append(atoms)
    dataset = tmp_path / "example.traj"
    write(dataset, frames)

    def run(name, steps, resume=None):
        # Three updates per epoch, so step ten interrupts a shuffled epoch.
        return runner.train({
            "run_path": str(tmp_path / name),
            "data": {"datapath": str(dataset), "num_train": 5, "num_val": 2,
                     "train_val_split": "sequential", "batch_size": 2},
            "model": {"representation": {"num_interactions": 1, "num_features": 8, "num_basis": 4}},
            "jax": {"dtype": "float64", "resume": resume},
            "trainer": {"max_epochs": 7, "max_steps": steps},
            "task": {"optimizer": {"lr": .002}, "scheduler": {"patience": 0, "threshold": 1.0}},
        })

    expected = run("continuous", 20)
    partial = run("first", 10)
    assert partial["batch"] == 1
    resumed = run("resumed", 20, partial["last_model_path"])
    assert resumed["step"] == expected["step"] == 20
    assert resumed["lr"] == expected["lr"] < .002
    assert resumed["metrics"] == expected["metrics"]
    assert resumed["bucket_usage"]["3x5x4"]["steps"] == 20
    assert json.loads((tmp_path / "resumed" / "split.json").read_text()) == {
        "train": list(range(5)), "validation": [5, 6], "test": [],
    }
    for key in ["best_model_path", "last_model_path"]:
        with np.load(expected[key]) as a, np.load(resumed[key]) as b:
            for name in a.files:
                if name == "metadata":
                    assert json.loads(str(a[name]))["progress"] == json.loads(str(b[name]))["progress"]
                else:
                    np.testing.assert_array_equal(a[name], b[name])

    output = tmp_path / "evaluation"
    metrics = runner.evaluate({
        "run_path": str(output), "model_path": [str(tmp_path / "resumed")],
        "datapath": [str(dataset)], "evaluator": {"save_data": True, "batch_size": 2},
    })
    assert metrics["num_structures"] == 7
    assert metrics["energy"]["count"] == 6
    assert metrics["forces"]["count"] == 12
    assert metrics["forces"]["component_count"] == 34
    assert metrics["forces"]["vector_count"] == 10
    metadata = json.loads((tmp_path / "resumed" / "manifest.json").read_text())
    assert metadata["calibration"]["scale"] == pytest.approx(
        np.sqrt(sum(2 * (2 * (0.7 + .05*i))**2 for i in (0, 1, 3, 4)) / 23)
    )
    with np.load(output / "results.npz") as results:
        assert results["energy_pred"].shape == (7,)
        assert results["forces_pred"].shape == (14, 3)
        assert results["energy_pred"].dtype == np.float64
        assert np.flatnonzero(~results["energy_mask"]).tolist() == [1]
        assert np.flatnonzero(~results["forces_mask"]).tolist() == [4, 5]
        assert int(results["forces_component_mask"].sum()) == 34
        np.testing.assert_allclose(results["energy_true"][2:], [(0.7 + 0.05*i)**2 for i in range(2, 7)])
    write(dataset, list(reversed(frames)))
    with pytest.raises(ValueError, match="dataset_sha256"):
        run("changed", 20, partial["last_model_path"])


@pytest.mark.parametrize("multi", [False, True])
def test_early_v2_resume_only_defaults_inactive_sampling(multi):
    pytest.importorskip("jax")
    from curator.backends.jax import checkpoint

    def sampler(**kwargs):
        spec = dict(batch_size=2, shuffle_seed=4, **kwargs)
        return {"replay": spec, "target": spec} if multi else spec

    saved = dict(format=checkpoint.FORMAT, progress={}, sampler=sampler())
    checkpoint.verify_resume(saved, {"sampler": sampler(sampling=None)})
    assert saved["sampler"] == sampler()
    with pytest.raises(ValueError, match="sampler changed"):
        checkpoint.verify_resume(saved, {"sampler": sampler(sampling={"count": 2})})
