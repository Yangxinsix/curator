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
    ({"model": {"output_modules": [{"_target_": "curator.layer.DirectForceOutput"}]}}, "output_modules"),
    ({"model": {"representation": {"atom_embedding": {"_target_": "custom"}}}}, "atom_embedding"),
    ({"model": {"representation": {"norm_eps": 1e-5}}}, "norm_eps"),
    ({"model": {"representation": {"layer_scales": [1.5]}}}, "layer_scales"),
    ({"task": {"optimizer": {"lr": 0}}}, "task.optimizer"),
    ({"task": {"scheduler_interval": "step"}}, "task.scheduler_interval"),
    ({"task": {"scheduler_interval": "bad"}}, "task.scheduler_interval"),
    ({"task": {"scheduler_interval": "validation",
               "scheduler": {"_target_": "torch.optim.lr_scheduler.ExponentialLR", "gamma": .9}}},
     "task.scheduler_interval"),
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
    assert partial["last_validation"] == 3
    assert partial["training"]["progress"] == dict(
        epoch=4, batches=10, updates=10, global_step=10, validation=3, eligible=False,
    )
    assert partial["training"]["monitor"]["best_validation"] <= 3
    resumed = run("resumed", 20, partial["last_model_path"])
    assert resumed["step"] == expected["step"] == 20
    assert resumed["lr"] == expected["lr"] < .002
    assert resumed["metrics"] == expected["metrics"]
    assert resumed["bucket_usage"]["3x5x4"]["steps"] == 20
    assert resumed["training"] == expected["training"]
    training = resumed["training"]
    assert training["engine"] == "jax" and training["status"] == "completed"
    assert training["progress"] == dict(
        epoch=7, batches=20, updates=20, global_step=20, validation=6, eligible=False,
    )
    assert training["metrics"]["val_forces_component_count_global"] == 11
    assert training["artifacts"] == dict(
        config="config.yaml", training_log="train.log", metrics_json="metrics.json",
        best_checkpoint="checkpoints/best.npz", last_checkpoint="checkpoints/last.npz", metrics_csv=None,
    )
    for relative_path in training["artifacts"].values():
        if relative_path is not None:
            assert (tmp_path / "resumed" / relative_path).is_file()
    # The diagnostic check at step 10 does not advance the scheduler or enter
    # the six eligible validation checks shared with the uninterrupted run.
    def history(name):
        return [json.loads(line) for line in (tmp_path / name / "train.log").read_text().splitlines()]

    first, second, uninterrupted = history("first"), history("resumed"), history("continuous")
    assert not first[-1]["complete"] and first[-1]["step"] == 10
    assert first[:-1] + second == uninterrupted
    assert [row["step"] for row in uninterrupted if row["complete"]] == [3, 6, 9, 12, 15, 18]
    assert uninterrupted[-1]["step"] == 20 and not uninterrupted[-1]["complete"]
    assert training["monitor"]["value"] == uninterrupted[-1]["val_total_loss"]
    assert resumed["best"] == min(row["val_total_loss"] for row in uninterrupted if row["complete"])
    assert json.loads((tmp_path / "resumed" / "split.json").read_text()) == {
        "train": list(range(5)), "validation": [5, 6], "test": [],
    }
    for key in ["best_model_path", "last_model_path"]:
        with np.load(expected[key]) as a, np.load(resumed[key]) as b:
            assert set(a.files) == set(b.files)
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
    assert metadata["training"] == training
    assert metadata["reporting"] == {"logger": None, "torchmetrics": False}
    assert metadata["progress"] == {k: resumed[k] for k in metadata["progress"]}
    assert metadata["progress"]["epoch"] == 6 and metadata["progress"]["batch"] == 2
    with np.load(resumed["last_model_path"]) as checkpoint:
        assert json.loads(str(checkpoint["metadata"]))["progress"] == metadata["progress"]
    for tag in ("best", "last"):
        assert metadata[tag + "_model_path"] == resumed[tag + "_model_path"] == str(
            tmp_path / "resumed" / training["artifacts"][tag + "_checkpoint"]
        )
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


def test_resume_checks_min_epochs_and_rejects_unrelated_best(tmp_path):
    pytest.importorskip("jax")
    from curator.backends.jax import checkpoint

    identity = dict(format=checkpoint.FORMAT, sampler={"batch_size": 1, "sampling": None},
                    calibration={"version": 1}, settings={"min_epochs": 2})
    progress = dict(step=3, best=.25, best_validation=1)
    saved = dict(**identity, progress=progress, reporting={})
    with pytest.raises(ValueError, match="settings changed"):
        checkpoint.verify_resume(saved, dict(identity, settings={"min_epochs": 4}))
    older = {k: v for k, v in saved.items() if k != "reporting"}
    checkpoint.verify_resume(dict(older, settings={}), identity)

    source, destination = tmp_path / "best.npz", tmp_path / "copy.npz"
    checkpoint.save(source, saved, {}, {}, ())
    for changed in (dict(best=.5), dict(best_validation=2), dict(step=2)):
        with pytest.raises(ValueError, match="validation history"):
            checkpoint.carry_best(source, destination, identity, dict(progress, **changed))
        assert not destination.exists()
    assert checkpoint.carry_best(source, destination, identity, progress)
    assert destination.read_bytes() == source.read_bytes()


def test_fp32_precision_warns_once_and_resumes_legacy_progress(tmp_path):
    jax = pytest.importorskip("jax")
    pytest.importorskip("optax")
    from curator.backends.jax import checkpoint

    frames = []
    for index in range(3):
        distance = .7 + .05 * index
        atoms = Atoms("H2", positions=[[0., 0., 0.], [0., 0., distance]],
                      cell=[5.] * 3, pbc=[True, False, False])
        atoms.calc = SinglePointCalculator(atoms, energy=distance**2,
                                           forces=[[0., 0., distance], [0., 0., -distance]])
        frames.append(atoms)
    dataset = tmp_path / "periodic.traj"
    write(dataset, frames)

    def train(name, steps, resume=None):
        return runner.train({
            "device": "cpu", "run_path": str(tmp_path / name),
            "data": {"datapath": str(dataset), "num_train": 2, "num_val": 1, "batch_size": 1},
            "model": {"representation": {"num_interactions": 1, "num_features": 4, "num_basis": 3}},
            "jax": {"dtype": "float32", "resume": resume},
            "trainer": {"max_epochs": 1, "max_steps": steps},
        })

    key = "jax_default_matmul_precision"
    with jax.default_matmul_precision(None):
        first = train("first", 1)
    assert first[key] is None
    assert json.loads((tmp_path / "first" / "manifest.json").read_text())["progress"][key] is None
    with jax.default_matmul_precision("highest"):
        with pytest.warns(RuntimeWarning, match=f"{key}='highest'") as notices:
            changed = train("highest", 2, first["last_model_path"])
        assert len(notices) == 1
        assert jax.config.jax_default_matmul_precision == "highest"
    assert checkpoint.metadata(changed["last_model_path"])["progress"][key] == "highest"
    assert json.loads((tmp_path / "highest" / "manifest.json").read_text())["progress"][key] == "highest"

    with np.load(first["last_model_path"], allow_pickle=False) as archive:
        saved = dict(archive)
    metadata = json.loads(str(saved["metadata"]))
    assert metadata["progress"].pop("periodic_packing") == 2
    assert metadata["progress"].pop(key) is None
    saved["metadata"] = json.dumps(metadata)
    legacy = tmp_path / "legacy.npz"
    np.savez(legacy, **saved)
    with jax.default_matmul_precision(None):
        with pytest.warns(RuntimeWarning, match="Resuming with FP32 periodic packing v2") as notices:
            resumed = train("resumed", 2, str(legacy))
    assert len(notices) == 1 and key not in str(notices[0].message)
    progress = checkpoint.metadata(resumed["last_model_path"])["progress"]
    assert progress[key] is None
    assert progress["step"] == 2 and progress["periodic_packing"] == 2


@pytest.mark.parametrize("dtype, pbc, version", [
    ("float64", True, None), ("float32", False, None), ("float32", True, 2),
])
def test_packing_warnings_only_for_affected_runs(dtype, pbc, version):
    import warnings
    from types import SimpleNamespace

    jax = pytest.importorskip("jax")
    pytest.importorskip("optax")
    from curator.backends.jax.train.engine import _record_precision

    frame = SimpleNamespace(pbc=np.array([False, pbc, False]))
    domains = {"replay": SimpleNamespace(train=[], validation=[]),
               "main": SimpleNamespace(train=[], validation=[frame])}
    progress = {} if version is None else {"periodic_packing": version}
    with warnings.catch_warnings(), jax.default_matmul_precision(None):
        warnings.simplefilter("error")
        _record_precision(progress, domains, dtype, resuming=True)
    assert progress.get("periodic_packing") == version


def test_runtime_matmul_precision_is_observed_without_overriding_jax():
    import warnings

    jax = pytest.importorskip("jax")
    pytest.importorskip("optax")
    from curator.backends.jax.train.engine import _record_precision

    key = "jax_default_matmul_precision"
    progress = {}
    with warnings.catch_warnings(), jax.default_matmul_precision("highest"):
        warnings.simplefilter("error")
        _record_precision(progress, {}, "float32", resuming=False)
        _record_precision(progress, {}, "float32", resuming=True)
        assert progress[key] == "highest"
    with warnings.catch_warnings(), jax.default_matmul_precision(None):
        warnings.simplefilter("error")
        _record_precision(progress.copy(), {}, "float64", resuming=True)
        with pytest.warns(RuntimeWarning, match="jax_default_matmul_precision=None"):
            _record_precision(progress, {}, "float32", resuming=True)
        _record_precision(progress, {}, "float32", resuming=True)
        assert progress[key] is None and jax.config.jax_default_matmul_precision is None


@pytest.mark.parametrize("interval, advances", [("step", 4), ("epoch", 1)])
def test_exponential_scheduler_with_accumulation_and_partial_resume(tmp_path, interval, advances):
    pytest.importorskip("jax")
    pytest.importorskip("optax")
    dataset = tmp_path / "varying.traj"
    frames = []
    for distance in np.linspace(.7, 1., 8):
        atoms = Atoms("H2", positions=[[0., 0., 0.], [0., 0., distance]])
        atoms.calc = SinglePointCalculator(atoms, energy=float(distance ** 2),
                                           forces=[[0., 0., 2 * distance], [0., 0., -2 * distance]])
        frames.append(atoms)
    write(dataset, frames)

    def run(name, steps, resume=None):
        return runner.train({
            "run_path": str(tmp_path / name),
            "data": {"datapath": str(dataset), "num_train": 6, "num_val": 2,
                     "train_val_split": "sequential", "batch_size": 1},
            "model": {"representation": {"num_interactions": 1, "num_features": 4, "num_basis": 3}},
            "trainer": {"max_epochs": 2, "max_steps": steps, "accumulate_grad_batches": 2},
            "jax": {"resume": resume},
            "task": {"optimizer": {"lr": .002}, "scheduler_interval": interval,
                     "scheduler": {"_target_": "torch.optim.lr_scheduler.ExponentialLR", "gamma": .5}},
        })

    expected = run("continuous", 4)
    partial = run("partial", 2)
    assert partial["lr"] == pytest.approx(.002 * (.25 if interval == "step" else 1.))
    resumed = run("resumed", 4, partial["last_model_path"])
    assert expected["lr"] == pytest.approx(.002 * .5 ** advances)
    assert resumed["lr"] == expected["lr"]
    assert resumed["metrics"] == expected["metrics"]
