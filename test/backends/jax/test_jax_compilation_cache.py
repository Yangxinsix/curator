"""Offline checks of the JAX persistent compilation cache on CPU."""

import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from curator.backends.jax import runner
from curator.backends.jax.compilation_cache import cache_info


@pytest.mark.parametrize("directory", ["", " ", "gs://bucket", False, 42])
def test_invalid_cache_paths_fail_during_preflight(directory):
    with pytest.raises(ValueError, match="jax.compilation_cache_dir"):
        runner.validate_config({"jax": {"compilation_cache_dir": directory}})


@pytest.mark.parametrize("threshold", [-1, "0", float("inf"), float("nan"), True])
def test_invalid_cache_thresholds_fail_during_preflight(threshold):
    with pytest.raises(ValueError, match="jax.compilation_cache_min_compile_time_secs"):
        runner.validate_config({"jax": {"compilation_cache_min_compile_time_secs": threshold}}, evaluate=True)


def test_preflight_resolves_local_paths_without_creating_cache(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    for name in ("~/cache", Path("cache")):
        config = {"model_path": "best.npz", "datapath": "data.traj", "jax": {"compilation_cache_dir": name}}
        validated = runner.validate_config(config, evaluate=True)
        assert config["jax"]["compilation_cache_dir"] == name
        assert validated["jax"]["compilation_cache_dir"] == str(tmp_path / "cache")
        assert not (tmp_path / "cache").exists()
    (tmp_path / "file").touch()
    with pytest.raises(ValueError, match="jax.compilation_cache_dir"):
        runner.validate_config({"jax": {"compilation_cache_dir": "file"}})


@pytest.mark.parametrize(("key", "value"), [
    ("compilation_cache_dir", "cache"),
    ("compilation_cache_min_compile_time_secs", 0),
])
def test_torch_evaluation_rejects_explicit_cache_options(key, value, capsys):
    from curator.api import evaluate
    from curator.commands.evaluate import evaluate_main

    with pytest.raises(ValueError, match="training_backend='jax'"):
        evaluate("model.ckpt", "data.traj", **{key: value})
    flag = "--" + key.replace("_", "-")
    assert evaluate_main([f"{flag}={value}", "data.traj", "model.ckpt", "--dry-run", "--json"]) == 1
    assert "--training-backend jax" in json.loads(capsys.readouterr().out)["error"]["message"]


def test_evaluation_cache_cli_and_optional_metadata(tmp_path, monkeypatch, capsys):
    from curator.api import evaluate
    from curator.commands.evaluate import evaluate_main

    path = tmp_path / "test cache"
    out = tmp_path / "output"
    args = [f"--compilation-cache-dir={path}", "--compilation-cache-min-compile-time-secs", "0",
            "--training-backend", "jax", "--out", str(out), "data.traj", "best.npz", "--json"]
    assert evaluate_main([*args, "--dry-run"]) == 0
    preview = json.loads(capsys.readouterr().out)["config"]["jax"]
    assert preview["compilation_cache_dir"] == str(path)
    assert preview["compilation_cache_min_compile_time_secs"] == 0
    assert not path.exists() and not out.exists()

    def fake_evaluate(cfg):
        assert cfg.jax.compilation_cache_dir == str(path)
        assert cfg.jax.compilation_cache_min_compile_time_secs == 0
        metrics = {"energy": {"count": 1}}
        (Path(cfg.run_path) / "metrics.json").write_text(json.dumps(metrics))
        return metrics

    monkeypatch.setattr(runner, "evaluate", fake_evaluate)
    assert evaluate_main(args) == 0
    assert "compilation_cache" not in json.loads(capsys.readouterr().out)
    result = evaluate("best.npz", "data.traj", training_backend="jax", compilation_cache_dir=path,
                      compilation_cache_min_compile_time_secs=0)
    assert "compilation_cache" not in result


def test_repeated_api_calls_restore_original_state_even_when_evaluation_fails(tmp_path, monkeypatch):
    jax = pytest.importorskip("jax")
    pytest.importorskip("optax")
    from curator.backends.jax.train import engine

    before = cache_info()
    platforms = jax.config.jax_platforms
    env = {k: v for k, v in os.environ.items() if k.startswith("JAX_")}

    def fail(cfg):
        assert cache_info()["directory"] == str(tmp_path / "failed")
        assert cache_info()["min_compile_time_secs"] == 0.125
        raise RuntimeError("evaluation failed")

    monkeypatch.setattr(engine, "evaluate", fail)
    with pytest.raises(RuntimeError, match="evaluation failed"):
        runner.evaluate({"model_path": "best.npz", "datapath": "unused.traj",
                         "jax": {"compilation_cache_dir": tmp_path / "failed",
                                 "compilation_cache_min_compile_time_secs": 0.125}})
    assert cache_info() == before
    monkeypatch.setattr(engine, "train", lambda cfg, devices: cache_info())
    for name in ("one", "two"):
        info = runner.train({"data": {"datapath": "unused.traj"},
                             "jax": {"compilation_cache_dir": tmp_path / name}})
        assert info["directory"] == str(tmp_path / name)
        assert info["min_compile_time_secs"] == before["min_compile_time_secs"]
        assert cache_info() == before
    assert jax.config.jax_platforms == platforms
    assert {k: v for k, v in os.environ.items() if k.startswith("JAX_")} == env


# Each process loads its own JAX runtime, so a memory-only jit cache cannot
# produce a hit in this test. Train and evaluate through the normal entry points.
_WORKER = """
from pathlib import Path
import json, sys
import jax
from curator.api import evaluate
from curator.backends.jax import runner
from curator.backends.jax.compilation_cache import cache_info

root, run = Path(sys.argv[1]), sys.argv[2]
before = cache_info()
events = []
jax.monitoring.register_event_listener(lambda event, **kw: events.append(event))
options = dict(compilation_cache_dir=None, compilation_cache_min_compile_time_secs=None)
if run == "cold":
    options.update(compilation_cache_dir=root / "shared", compilation_cache_min_compile_time_secs=0.)
source = str(root / "example.traj")
result = runner.train({
    "device": "cpu", "run_path": str(root / run), "jax": options,
    "data": {"datapath": source, "num_train": 2, "num_val": 1,
             "batch_size": 2, "train_val_split": "sequential"},
    "model": {"representation": {"num_interactions": 1, "num_features": 4, "num_basis": 3}},
    "trainer": {"max_epochs": 1},
})
assert cache_info() == before
# An already opened file cache must follow a directory switch in one process.
options["compilation_cache_dir"] = root / "evaluation_cache"
disk = evaluate(root / run, source, training_backend="jax", out=root / run / "eval", **options)
hits = events.count("/jax/compilation_cache/cache_hits")
memory = evaluate(root / run, source, training_backend="jax", **options)
assert memory["artifacts"] == {} and memory["metrics"] == disk["metrics"]
assert memory["compilation_cache"] == disk["compilation_cache"] == {
    "enabled": True, "directory": str(root / "evaluation_cache"), "min_compile_time_secs": 0.,
}
assert cache_info() == before
print(json.dumps({"loss": result["metrics"]["total_loss"], "hits": hits}))
"""


def test_train_and_evaluate_reuse_compiled_executables_in_another_process(tmp_path):
    pytest.importorskip("jax")
    pytest.importorskip("optax")
    pytest.importorskip("curator.native._neighbors")
    from ase import Atoms
    from ase.calculators.singlepoint import SinglePointCalculator
    from ase.io import write

    frames = []
    for d in (0.7, 0.8, 0.9):
        atoms = Atoms("H2", positions=[[0, 0, 0], [0, 0, d]])
        atoms.calc = SinglePointCalculator(atoms, energy=d ** 2, forces=[[0, 0, 2*d], [0, 0, -2*d]])
        frames.append(atoms)
    write(tmp_path / "example.traj", frames)
    shared = str(tmp_path / "shared")
    results = {}
    for run in ("cold", "warm"):
        # Explicit options override the first process' disabled cache. In the
        # second process null options inherit the existing JAX configuration.
        cold = run == "cold"
        env = dict(os.environ, CUDA_VISIBLE_DEVICES="", JAX_PLATFORMS="cpu",
                   JAX_ENABLE_COMPILATION_CACHE="false" if cold else "true",
                   JAX_COMPILATION_CACHE_DIR=str(tmp_path / "ambient") if cold else shared,
                   JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS="7.5" if cold else "0",
                   JAX_PERSISTENT_CACHE_MIN_ENTRY_SIZE_BYTES="-1", JAX_COMPILATION_CACHE_MAX_SIZE="-1")
        output = subprocess.check_output([sys.executable, "-c", _WORKER, str(tmp_path), run],
                                         env=env, text=True, timeout=120)
        results[run] = json.loads(output.splitlines()[-1])
        for file, directory in (("manifest.json", shared), ("eval/evaluation.json", str(tmp_path / "evaluation_cache"))):
            info = json.loads((tmp_path / run / file).read_text())["compilation_cache"]
            assert info == {"enabled": True, "directory": directory, "min_compile_time_secs": 0.}
            assert any(Path(directory).iterdir())
    assert not (tmp_path / "ambient").exists()
    assert results["cold"]["hits"] == 0
    assert results["warm"]["hits"] > 0
    assert results["warm"]["loss"] == pytest.approx(results["cold"]["loss"])
