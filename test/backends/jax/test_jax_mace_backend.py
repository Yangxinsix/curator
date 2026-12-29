"""MACE operator selection, dependency handling and portable parameters."""

from dataclasses import asdict
import json
from types import SimpleNamespace

import numpy as np
import pytest

jax = pytest.importorskip("jax")
pytest.importorskip("e3nn_jax")

from curator.backends.jax import checkpoint, runner
from curator.backends.jax.models import build_model, load_model, model_from_spec
from curator.backends.jax.models import mace_cueq
from curator.backends.jax.tasks.calibration import Calibration


def _setup(backend, *, omit_wrapper=False):
    rep = dict(_target_="curator.model.MACE", cutoff=3., num_features=2, num_basis=3,
               lmax=1, num_interactions=1, radial_MLP=[3], correlation=2)
    cfg = dict(model=dict(representation=rep), wrapper=dict(backend=backend), data={})
    if omit_wrapper:
        del cfg["wrapper"]
    domain = SimpleNamespace(statistics=dict(n_atoms=2), avg_num_neighbors=1., species=[1],
                             train=[], validation=[], topology=dict(cutoff=3.), name="default")
    assert runner._model(cfg) == "mace"
    return build_model(cfg, {"default": domain})


def test_default_and_cpu_auto_require_no_optional_dependency(monkeypatch):
    monkeypatch.setattr(mace_cueq, "_load_cueq", lambda **kw: pytest.fail("Unexpected cuEq import"))
    with jax.default_device(jax.local_devices(backend="cpu")[0]):
        assert _setup("auto")[0].backend == "e3nn"
    monkeypatch.setattr(mace_cueq, "_on_cuda", lambda: True)
    for backend in (None, "e3nn"):
        model, _ = _setup(backend)
        assert model.backend == "e3nn" and model._kernels is None


@pytest.mark.parametrize("error", [ModuleNotFoundError("cuequivariance_jax"), OSError("libcue_ops_jax.so")])
def test_auto_falls_back_only_for_optional_dependencies(monkeypatch, caplog, error):
    def missing(*, cuda):
        assert cuda
        raise error

    monkeypatch.setattr(mace_cueq, "_on_cuda", lambda: True)
    monkeypatch.setattr(mace_cueq, "_load_cueq", missing)
    assert _setup("auto")[0].backend == "e3nn"
    assert "falling back to e3nn" in caplog.text and str(error) in caplog.text
    with pytest.raises(ImportError, match="wrapper.backend=cueq"):
        _setup("cueq")


def test_reject_invalid_operator():
    with pytest.raises(ValueError, match="wrapper.backend"):
        _setup("unknown")
    with pytest.raises(ValueError, match="wrapper.backend"):
        model_from_spec(dict(name="painn"), backend="cueq")


def test_cli_operator_selection(capsys):
    from curator.commands.evaluate import evaluate_main

    args = ["--wrapper-backend=cueq", "data.traj", "model.npz", "--dry-run", "--json"]
    assert evaluate_main(args) == 1
    assert "--wrapper-backend" in json.loads(capsys.readouterr().out)["error"]["message"]
    assert evaluate_main([*args, "--training-backend", "jax"]) == 0
    assert json.loads(capsys.readouterr().out)["config"]["wrapper"]["backend"] == "cueq"


def test_resume_from_omitted_wrapper_keeps_other_settings():
    _, spec = _setup(None, omit_wrapper=True)
    _, explicit = _setup("e3nn")
    saved = dict(format=checkpoint.FORMAT, model=spec, progress={}, sampler=dict(batch_size=1))
    checkpoint.verify_resume(saved, {"model": explicit})
    checkpoint.verify_resume(dict(saved, model=explicit), {"model": spec})
    with pytest.raises(ValueError, match="model changed"):
        checkpoint.verify_resume(saved, {"model": dict(explicit, wrapper={"rank": 2})})


def test_interchangeable_checkpoint_and_optimizer_state(tmp_path):
    pytest.importorskip("cuequivariance_jax")
    optax = pytest.importorskip("optax")
    reference, spec = _setup(None)
    accelerated, fast_spec = _setup("cueq")
    assert fast_spec == spec
    assert accelerated.backend == "cueq"
    assert accelerated.shapes() == reference.shapes()
    params = reference.initialize(41, np.float32)
    ema = jax.tree.map(lambda x: x * .95, params)
    tx = optax.adamw(1.e-4)
    _, state = tx.update(params, tx.init(params), params)
    file = tmp_path / "weights.npz"
    info = dict(format=checkpoint.FORMAT, calibration=asdict(Calibration()), dtype="float32",
                model=spec, progress={}, sampler=dict(batch_size=1, sampling=None))
    checkpoint.save(file, info, params, ema, state)
    saved = checkpoint.metadata(file)
    checkpoint.verify_resume(saved, {"model": fast_spec})
    _, omitted = _setup(None, omit_wrapper=True)
    checkpoint.verify_resume(dict(saved, model=omitted), {"model": fast_spec})
    restored = checkpoint.restore(file, accelerated, "float32", tx)
    for actual, expected in zip(jax.tree.leaves(restored), jax.tree.leaves((params, ema, state)), strict=True):
        np.testing.assert_array_equal(actual, expected)
    for backend, resolved in [(None, "e3nn"), ("cueq", "cueq")]:
        model, weights, _, _ = load_model(file, backend=backend)
        assert model.backend == resolved
        for k in weights:
            np.testing.assert_array_equal(weights[k], ema[k])
