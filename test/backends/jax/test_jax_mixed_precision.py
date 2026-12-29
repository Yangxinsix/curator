"""Mixed dense products and recoverable FP16 gradients on the CPU backend."""

import json

import numpy as np
import pytest
from ase import Atoms
from ase.calculators.singlepoint import SinglePointCalculator
from ase.io import write

jax = pytest.importorskip("jax")
jnp = pytest.importorskip("jax.numpy")
pytest.importorskip("optax")

from curator.backends.jax import runner
from curator.backends.jax.data import Frame, collate
from curator.backends.jax.models import enable_x64
from curator.backends.jax.models.painn import PaiNN
from curator.backends.jax.train.precision import LossScale, Projection
from curator.backends.jax.train.step import Calibration, loss_gradients, optimizer
from curator.backends.jax.train.updates import make_update
from curator.core.batching import Bucket


def _batch():
    frame = Frame.from_atoms(Atoms("H2", positions=[[0, 0, 0], [0., 0., .8]]), cutoff=3.)
    frame.targets.update(energy=.5, forces=np.zeros((2, 3)))
    return collate([frame], [Bucket(2, 3, 2)], "float32")


@pytest.mark.parametrize(("compute", "ir_type"), [("float16", "xf16>"), ("bfloat16", "xbf16>")])
def test_projection_accumulator_and_force_gradients(compute, ir_type):
    with enable_x64(False):
        model = PaiNN(num_features=4, num_interactions=1, num_basis=3)
        params, batch = model.initialize(3, "float32"), _batch()
        grad = loss_gradients(model, Calibration(), (1., 1.), None, compute)
        scale = LossScale.create(1.) if compute == "float16" else None
        ir = jax.jit(grad).lower(params, batch, None, scale).as_text()
        assert any("dot_general" in line and ir_type in line and "xf32>" in line for line in ir.splitlines())
        (loss, totals), grads = grad(params, batch, None, scale)
        assert "_projection" not in batch
        assert totals["forces_sum"] > 0
        for value in jax.tree.leaves((loss, params, grads)):
            assert value.dtype == np.float32 and np.all(np.isfinite(value))
        assert np.any(grads["readout.readout_mlp.1.linear.weight"] != 0.)
    with enable_x64(True):
        x = jnp.array([[1.0000000001]], jnp.float64)
        exact = Projection(compute)(x, jnp.ones((1, 1), jnp.float32))
        assert exact.dtype == np.float64
        np.testing.assert_array_equal(exact, x)


class _Linear:
    def energy(self, params, batch, positions):
        value = batch["_projection"](jnp.ones((1, 1), jnp.float32), params["x"])
        return jnp.broadcast_to(value[0, 0], batch["graph_mask"].shape)


@pytest.mark.parametrize("count", [1, 2])
def test_overflow_changes_only_scale_and_unscales_before_clipping(count):
    with enable_x64(False):
        params = {"x": jnp.ones((1, 1), jnp.float32)}
        tx = optimizer(weight_decay=.1)
        state = tx.init(params)
        run = make_update(_Linear(), Calibration(), {"energy": 1.}, tx, clip=2., compute_dtype="float16")
        batch = _batch()
        # A two-atom graph contributes a derivative of 3 at the cast for
        # every microbatch after dividing by the global observation count.
        batch["targets"]["energy"][0] = 1. - 6. * count
        args = params, params, state, [batch] * count, .01, 0
        scale = LossScale.create()
        first = run(*args, scale)
        parts = first[4]
        assert not first[-1] and parts["overflow"]
        assert parts["loss_scale"] == LossScale.create(16384.)
        for a, b in zip(jax.tree.leaves(first[:3]), jax.tree.leaves(args[:3])):
            np.testing.assert_array_equal(a, b)
        updated, ema, slots, _, parts, used = run(*args, parts["loss_scale"])
        assert used and not parts["overflow"]
        assert parts["loss_scale"] == LossScale.create(16384., 1)
        assert updated["x"].dtype == ema["x"].dtype == slots[0].mu["x"].dtype == np.float32
        np.testing.assert_allclose(slots[0].mu["x"], .2, rtol=1.e-6)
        with pytest.raises(ValueError, match="loss scale"):
            run(*args)
        with pytest.raises(ValueError, match="FP32 master"):
            run({"x": params["x"].astype("float16")}, *args[1:], scale)


def test_growth_and_configuration():
    scale = LossScale.create(1024., LossScale.GROWTH_INTERVAL - 1)
    assert scale.update(False, False) == scale
    assert scale.update(True, False) == LossScale.create(2048.)
    assert scale.update(False, True) == LossScale.create(512.)
    with pytest.raises(ValueError, match="loss scale"):
        LossScale.restore({})
    with pytest.raises(ValueError, match="growth counter"):
        LossScale.create(1024., LossScale.GROWTH_INTERVAL)
    with pytest.raises(ValueError, match="jax.dtype=float32"):
        runner.validate_config({"trainer": {"precision": "bf16-mixed"}, "jax": {"dtype": "float64"}})


def test_fp16_restart_preserves_scale_slots_and_master_weights(tmp_path):
    frames = []
    for i in range(4):
        atoms = Atoms("H2", positions=[[0., 0., 0.], [0., 0., .8 + .01 * i]])
        atoms.calc = SinglePointCalculator(atoms, energy=.01 * i, forces=[[1., 0., 0.], [-1., 0., 0.]])
        frames.append(atoms)
    path = tmp_path / "tiny.traj"
    write(path, frames)

    def run(name, epochs, resume=None, precision="16-mixed"):
        return runner.train({
            "run_path": str(tmp_path / name), "device": "cpu",
            "data": {"datapath": str(path), "num_train": 3, "num_val": 1,
                     "train_val_split": "sequential", "batch_size": 1},
            "model": {"representation": {"num_interactions": 1, "num_features": 4, "num_basis": 3}},
            "jax": {"resume": resume},
            "trainer": {"max_epochs": epochs, "precision": precision},
            "task": {"loss_weights": {"energy": .01, "forces": .01}},
        })

    full = run("full", 2)
    first = run("first", 1)
    assert first["loss_scale"]["good_steps"] == first["step"] == 3
    resumed = run("resumed", 2, first["last_model_path"])
    assert resumed["loss_scale"] == full["loss_scale"] == {"value": 32768., "good_steps": 6}
    assert resumed["metrics"] == full["metrics"]
    with np.load(full["last_model_path"]) as a, np.load(resumed["last_model_path"]) as b:
        for name in a.files:
            if name == "metadata":
                metadata = json.loads(str(b[name]))
                assert metadata["settings"]["step"]["compute_dtype"] == "float16"
                assert metadata["progress"]["loss_scale"] == resumed["loss_scale"]
            else:
                np.testing.assert_array_equal(a[name], b[name])
                assert a[name].dtype in (np.float32, np.int32)
    with pytest.raises(ValueError, match="settings changed"):
        run("bad", 2, first["last_model_path"], "bf16-mixed")
