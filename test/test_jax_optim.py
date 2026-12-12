"""AdamW state and group semantics for the optional JAX training backend."""

import numpy as np
import pytest

jax = pytest.importorskip("jax")
optax = pytest.importorskip("optax")
try:
    from jax import enable_x64
except ImportError:
    from jax.experimental import enable_x64

from curator.backends.jax import checkpoint
from curator.backends.jax.optim import advance, optimizer, schedule_lr


def _params():
    return {
        "repr.weight": np.array([1., -2.]),
        "readout.weight": np.array([3.]),
        "repr.lora_A": np.array([.2, .4]),
    }


class _Model:
    def shapes(self):
        return {key: value.shape for key, value in _params().items()}


_GROUPS = {"repr.weight": "representation", "readout.weight": "readout", "repr.lora_A": "adapter"}


def _commit(tx, clip=2., decay=.99):
    return jax.jit(lambda *args: advance(tx, *args, clip=clip, decay=decay, use_num_updates=True))


def _equal(a, b):
    assert jax.tree.structure(a) == jax.tree.structure(b)
    for lhs, rhs in zip(jax.tree.leaves(a), jax.tree.leaves(b)):
        np.testing.assert_array_equal(lhs, rhs)


@pytest.mark.parametrize("amsgrad", [False, True])
def test_group_adamw_matches_torch_and_resumes(amsgrad, tmp_path):
    import torch

    with enable_x64(True):
        opts = dict(betas=(.8, .9), eps=1.e-6, amsgrad=amsgrad, weight_decay=.03, lr=.01)
        overrides = {"adapter": dict(lr=.04, weight_decay=0.)}
        tx = optimizer(**opts, optimizer_groups=overrides, parameter_groups=_GROUPS,
                       trainable={k: k != "repr.weight" for k in _GROUPS})
        params = ema = _params()
        state = tx.init(params)
        commit = _commit(tx)
        trainable = {k: torch.tensor(v) for k, v in params.items() if k != "repr.weight"}
        reference = torch.optim.AdamW([
            dict(params=[trainable["readout.weight"]]),
            dict(params=[trainable["repr.lora_A"]], **overrides["adapter"]),
        ], **opts)
        for i, magnitude in enumerate([4., .1, -.2, 1.9]):
            lr = opts["lr"] / (i + 1)
            grads = {"repr.weight": np.array([1.e30, 1.e30]),
                     "readout.weight": np.array([magnitude]),
                     "repr.lora_A": np.array([-magnitude, .5 * magnitude])}
            for group, rate in zip(reference.param_groups, (lr, 4 * lr)):
                group["lr"] = rate
            for k, tensor in trainable.items():
                tensor.grad = torch.tensor(grads[k])
            torch.nn.utils.clip_grad_norm_(list(trainable.values()), 2.)
            reference.step()

            last_ema = ema
            result = commit(params, ema, state, grads, lr, i, True)
            if i == 2:
                path = tmp_path / "opt.npz"
                checkpoint.save(path, {}, params, ema, state)
                restored = checkpoint.restore(path, _Model(), np.float64, tx)
                _equal(commit(*restored, grads, lr, i, True), result)
            params, ema, state = result
            np.testing.assert_array_equal(params["repr.weight"], _params()["repr.weight"])
            for k, tensor in trainable.items():
                np.testing.assert_allclose(params[k], tensor.numpy(), rtol=1e-12, atol=1e-12)
                alpha = (i + 2.) / (i + 11.)
                np.testing.assert_allclose(ema[k], alpha * last_ema[k] + (1 - alpha) * params[k])
            _equal(commit(params, ema, state, grads, lr, i, False), result)


def test_head_only_and_legacy_adam_state():
    with enable_x64(True):
        params = _params()
        groups = {"readout": {"lr": .03}}
        lr = schedule_lr(0., groups)
        assert lr == .03
        tx = optimizer(lr=0., optimizer_groups=groups, parameter_groups=_GROUPS)
        gradients = jax.tree.map(np.ones_like, params)
        new, _, _ = _commit(tx)(params, params, tx.init(params), gradients, lr, 0, True)
        for k in params:
            change = lr / (1 + 1.e-8) if k == "readout.weight" else 0.
            np.testing.assert_allclose(new[k], params[k] - change)

        legacy = optax.chain(optax.scale_by_adam(), optax.add_decayed_weights(0.))
        current = optimizer(parameter_groups=_GROUPS, trainable=dict.fromkeys(_GROUPS, True))
        _equal(legacy.init(params), current.init(params))


def test_optimizer_rejects_invalid_settings():
    with pytest.raises(ValueError, match="lr"):
        optimizer(lr=np.inf)
    with pytest.raises(ValueError, match="trainable"):
        optimizer(parameter_groups=_GROUPS, trainable=dict.fromkeys(_GROUPS, False))
    with pytest.raises(ValueError, match="momentum"):
        optimizer(parameter_groups=_GROUPS, optimizer_groups={"adapter": {"momentum": .8}})
