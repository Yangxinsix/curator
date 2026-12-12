"""Weight transfer and adapter tests on CPU with no Torch dependency."""
import numpy as np
import pytest

jax = pytest.importorskip("jax")
jnp = pytest.importorskip("jax.numpy")

from curator.backends.jax.models.finetune import (
    initialize_from, merge_lora, parameter_groups, prepare_model, trainable_mask,
)
from curator.backends.jax.models.painn import PaiNN


def _batch():
    return {
        "_edge_index": jnp.array([[0, 1], [1, 0]]), "_cell_shift": jnp.zeros((2, 3)),
        "cell": jnp.zeros((1, 3, 3)), "_image_index": jnp.array([0, 0]),
        "atomic_numbers": jnp.array([1, 8]), "n_atoms": jnp.array([2]),
        "positions": jnp.array([[0., 0., 0.], [1., 0., 0.]], dtype=jnp.float32),
        "node_mask": jnp.ones(2, bool), "edge_mask": jnp.ones(2, bool),
    }


def _tuned(base, **wrapper):
    return prepare_model(base, {"finetune": "lora", "wrapper": {"lora_rank": 2, **wrapper}})


def test_full_weight_transfer_and_head_only():
    model = PaiNN(4, 1, 3, 3.)
    params = model.initialize(5, "float32")
    assert prepare_model(model, {"finetune": "full"}) is model
    assert all(trainable_mask(model).values())
    head = prepare_model(model, {"finetune": "head_only"})
    loaded = initialize_from(head, model, params, seed=1, dtype="float32")
    assert set(loaded) == set(params)
    grads = jax.grad(lambda p: head.predict(p, _batch())[0].sum())(loaded)
    for key, value in params.items():
        np.testing.assert_array_equal(loaded[key], value)
        assert trainable_mask(head)[key] == key.startswith("readout.")
        if not key.startswith("readout."):
            np.testing.assert_array_equal(grads[key], 0.)
    assert jnp.abs(grads["readout.readout_mlp.1.linear.bias"]).sum() > 0


def test_lora_selection_gradients_and_merge():
    base = PaiNN(4, 1, 3, 3.)
    batch = _batch()
    params = base.initialize(19, "float32")
    model = _tuned(base, lora_target_groups=["readout"], lora_alpha=3.)
    adapted = initialize_from(model, base, params, seed=3, dtype="float32")
    assert set(adapted) == set(model.shapes()) == set(model.trainable_mask())
    assert adapted["readout.readout_mlp.1.linear.lora_B"].shape == (1, 1)
    for a, b in zip(base.predict(params, batch), model.predict(adapted, batch)):
        np.testing.assert_array_equal(a, b)
    mask, groups = trainable_mask(model), parameter_groups(model)
    for key in adapted:
        if key.endswith((".lora_A", ".lora_B")):
            assert key.startswith("readout.") and mask[key] and groups[key] == "adapter"
        else:
            assert mask[key] != key.startswith("readout.")

    def loss(p):
        energy, forces = model.predict(p, batch)
        return jnp.square(energy - 3.).sum() + jnp.square(forces - 1.).sum()

    grads = jax.jit(jax.grad(loss))(adapted)
    assert any(np.any(grads[k]) for k in grads if k.endswith(".lora_B"))
    for key in params:
        if not mask[key]:
            np.testing.assert_array_equal(grads[key], 0.)
    changed = {key: x - grads[key] * 0.01 if groups[key] == "adapter" else x
               for key, x in adapted.items()}
    plain, merged = merge_lora(model, changed)
    assert plain is base and set(merged) == set(params)
    assert any(np.any(params[k] != merged[k]) for k in params)
    for key in model.targets:
        prefix = key.removesuffix(".weight")
        a, b = changed[prefix + ".lora_A"], changed[prefix + ".lora_B"]
        np.testing.assert_allclose(merged[key], params[key] + (a @ b) * (3 / a.shape[1]))
    copied = initialize_from(base, model, changed, seed=10, dtype="float32")
    for a, b in zip(base.predict(copied, batch), model.predict(changed, batch)):
        np.testing.assert_array_equal(a, b)


def test_target_groups_and_freeze_option():
    base = PaiNN(4, 1, 3)
    lora = _tuned(base, lora_freeze_base=False, lora_target_groups="message_layers")
    assert all(k.startswith("message_layers.") for k in lora.targets)
    assert all(lora.trainable_mask().values())
    all_linear = _tuned(base)
    assert "atom_embedding.weight" not in all_linear.targets
    a = all_linear.initialize(3, "float32")
    b = all_linear.initialize(3, "float32")
    for key in a:
        np.testing.assert_array_equal(a[key], b[key])


@pytest.mark.parametrize("options", [
    {"lora_target_groups": ["embedding"]}, {"lora_target_groups": ["readout", "bogus"]},
    {"lora_rank": 0}, {"lora_rank": 2.5}, {"lora_alpha": float("nan")},
    {"lora_freeze_base": "false"}, {"backend": "cueq"},
])
def test_invalid_adapter_options_fail_before_training(options):
    with pytest.raises(ValueError):
        _tuned(PaiNN(), **options)


def test_complete_transfer_rejects_mismatched_models_or_arrays():
    base = PaiNN(4, 1, 3, 3.)
    params = base.initialize(5, "float32")
    for target in (PaiNN(4, 1, 3, 4.), PaiNN(5, 1, 3, 3.)):
        with pytest.raises(ValueError, match="matching model"):
            initialize_from(target, base, params, seed=1, dtype="float32")
    for bad in ({}, {**params, "extra": 0}, {**params, "atom_embedding.weight": jnp.zeros(3)}):
        with pytest.raises(ValueError):
            initialize_from(base, base, bad, seed=1, dtype="float32")


def test_equivariant_parameters_require_explicit_opt_in():
    class Example:
        def shapes(self):
            return {"product.weight": (2, 2), "readout.projection": (2, 1)}

        def atomic_energy(self, params, batch, positions):
            return (batch["features"] @ params["readout.projection"])[:, 0]

    with pytest.raises(ValueError, match="no declared"):
        _tuned(Example())

    class ScalarReadout(Example):
        def lora_targets(self):
            return {"readout.projection": "readout"}

    model = _tuned(ScalarReadout())
    assert model.targets == ("readout.projection",)
    params = {key: jnp.ones(shape) for key, shape in model.shapes().items()}
    batch = {"features": jnp.eye(2)}
    np.testing.assert_array_equal(model.atomic_energy(params, batch, None), jnp.full(2, 17.))
