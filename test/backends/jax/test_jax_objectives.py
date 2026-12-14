"""Additive objective statistics, masking and differentiation of teacher labels."""

from types import SimpleNamespace

import numpy as np
import pytest

from curator.backends.jax.tasks import objectives as obj

jax = pytest.importorskip("jax")
import jax.numpy as jnp
try:
    from jax import enable_x64
except ImportError:
    from jax.experimental import enable_x64

from curator.backends.jax.tasks import observables as obs


class Quadratic:
    def energy(self, k, data, positions):
        atomic = 0.5 * k * (positions ** 2).sum(-1)
        return jax.ops.segment_sum(atomic, data["_image_index"], len(data["graph_mask"]))

    def residual_forces(self, k, batch):
        return k * batch["positions"]

    def atomic_charge(self, k, batch, positions):
        return positions[:, 0] * k


CAL = SimpleNamespace(shift=0., scale=1.)


@pytest.fixture
def data():
    with enable_x64(True):
        yield {
            "positions": np.arange(12.).reshape(4, 3) / 6,
            "cell": np.stack([np.eye(3), np.zeros((3, 3)), np.zeros((3, 3))]),
            "n_atoms": np.array([2, 1, 0]),
            "_domain": np.array([1, 0, 1]),
            "_image_index": np.array([0, 0, 1, 2]),
            "atomic_numbers": np.array([1, 6, 1, 0]),
            "graph_mask": np.array([True, True, False]),
            "node_mask": np.array([True, True, True, False]),
            "weight": np.array([1.5, 0.5, 6.5]),
            "domain_weight": np.array([2., 1., 5.]),
            "targets": {"energy": np.zeros(3), "forces": np.zeros((4, 3))},
            "masks": {"energy": np.array([True, True, True]), "forces": np.array([True, True, True])},
        }


def test_configuration():
    default, weights = obj.from_config({})
    assert weights == {"energy": 1., "forces": 100.}
    assert default[0].per_atom and not default[1].per_atom
    entries = {
        "energy": {"loss_weight": 5},
        "forces": {"loss_fn": {"_target_": "curator.train.SpeciesBalancedLoss"}},
        "stress": {"loss_fn": {"_target_": "torch.nn.SmoothL1Loss", "beta": 0.2}},
        "teacher": {"name": "energy_distill", "student_property": "energy", "teacher_property": "teacher_energy"},
    }
    task = {"energy_per_atom_loss": False, "outputs": entries, "loss_weights": {"energy": 7.5}}
    targets, weights = obj.from_config({"task": task})
    assert weights == {"energy": 7.5, "forces": 100., "stress": 1., "energy_distill": 1.}
    assert not targets[0].per_atom
    assert targets[1].loss == "vector_mae" and targets[1].reduction == "per_species"
    assert targets[2].loss == "smooth_l1" and targets[2].delta == 0.2
    assert targets[3].only_train and targets[3].label == "teacher_energy"
    with pytest.raises(ValueError, match="finite"):
        obj.from_config({"task": {"loss_weights": {"energy": float("nan")}}})
    with pytest.raises(ValueError, match="Unsupported"):
        obj.from_config({"task": {"outputs": ["bad"]}})
    with pytest.raises(ValueError, match="node property"):
        obj.Target("stress", per_species_metrics=True)
    with pytest.raises(ValueError, match="graph property"):
        obj.Target("forces", per_atom_metrics=True)
    samples, _ = obj.from_config({"task": {"outputs": [
        "energy_hessian_sampled", "energy_hessian_sampled_distill",
    ]}})
    assert [t.label for t in samples] == ["energy_hessian", "teacher_energy_hessian"]


def test_hydra_metrics_do_not_change_loss_or_legacy_defaults():
    hydra = pytest.importorskip("hydra")
    with hydra.initialize_config_module(config_module="curator.configs", version_base=None):
        default = hydra.compose(config_name="train")
        cfg = hydra.compose(config_name="train", overrides=["task/outputs=energy_force_virial_per_species"])
    assert obj.from_config(default) == obj.from_config({})
    (energy, forces, virial), _ = obj.from_config(cfg)
    assert energy.per_atom_metrics and virial.per_atom_metrics
    assert forces.per_species_metrics and forces.reduction == "mean"
    assert energy.per_atom and not virial.per_atom


def test_masked_weighted_legacy_energy_force_loss_and_active(data):
    data["targets"]["forces"][0, 1] = np.nan
    data["masks"]["forces"][1] = False
    data["targets"]["energy"][:] = [1., -2., np.nan]
    cal = SimpleNamespace(shift=-0.5, scale=2.)
    weights = (1., 100.)

    @jax.jit
    def loss(v):
        stats = obj.errors((jnp.full(3, v), jnp.full((4, 3), v)), data, cal)
        return obj.reduce_loss(stats, weights), stats

    (value, stats), grad = jax.value_and_grad(loss, has_aux=True)(2.)
    assert stats["energy_count"] == 2 and stats["forces_count"] == 5
    # Standardized truths are [1, -0.75] and zero force.
    assert stats["energy_sum"] == pytest.approx(3 * 0.5**2 + 0.5 * 2.75**2)
    assert stats["forces_sum"] == 3 * 5 * 2.**2
    assert value == pytest.approx(stats["energy_sum"] / 2 + 1200.)
    assert grad == pytest.approx((3 * 0.5 + 2.75) / 2 + 1200.)
    assert obj.active(data, weights)
    data["domain_weight"][0] = 0
    assert not obj.active(data, (0., 1.))
    assert obj.active(data, weights)
    data["weight"][1] = 0
    assert not obj.active(data, weights)
    assert not obj.active(data, {"stress": 1.})
    assert obj.counts(data, {"stress": 1.})["stress_count"] == 0


@pytest.mark.parametrize("mode, power", [(None, 2), (True, 2), ("physical", 2), ("relative", -2), (False, 0)])
def test_domain_scaling_is_per_observation_and_skips_penalties(data, mode, power):
    cal = SimpleNamespace(shift=0., scale=(2., 4.))
    targets, weights = obj.from_config({"task": {
        "outputs": ["forces", "residual_forces", "atomic_charge"], "normalize_domain_loss": mode,
    }})
    data["targets"]["atomic_charge"] = np.zeros(4)
    model = Quadratic()
    val, stats = obj.objective(model, 1., data, cal, weights, targets)
    pred = obs.physical(obs.predict(model, 1., data, tuple(weights)), data, cal)
    x = data["positions"]
    np.testing.assert_allclose(pred["residual_forces"][:3], x[:3])
    np.testing.assert_allclose(pred["atomic_charge"][:3], x[:3, 0])
    first, second = (x[:2] ** 2).sum() * 3., (x[2] ** 2).sum() * 0.5
    assert stats["forces_sum"] == pytest.approx(first * 4**power + second * 2**power)
    assert stats["residual_forces_sum"] == pytest.approx(first + second)
    assert stats["residual_forces_count"] == 9
    assert stats["atomic_charge_count"] == 3
    assert stats["atomic_charge_sum"] == pytest.approx((x[:2, 0]**2).sum() * 3 + x[2, 0]**2 * 0.5)
    assert np.isfinite(val)


def test_species_and_structure_balance_survive_partitioning(data):
    targets = (
        obj.Target("elements", "forces", reduction="per_species", loss="vector_mae"),
        obj.Target("pos", "forces", reduction="per_structure", loss="vector_huber"),
    )
    weights = {"elements": 1., "pos": 2.}
    pred = {"forces": np.array([[0., 0., 0.], [0., 3., 4.], [0., 0., 2.], [99., 99., 99.]])}
    stats = obj.errors(pred, data, CAL, targets)
    assert stats["elements_sum"].shape == (119,)
    assert stats["elements_count"][1] == 2 and stats["elements_count"][6] == 1
    expected = (1. / 2 + 15.) / 2 + 2 * (3 * 4.5 / 2 + 0.5 * 1.5) / 2
    assert obj.reduce_loss(stats, weights) == pytest.approx(expected)
    totals = []
    for frame in (0, 1):
        part = dict(data, graph_mask=np.arange(3) == frame)
        parts = obj.errors(pred, part, CAL, targets)
        for key, value in obj.counts(part, weights, targets).items():
            np.testing.assert_array_equal(value, parts[key])
        totals.append(parts)
    merged = jax.tree.map(jnp.add, *totals)
    assert obj.reduce_loss(merged, weights) == pytest.approx(expected)
    grad = jax.grad(lambda f: obj.reduce_loss(obj.errors({"forces": f}, data, CAL, targets), weights))
    values = grad(pred["forces"])
    assert np.isfinite(values).all()
    np.testing.assert_array_equal(values[::3], 0.)


def test_teacher_hessian_sampling_projection_and_joint_gradients(data):
    data["energy_hessian_sample_indices"] = np.array([[[1, 2], [0, 1]], [[0, 1], [-1, -1]], [[-1, -1]] * 2])
    data["energy_hessian_probe_vectors"] = np.arange(24.).reshape((2, 4, 3)) / 8.
    data["targets"].update({
        "teacher_energy_hessian": np.eye(12).reshape(4, 3, 4, 3),
        "teacher_energy_hessian_projected": data["energy_hessian_probe_vectors"].copy(),
        "stress": np.zeros((3, 6)),
        "virial": np.zeros((3, 6)),
    })
    sampled = {"name": "hessian_distill", "student_property": "energy_hessian_sampled",
               "teacher_property": "teacher_energy_hessian"}
    projected = dict(sampled, name="projection_distill", student_property="energy_hessian_projected")
    targets, weights = obj.from_config({"task": {"outputs": [sampled, projected, "stress", "virial", "forces"]}})
    assert targets[1].label == "teacher_energy_hessian_projected"
    ref = obj.reference(data, targets[0])
    assert ref[0, 1, 2] == ref[1, 0, 1] == ref[0, 2, 1] == 1.
    cal = SimpleNamespace(shift=0.5, scale=2.)
    counts = obj.counts(data, weights, targets)
    assert {key: int(value) for key, value in counts.items()} == {
        "hessian_distill_count": 15, "projection_distill_count": 18, "forces_count": 9,
        "stress_count": 6, "virial_count": 12,
    }

    def evaluate(k, batch):
        return obj.objective(Quadratic(), k, batch, cal, weights, targets)

    (value, stats), grad = jax.jit(jax.value_and_grad(evaluate, has_aux=True))(1.5, data)
    for key in counts:
        assert stats[key] == counts[key]
    assert stats["hessian_distill_sum"] == pytest.approx(6.5)
    assert value > 0 and grad > 0
    h = 1.e-5
    fd = (evaluate(1.5 + h, data)[0] - evaluate(1.5 - h, data)[0]) / (2 * h)
    np.testing.assert_allclose(grad, fd, rtol=1.e-9)
    _, exact = evaluate(0.5, data)
    assert exact["hessian_distill_sum"] == exact["projection_distill_sum"] == 0.
    # Online teacher JVPs already have the sampled shape, unlike dense offline labels.
    data["targets"]["teacher_energy_hessian"] = ref
    _, compact = evaluate(1.5, data)
    assert compact["hessian_distill_sum"] == stats["hessian_distill_sum"]


def test_dense_teacher_ignores_cross_graph_and_unlabeled_blocks(data):
    target = obj.Target("teacher", "energy_hessian", "teacher_energy_hessian")
    data["targets"][target.label] = np.ones((4, 3, 4, 3))
    data["masks"][target.label] = np.array([True, False, True])
    pred = jnp.zeros((4, 3, 4, 3))
    stats = obj.errors({"energy_hessian": pred}, data, CAL, [target])
    assert stats["teacher_count"] == 36 and stats["teacher_sum"] == 108
    data["masks"][target.label][:] = False
    assert not obj.active(data, {"teacher": 1.}, [target])
    assert obj.reduce_loss(obj.errors({"energy_hessian": pred}, data, CAL, [target]), {"teacher": 1.}) == 0
