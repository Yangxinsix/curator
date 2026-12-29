"""Differentiate a partitioned graph on CPU with one exchange per hidden state."""

from collections import Counter

import numpy as np
import pytest

jax = pytest.importorskip("jax")
import jax.numpy as jnp

from curator.backends.jax.distributed import exchange_nodes
from curator.backends.jax.lammps.kernel import make_kernel
from curator.backends.jax.models import enable_x64, model_from_spec
from curator.backends.jax.tasks.calibration import Calibration
from test_lammps_kernel import _MODELS


# Two atoms per active partition. The boundary pair occurs twice with different
# periodic images. No partition has a two-hop copy of the remote end atom.
# The third partition owns nothing but has two ghost rows.
_OWNERS = np.array([[0, 1, 2, 2, -1], [2, 3, 1, 1, -1], [1, 2, -1, -1, -1]], np.int32)


def _exchange(events):
    """Simulate three ranks, including the additive reverse exchange."""
    def row_indices():
        return jnp.asarray(_OWNERS)[jax.lax.axis_index("rank")]

    def record(direction, width):
        def callback(rank):
            events.append((int(rank), direction, width))

        jax.debug.callback(callback, jax.lax.axis_index("rank"))

    @jax.custom_vjp
    def exchange(x):
        indices = row_indices()
        owners = jax.lax.all_gather(x[:2], "rank", tiled=True)
        return jnp.where(indices[:, None] >= 0, owners[indices], 0.)

    def forward(x):
        record("forward", x.shape[1])
        return exchange(x), None

    def reverse(_, gradient):
        record("reverse", gradient.shape[1])
        indices = row_indices()
        contributions = jnp.where(indices[:, None] >= 0, gradient, 0.)
        owners = jnp.zeros((6, gradient.shape[1]), gradient.dtype).at[indices].add(contributions)
        summed = jax.lax.psum(owners, "rank").reshape(3, 2, -1)
        return (jnp.zeros_like(gradient).at[:2].set(summed[jax.lax.axis_index("rank")]),)

    exchange.defvjp(forward, reverse)
    return exchange


@pytest.mark.parametrize("name", _MODELS)
def test_partitioned_messages_match_serial_energy_and_edge_derivatives(name):
    if name in {"mace", "nequip", "nep", "allegro", "dpa4c"}:
        pytest.importorskip("e3nn_jax")
    options = dict(_MODELS[name], cutoff=2.4)
    if "num_interactions" in options:
        options["num_interactions"] = 3
    if name == "esen":
        options["lmax"] = 2
    if name == "nequip":
        options["num_features"] = (3, 2)
    spec = dict(name=name, representation=options, domains=["default"], species=[1, 8], avg_num_neighbors=2.)
    cal = Calibration(shift=-.4, scale=2.3, atomic_energies=np.arange(119) * .17)
    z = np.array([1, 8, 1, 8], np.int32)
    local_z = np.where(_OWNERS >= 0, z[_OWNERS], 0)
    edges = np.full((3, 5, 2), -100, np.int32)
    edges[0, :4] = [[0, 1], [1, 0], [1, 2], [1, 3]]
    edges[1, :4] = [[1, 0], [0, 1], [0, 2], [0, 3]]
    ab, bc, cd = np.array([[1.03, .42, -.12], [.87, -.14, .41], [1.29, .18, .12]])
    image = bc - [2.2, .12, .03]
    dr = np.full((3, 5, 3), np.nan)
    dr[0, :4] = [ab, -ab, bc, image]
    dr[1, :4] = [-cd, cd, -bc, -image]
    owned = np.array([2, 2, 0], np.int32)
    counts = np.array([4, 4, 0], np.int32)
    full_edges = np.concatenate([_OWNERS[r, edges[r, :4]] for r in (0, 1)])
    full_dr = dr[:2, :4].reshape(8, 3)
    events = []
    with jax.default_device(jax.devices("cpu")[0]), enable_x64(True):
        model = model_from_spec(spec)
        params = model.initialize(3407, np.float64)
        serial = make_kernel(model, cal)
        expected = serial(params, z, full_edges, full_dr, np.int32(len(z)), np.int32(len(full_dr)))
        kernel = make_kernel(model, cal, exchange=_exchange(events))
        simulate = jax.vmap(kernel, in_axes=(None, 0, 0, 0, 0, 0), axis_name="rank")
        atomic, pair = jax.device_get(simulate(params, local_z, edges, dr, owned, counts))
        energy, gradient = jax.device_get(expected)
        jax.effects_barrier()

    np.testing.assert_allclose(atomic[:2, :2].ravel(), energy, rtol=1e-10, atol=1e-10, equal_nan=False)
    np.testing.assert_array_equal(atomic[:, 2:], 0)
    np.testing.assert_array_equal(atomic[2], 0)
    np.testing.assert_array_equal(pair[:, 4:], 0)
    np.testing.assert_array_equal(pair[2], 0)
    # Aggregate on global owners, including all periodic copies. Force and
    # virial must agree directly, regardless of the model's message direction.
    def forces(g):
        result = np.zeros((len(z), 3))
        np.add.at(result, full_edges[:, 0], g)
        np.add.at(result, full_edges[:, 1], -g)
        return result

    actual = pair[:2, :4].reshape(8, 3)
    np.testing.assert_allclose(forces(actual), forces(gradient), rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(-full_dr.T @ actual, -full_dr.T @ gradient, rtol=1e-10, atol=1e-10)
    if name == "mace":
        # MACE receives at the second endpoint in its serial edge list.
        gradient = -gradient[[1, 0, 6, 7, 5, 4, 2, 3]]
    np.testing.assert_allclose(actual, gradient, rtol=1e-10, atol=1e-10, equal_nan=False)

    layers = 2 if name in ("painn", "mace", "nequip", "esen") else 0
    for rank in range(3):
        forward = [width for r, direction, width in events if rank == r and direction == "forward"]
        reverse = [width for r, direction, width in events if rank == r and direction == "reverse"]
        assert len(forward) == layers and Counter(forward) == Counter(reverse)


def test_exchange_flattens_only_feature_axes_and_preserves_none_leaves():
    with jax.default_device(jax.devices("cpu")[0]), enable_x64(True):
        features = (jnp.arange(3, dtype=jnp.float32), None,
                    {1: jnp.arange(24, dtype=jnp.float64).reshape(3, 2, 4)})
        assert exchange_nodes({}, features) is features

        def permute(rows):
            assert rows.shape == (3, 9)
            return rows[::-1]

        scalar, absent, tensors = exchange_nodes({"_exchange_nodes": permute}, features)
        assert absent is None
        assert scalar.dtype == features[0].dtype and tensors[1].dtype == features[2][1].dtype
        np.testing.assert_array_equal(scalar, features[0][::-1])
        np.testing.assert_array_equal(tensors[1], features[2][1][::-1])
        with pytest.raises(ValueError, match="leading node"):
            exchange_nodes({"_exchange_nodes": permute}, (scalar, scalar[:1]))
        with pytest.raises(ValueError, match="shape and dtype"):
            exchange_nodes({"_exchange_nodes": lambda x: x[:, :1]}, features)


def test_empty_partition_still_runs_both_directions_with_no_ghosts():
    from curator.backends.jax.models.painn import PaiNN

    events = []

    @jax.custom_vjp
    def exchange(x):
        return x

    def forward(x):
        jax.debug.callback(lambda: events.append("forward"))
        return x, None

    def reverse(_, gradient):
        jax.debug.callback(lambda: events.append("reverse"))
        return (gradient,)

    exchange.defvjp(forward, reverse)
    with jax.default_device(jax.devices("cpu")[0]):
        model = PaiNN(**_MODELS["painn"])
        apply = make_kernel(model, Calibration(shift=1.), exchange=exchange)
        params = model.initialize(30, np.float32)

        def empty(n, m):
            return apply(params, np.zeros(n, np.int32), np.zeros((m, 2), np.int32),
                         np.zeros((m, 3), np.float32), np.int32(0), np.int32(0))

        atomic, gradient = jax.device_get(empty(1, 1))
        jax.effects_barrier()
        np.testing.assert_array_equal(atomic, 0)
        np.testing.assert_array_equal(gradient, 0)
        assert sorted(events) == ["forward", "reverse"]
        for n, m in [(0, 1), (1, 0)]:
            with pytest.raises(ValueError, match="Pad empty partitions"):
                empty(n, m)
