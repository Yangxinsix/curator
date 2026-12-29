"""Changing only the static capacities must preserve a complete energy/force update."""

import numpy as np
import pytest
from ase import Atoms

jax = pytest.importorskip("jax")
pytest.importorskip("optax")

from curator.backends.jax.data import Frame, collate
from curator.backends.jax.models import enable_x64, model_from_spec
from curator.backends.jax.tasks.calibration import Calibration
from curator.backends.jax.tasks.objectives import active, errors, reduce_loss
from curator.backends.jax.train.optim import advance, optimizer
from curator.core.batching import Bucket


_MODELS = {
    "painn": dict(num_features=4, num_basis=3, num_interactions=1),
    "mace": dict(num_features=3, num_basis=3, num_interactions=1, lmax=1, correlation=2, radial_MLP=[4]),
    "nequip": dict(num_features=3, num_basis=3, num_interactions=2, lmax=1, radial_mlp_width=4),
    "mtp": dict(n_max=2, max_rank=1, max_correlation=2),
    "nep": dict(n_max_radial=1, n_max_angular=1, basis_size_radial=2, basis_size_angular=2,
                l_max=2, num_neurons=4),
    "allegro": dict(num_features=3, num_basis=3, num_interactions=1, lmax=1, radial_mlp_width=4,
                    feature_dim=4),
    "esen": dict(feature_dim=4, num_basis=3, num_interactions=1, lmax=1),
    "qeq": dict(num_features=4, num_basis=3, num_interactions=1, qeq_reciprocal_shell=1),
}


def _batches(cutoff, dtype="float64"):
    # A periodic triplet with an image shift, one missing component and an
    # isolated atom with no force label. QEq also sees a nonzero total charge.
    molecule = Frame.from_atoms(
        Atoms("HHO", positions=[[0, 0, 0], [.8, 0, 0], [3.5, .7, .4]],
              cell=[4., 5., 6.], pbc=True, info={"total_charge": 1.}),
        cutoff,
    )
    molecule.targets.update(energy=-1.7, forces=np.arange(9).reshape(3, 3) / 9.)
    molecule.targets["forces"][1, 2] = np.nan
    isolated = Frame.from_atoms(Atoms("O"), cutoff)
    isolated.targets["energy"] = .4
    frames = [molecule, isolated]
    compact = collate(frames, [Bucket(3, 5, len(molecule.edges))], dtype)
    padded = collate(frames, [Bucket(5, 9, 14)], dtype)
    # Keep dummy self-edges and also duplicate one real edge under a false
    # mask. An implementation ignoring edge_mask would count it twice.
    padded["_edge_index"][-1] = padded["_edge_index"][0]
    padded["_cell_shift"][-1] = padded["_cell_shift"][0]
    return compact, padded


def _zero_edges(cutoff):
    hydrogen = Frame.from_atoms(Atoms("H"), cutoff)
    hydrogen.targets["forces"] = np.array([[.1, np.nan, -.1]])
    oxygen = Frame.from_atoms(Atoms("O"), cutoff)
    oxygen.targets["energy"] = .4
    return [collate([hydrogen, oxygen], [bucket], "float64")
            for bucket in (Bucket(3, 3, 0), Bucket(5, 7, 4))]


@pytest.mark.parametrize("name", _MODELS)
@pytest.mark.parametrize("isolated", [False, True])
def test_bucket_model_parity(name, isolated):
    if name in {"mace", "nequip", "nep", "allegro"}:
        pytest.importorskip("e3nn_jax")

    with enable_x64(True), jax.default_device(jax.devices("cpu")[0]):
        model = model_from_spec(dict(name=name, representation=dict(cutoff=1.8, **_MODELS[name]),
                                     domains=["default"], species=[1, 8], avg_num_neighbors=1.5))
        params = model.initialize(3407, np.float64)
        calibration = Calibration(shift=-.2, scale=1.3)
        weights = {"energy": 1., "forces": 2.}
        tx = optimizer()

        def loss(p, batch):
            energy, forces = model.predict(p, batch)
            totals = errors((energy, forces), batch, calibration)
            return reduce_loss(totals, weights), (energy, forces, totals)

        @jax.jit
        def step(p, batch):
            (value, aux), grads = jax.value_and_grad(loss, has_aux=True)(p, batch)
            updated, _, _ = advance(tx, p, p, tx.init(p), grads, .001, 0, active(batch, weights),
                                    clip=None, decay=None, use_num_updates=False)
            return value, aux, grads, updated

        results = []
        for batch in (_zero_edges if isolated else _batches)(model.cutoff):
            value, (energy, forces, totals), grads, updated = jax.device_get(step(params, batch))
            assert totals["energy_count"] == (1 if isolated else 2)
            assert totals["forces_count"] == (2 if isolated else 8)
            np.testing.assert_array_equal(energy[~batch["graph_mask"]], 0.)
            np.testing.assert_array_equal(forces[~batch["node_mask"]], 0.)
            if isolated:
                np.testing.assert_array_equal(forces, 0.)
            else:
                assert np.linalg.norm(forces) > 0.
                assert any(not np.array_equal(updated[k], params[k]) for k in params)
            results.append({
                "energy": energy[batch["graph_mask"]], "forces": forces[batch["node_mask"]], "loss": value,
                **{"grad." + k: grads[k] for k in params},
                **{"updated." + k: updated[k] for k in params},
            })

        compact, padded = results
        for key in compact:
            assert np.isfinite(compact[key]).all(), key
            np.testing.assert_allclose(padded[key], compact[key], rtol=1e-10, atol=1e-11,
                                       equal_nan=False, err_msg=key)


@pytest.mark.parametrize("name,options", [
    *_MODELS.items(), ("dpa4c", dict(channels=8, l_max=2, radial_modes=0, readout_hidden_features=[8])),
])
def test_mixed_projection(name, options):
    """Each family should actually lower a learned projection in BF16."""
    if name in {"mace", "nequip", "nep", "allegro", "dpa4c"}:
        pytest.importorskip("e3nn_jax")
    from curator.backends.jax.train.precision import Projection

    with enable_x64(False), jax.default_device(jax.devices("cpu")[0]):
        model = model_from_spec(dict(name=name, representation=dict(cutoff=1.8, **options),
                                     domains=["default"], species=[1, 8], avg_num_neighbors=1.5))
        params = model.initialize(3407, np.float32)
        compact, _ = _batches(model.cutoff, dtype="float32")
        graph = dict(compact, _projection=Projection("bfloat16"))
        ir = jax.jit(model.predict).lower(params, graph).as_text()
        assert any("dot_general" in line and "xbf16>" in line and "xf32>" in line for line in ir.splitlines())
