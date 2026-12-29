"""DPA4C Torch/JAX parity on the same padded, partially periodic graph."""

from dataclasses import asdict
import json

import numpy as np
import pytest
from ase import Atoms

jax = pytest.importorskip("jax")
pytest.importorskip("e3nn_jax")
import jax.numpy as jnp

from curator.backends.jax.data import Frame, collate
from curator.backends.jax.models import enable_x64, model_from_spec
from curator.backends.jax.models.dpa4c import DPA4C, build_dpa4c
from curator.core.batching import Bucket


NANO = dict(channels=8, l_max=2, radial_modes=0, readout_hidden_features=[96] * 3)
SMALL = dict(channels=32, l_max=3, radial_modes=4, readout_hidden_features=[128] * 3)


def _batch(dtype):
    atoms = Atoms(
        "OHHH", positions=[[0., 0., .2], [.95, .2, .1], [3.5, .9, -.5], [.3, .4, 1.2]],
        cell=[[4.1, -.1, .3], [0., 5., 0.], [0., 0., 6.]], pbc=[True, False, False],
    )
    frames = [Frame.from_atoms(atoms, 4.2), Frame.from_atoms(Atoms("O"), 4.2)]
    batch = collate(frames, [Bucket(4, 8, 48)], dtype)
    assert np.any(batch["_cell_shift"]) and not batch["edge_mask"][-1]
    batch["_edge_index"][-1] = [1, 2]  # Inactive edge with two real endpoints.
    return batch


def _reference(torch, rep, batch):
    nodes = batch["node_mask"]
    edges = torch.from_numpy(batch["_edge_index"][batch["edge_mask"]]).long()
    positions = torch.from_numpy(batch["positions"][nodes]).requires_grad_()
    images = torch.from_numpy(batch["_image_index"][nodes]).long()
    center, neighbor = edges.T
    shifts = torch.from_numpy(batch["_cell_shift"][batch["edge_mask"]]).to(positions)
    cells = torch.from_numpy(batch["cell"])[images[center]]
    data = rep({
        "atomic_numbers": torch.from_numpy(batch["atomic_numbers"][nodes]).long(),
        "n_atoms": torch.from_numpy(batch["n_atoms"][batch["graph_mask"]]).long(),
        "_image_index": images,
        "_edge_index": edges,
        "_edge_difference": positions[neighbor] - positions[center] + torch.einsum("ei,eij->ej", shifts, cells),
    })
    forces = -torch.autograd.grad(data["energy"].sum(), positions, create_graph=True)[0]
    loss = (data["energy"]**2).sum() + (forces**2).sum()
    loss.backward()
    return data, forces, loss


@pytest.mark.parametrize("options,dtype", [
    (NANO, "float64"),
    (SMALL, "float64"),
    (SMALL, "float32"),
    (dict(channels=8, radial_basis="gaussian", readout_activation="tanh",
          readout_hidden_features=[12]), "float64"),
    (dict(channels=16, l_max=4, radial_modes=2, n_radial=5,
          readout_hidden_features=[16, 16]), "float64"),
])
def test_torch_energy_forces_and_force_loss_gradients(options, dtype):
    torch = pytest.importorskip("torch")
    from curator.model.dpa4c import DPA4C as TorchDPA4C

    with torch.random.fork_rng(devices=[]), enable_x64(dtype == "float64"):
        torch.manual_seed(181)
        rep = TorchDPA4C(species=["O", "H"], cutoff=3.8, **options).to(getattr(torch, dtype))
        rep.set_calibration(torch.randn(rep.descriptor_dim) * .1, torch.rand(rep.descriptor_dim) + .4)
        with torch.no_grad():
            rep.alignment_1.normal_(std=.1)
            rep.alignment_2.normal_(std=.1)
            rep.atomic_bias.fill_(.2)
        model = build_dpa4c(rep.export_init_kwargs(), [8, 1], 7.)
        state = {"representation." + k: v for k, v in rep.state_dict().items()}
        params = model.from_torch(state, prefix="representation.")
        assert model.species == (1, 8) and model.avg_num_neighbors == 1.
        assert model.descriptor_dim == rep.descriptor_dim
        trainable = {k.removeprefix("readout.") for k, v in model.trainable_mask().items() if v}
        assert trainable == set(dict(rep.named_parameters()))
        batch = _batch(dtype)
        reference, ref_forces, ref_loss = _reference(torch, rep, batch)

        def objective(weights, data):
            energies, forces = model.predict(weights, data)
            return jnp.sum(energies**2) + jnp.sum(forces**2), (energies, forces)

        (loss, (energy, forces)), grads = jax.jit(jax.value_and_grad(objective, has_aux=True))(params, batch)
        atomic = jax.jit(model.atomic_energy)(params, batch, batch["positions"])
        tolerance = 2.e-10 if dtype == "float64" else 4.e-5

        def check(actual, expected, name):
            np.testing.assert_allclose(
                actual, expected.detach().numpy(), atol=tolerance, rtol=tolerance, err_msg=name
            )

        check(energy[:2], reference["energy"], "energy")
        check(forces[:5], ref_forces, "forces")
        check(loss, ref_loss, "loss")
        np.testing.assert_array_equal(energy[2:], 0.)
        np.testing.assert_array_equal(forces[5:], 0.)
        check(atomic[:5], reference["atomic_energy"], "atomic_energy")
        np.testing.assert_array_equal(atomic[5:], 0.)
        for name, weight in rep.named_parameters():
            key = name if name in params else "readout." + name
            check(grads[key], weight.grad, "gradient " + name)
        for name, trainable in model.trainable_mask().items():
            if not trainable:
                np.testing.assert_array_equal(grads[name], 0.)


def test_initialize_shape_roundtrip_and_empty_edges():
    model = build_dpa4c(SMALL, (1, 8), None)
    assert DPA4C(**json.loads(json.dumps(asdict(model)))) == model
    assert model.descriptor_dim == 155
    params = model.initialize(37, jnp.float32)
    assert {k: v.shape for k, v in params.items()} == model.shapes()
    assert set(model.parameter_groups()) == set(params)
    assert set(model.lora_targets()) == {k for k in params if k.endswith(".linear.weight")}
    batch = collate([Frame.from_atoms(Atoms("O"), 6.)], [Bucket(2, 3, 0)], "float32")
    energies, forces = jax.jit(model.predict)(params, batch)
    assert np.isfinite(energies[0]) and energies[1] == 0.
    np.testing.assert_array_equal(forces, 0.)


def test_domain_heads_preserve_frozen_basis_and_calibration():
    model = model_from_spec(dict(name="dpa4c", species=[1, 8], domains=["first", "second"],
                                 representation=SMALL, avg_num_neighbors=1.))
    mask = model.trainable_mask()
    assert set(mask) == set(model.shapes())
    assert mask["readout.domain0.atomic_bias"] and mask["readout.domain1.atomic_bias"]
    assert not any(v for k, v in mask.items() if k.startswith(("coupling_", "calibration_", "bispectrum_")))


@pytest.mark.parametrize("key", [
    "calibration_inv_std", "coupling_123", "bispectrum_index_112", "embeddings.onehot.type_mapper.index_to_Z",
])
def test_reject_incompatible_calibration_or_basis(key):
    model = build_dpa4c(SMALL, (1, 8), None)
    state = {k.removeprefix("readout."): v for k, v in model.initialize(53, jnp.float32).items()}
    state.update(avg_num_neighbors=1., **model._torch_buffers())
    state[key] = np.zeros_like(state[key])
    with pytest.raises(ValueError, match=key):
        model.from_torch(state)


@pytest.mark.parametrize("key,value", [
    ("channels", 3), ("channels", 8.5), ("l_max", 1), ("l_max", 5), ("radial_modes", -1), ("n_radial", 1),
    ("radial_basis", "other"), ("readout_hidden_features", [2, 3]), ("readout_activation", "relu"),
])
def test_invalid_layout(key, value):
    with pytest.raises(ValueError, match=key):
        build_dpa4c({key: value}, (1,), 1.)
