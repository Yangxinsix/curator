"""Parity of local descriptor energies, forces and mixed gradients on CPU."""

import numpy as np
import pytest
from ase import Atoms

jax = pytest.importorskip("jax")
pytest.importorskip("e3nn_jax")
try:
    from jax import enable_x64
except ImportError:
    from jax.experimental import enable_x64

import jax.numpy as jnp
import torch

from curator.backends.jax.data import Frame, collate
from curator.backends.jax.models.mtp import build_mtp
from curator.backends.jax.models.nep import build_nep
from curator.core.batching import Bucket
from curator.model import MTP, NEP


def _batch(dtype):
    molecule = Atoms(
        "OHH", positions=[[0., 0., 0.], [1., .25, 0.], [3.5, .8, -.5]],
        cell=[[4.1, -.1, .3], [0., 5., 0.], [0., 0., 6.]], pbc=[True, False, False],
    )
    frames = [Frame.from_atoms(molecule, 4.2), Frame.from_atoms(Atoms("O"), 4.2)]
    batch = collate(frames, [Bucket(4, 8, 32)], dtype)
    assert batch["edge_mask"].sum() < 30 and np.any(batch["_cell_shift"])
    # A masked edge can connect real atoms. It must not affect either derivative.
    batch["_edge_index"][-1] = [1, 2]
    return batch


def _torch_prediction(rep, batch):
    real, atoms = batch["edge_mask"], batch["node_mask"]
    positions = torch.from_numpy(batch["positions"][atoms]).requires_grad_()
    center, neighbor = torch.from_numpy(batch["_edge_index"][real]).long().T
    shifts = torch.from_numpy(batch["_cell_shift"][real]).to(positions)
    images = torch.from_numpy(batch["_image_index"][atoms]).long()
    cells = torch.from_numpy(batch["cell"])[images[center]]
    data = rep({
        "atomic_numbers": torch.from_numpy(batch["atomic_numbers"][atoms]).long(),
        "n_atoms": torch.from_numpy(batch["n_atoms"][batch["graph_mask"]]).long(),
        "_image_index": images,
        "_edge_index": torch.stack((center, neighbor), dim=1),
        "_edge_difference": positions[neighbor] - positions[center] + torch.einsum("ei,eij->ej", shifts, cells),
    })
    forces = -torch.autograd.grad(data["energy"].sum(), positions, create_graph=True)[0]
    return data["atomic_energy"], data["energy"], forces


@pytest.mark.parametrize("rep_cls,builder,options,dtype", [
    (MTP, build_mtp, {}, "float64"),
    (MTP, build_mtp, dict(radial_basis="sine", cutoff_power=4., max_correlation=2), "float32"),
    (MTP, build_mtp, dict(radial_basis="gaussian", cutoff_fn="cosine", max_rank=0), "float64"),
    (NEP, build_nep, dict(n_max_radial=2, n_max_angular=1, basis_size_radial=3,
                         angular_cutoff=4.2, include_q_1111=True), "float64"),
    (NEP, build_nep, dict(typewise_network=True, l_max=1, include_q_222=False), "float32"),
])
def test_torch_descriptor_parity_and_update(rep_cls, builder, options, dtype):
    with torch.random.fork_rng(devices=[]), enable_x64(dtype == "float64"):
        torch.manual_seed(193)
        rep = rep_cls(species=["O", "H"], cutoff=3.8, avg_num_neighbors=3., **options)
        rep = rep.to(getattr(torch, dtype))
        with torch.no_grad():
            rep.atomic_bias.fill_(0.21)
        model = builder(rep.export_init_kwargs(), [8, 1], 3.)
        params = model.from_torch(rep.state_dict())
        assert model.descriptor_dim == rep.descriptor_dim
        assert model.species == (1, 8)
        assert all(k.startswith("readout.") and params[k].ndim == 2 for k in model.lora_targets())

        batch = _batch(dtype)
        atomic, e, f = _torch_prediction(rep, batch)
        ref_loss = (e**2).sum() + (f**2).sum()
        ref_loss.backward()

        def objective(weights, data):
            energies, forces = model.predict(weights, data)
            return jnp.sum(energies**2) + jnp.sum(forces**2), (energies, forces)

        (loss, (energy, forces)), grads = jax.jit(jax.value_and_grad(objective, has_aux=True))(params, batch)
        atol = 3e-10 if dtype == "float64" else 3e-5

        def check(actual, expected, name):
            np.testing.assert_allclose(
                np.asarray(actual), expected.detach().numpy(), atol=atol, rtol=atol, err_msg=name
            )

        per_atom = jax.jit(model.atomic_energy)(params, batch, batch["positions"])
        check(per_atom[:len(atomic)], atomic, "atomic_energy")
        check(energy[:len(e)], e, "energy")
        check(forces[:len(f)], f, "forces")
        check(loss, ref_loss, "loss")
        assert not np.any(energy[len(e):])
        assert not np.any(forces[len(f):])
        assert not np.any(per_atom[len(atomic):])

        lr = 0.003
        updated = jax.tree.map(lambda p, g: p - lr * g, params, grads)
        torch.optim.SGD(rep.parameters(), lr=lr).step()
        for name, parameter in rep.named_parameters():
            key = name if name in params else "readout." + name
            check(grads[key], parameter.grad, "grad." + name)
            check(updated[key], parameter, "updated." + name)
            assert not np.array_equal(updated[key], params[key]), name


@pytest.mark.parametrize("builder", [build_mtp, build_nep])
def test_initialized_descriptor_empty_graph_and_padding(builder):
    model = builder({"avg_num_neighbors": "auto"}, [8], 4.)
    params = model.initialize(11, jnp.float32)
    assert {k: v.shape for k, v in params.items()} == model.shapes()
    params["readout.atomic_bias"] += 0.3
    batch = collate([Frame.from_atoms(Atoms("O"), 5.)], [Bucket(3, 4, 0)], "float32")
    energies, forces = jax.jit(model.predict)(params, batch)
    np.testing.assert_allclose(energies, [0.3, 0., 0.])
    np.testing.assert_array_equal(forces, 0.)


@pytest.mark.parametrize("builder", [build_mtp, build_nep])
def test_descriptor_validates_species_and_cutoffs(builder):
    with pytest.raises(ValueError, match="species"):
        builder({}, [8, 8], 4.)
    with pytest.raises(ValueError, match="cutoff"):
        builder({"cutoff": -1}, [8], 4.)
    with pytest.raises(ValueError, match="inference_backend"):
        builder({"inference_backend": "native"}, [8], 4.)
    with pytest.raises(ValueError, match="avg_num_neighbors"):
        builder({}, [8], 0.)
