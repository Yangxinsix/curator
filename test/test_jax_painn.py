"""Numerical contract for the optional CPU JAX backend."""

import numpy as np
import pytest
from ase import Atoms

jax = pytest.importorskip("jax")
pytest.importorskip("optax")
try:
    from jax import enable_x64
except ImportError:
    from jax.experimental import enable_x64

from curator.backends.jax.data import Frame, collate
from curator.backends.jax.painn import PaiNN
from curator.backends.jax.step import Calibration, make_step, objective, optimizer
from curator.core.batching import Bucket


def _batch(dtype):
    # A partial-periodic molecule with a translated atom, plus an isolated atom.
    frame = Frame.from_atoms(
        Atoms("HHO", positions=[[0, 0, 0], [1, 0, 0], [3.8, .9, -.3]],
              cell=[4.1, 5., 6.], pbc=[True, False, False]),
        cutoff=3.8,
    )
    frame.targets.update(energy=-1.7, forces=np.arange(9).reshape(3, 3) / 9.0)
    frame.targets["forces"][1, 2] = np.nan
    frame.weight = 0.7
    atom = Frame.from_atoms(Atoms("He"), cutoff=3.8)
    atom.targets["energy"] = 0.4
    atom.weight = 2.0
    return collate([frame, atom], [Bucket(4, 7, 24)], dtype)


def compare_torch(batch, rep, model, cal, *, atol=1e-8, rtol=1e-7):
    """Compare every parameter gradient and one nonzero clipped AdamW step."""
    import torch
    from curator.layer import GradientOutput

    params = model.from_torch(rep.state_dict())
    edges = torch.from_numpy(batch["_edge_index"][batch["edge_mask"]]).long()
    shifts = torch.from_numpy(batch["_cell_shift"][batch["edge_mask"]]).to(rep.atom_embedding.weight)
    positions = torch.from_numpy(batch["positions"][batch["node_mask"]])
    images = torch.from_numpy(batch["_image_index"][batch["node_mask"]]).long()
    cell = torch.from_numpy(batch["cell"])[images[edges[:, 0]]]
    dr = positions[edges[:, 1]] - positions[edges[:, 0]] + torch.einsum("ei,eij->ej", shifts, cell)
    dr.requires_grad_()
    n_atoms = torch.from_numpy(batch["n_atoms"][batch["graph_mask"]]).long()
    data = rep({
        "_edge_index": edges, "_edge_difference": dr, "_edge_distance": dr.norm(dim=-1),
        "_image_index": images, "n_atoms": n_atoms, "positions": positions,
        "atomic_numbers": torch.from_numpy(batch["atomic_numbers"][batch["node_mask"]]).long(),
    })
    data = GradientOutput()(data)
    e = data["energy"] * cal.scale + cal.shift * n_atoms.to(positions)
    f = data["forces"] * cal.scale
    ep, fp = cal.physical(jax.jit(model.predict)(params, batch), batch)
    errors = {}

    def check(name, got, expected):
        got = np.asarray(got)
        expected = expected.detach().numpy()
        np.testing.assert_allclose(got, expected, atol=atol, rtol=rtol, err_msg=name)
        errors[name] = float(np.max(np.abs(got - expected)))

    check("energy", ep[:len(e)], e)
    check("forces", fp[:len(f)], f)
    assert not np.any(ep[len(e):]) and not np.any(fp[len(f):])
    weight = torch.from_numpy(batch["weight"][:len(e)])
    em = torch.from_numpy(batch["masks"]["energy"][:len(e)])
    fm = torch.from_numpy(batch["masks"]["forces"][:len(e)])[images]
    de = (e - torch.from_numpy(batch["targets"]["energy"][:len(e)])) / n_atoms / cal.scale
    true_f = torch.from_numpy(batch["targets"]["forces"][:len(f)])
    fm = fm[:, None] & torch.isfinite(true_f)
    df = (f[fm] - true_f[fm]) / cal.scale
    wf = weight[images, None].expand_as(f)[fm]
    loss = (weight * de.square())[em].mean() + 100 * (wf * df.square()).mean()
    loss.backward()
    weights = (1., 100.)
    get_grad = jax.jit(jax.value_and_grad(
        lambda p: objective(model, p, batch, cal, weights)[0]
    ))
    value, grads = get_grad(params)
    check("loss", value, loss)
    for name, parameter in rep.named_parameters():
        check("grad." + name, grads[name], parameter.grad)
    tx = optimizer()
    step = make_step(model, cal, weights, tx)
    result, ema, state, _, totals = step(params, params, tx.init(params), batch, 0.0005, 0)
    if hasattr(jax, "no_tracing"):
        # The warmed shape must accept new optimizer state without retracing.
        with jax.no_tracing():
            step(result, ema, state, batch, 0.0005, 1)
    blank = dict(batch, masks={k: np.zeros_like(v) for k, v in batch["masks"].items()})
    skipped = step(result, ema, state, blank, 0.0005, 1)
    for before, after in zip(jax.tree.leaves((result, ema, state)), jax.tree.leaves(skipped[:3])):
        np.testing.assert_array_equal(before, after)
    assert int(totals["energy_count"]) == int(em.sum())
    assert int(totals["forces_count"]) == int(fm.sum())
    torch.nn.utils.clip_grad_norm_(rep.parameters(), 10.)
    torch.optim.AdamW(rep.parameters(), lr=0.0005, weight_decay=0.).step()
    for name, parameter in rep.named_parameters():
        check("updated." + name, result[name], parameter)
    assert not np.array_equal(params["atom_embedding.weight"], result["atom_embedding.weight"])
    return errors


@pytest.mark.parametrize("dtype", ["float64", "float32"])
def test_painn_force_loss_and_update(dtype):
    import torch
    from curator.model import Painn

    with torch.random.fork_rng(devices=[]), enable_x64(dtype == "float64"):
        torch.manual_seed(3407)
        torch_model = Painn(2, 8, 3.8, num_basis=6).to(dtype=getattr(torch, dtype))
        compare_torch(
            _batch(dtype), torch_model, PaiNN(8, 2, 6, 3.8), Calibration(-0.31, 1.73),
            **({"atol": 1e-5, "rtol": 1e-4} if dtype == "float32" else {}),
        )
