"""Replay a calibrated quickstart checkpoint in FP64 on Torch and JAX CPUs."""
import argparse
import hashlib
import json
from pathlib import Path

import jax
import numpy as np

from curator.backends.jax.data import collate, read_frames
from curator.backends.jax.models.painn import PaiNN
from curator.backends.jax.train.step import Calibration, make_step, objective, optimizer
from curator.core.batching import Bucket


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


def replay(root, trajectory):
    """Check every saved graph and compare the first optimizer step."""
    import torch
    from curator.model import Painn

    metadata = json.loads((root / "reference.json").read_text())
    if hashlib.sha256(trajectory.read_bytes()).hexdigest() != metadata["trajectory_sha256"]:
        raise ValueError("Reference trajectory fingerprint does not match")
    if metadata["energy_derivative_scaling_version"] != 1:
        raise ValueError("Expected calibrated v1 PaiNN weights")
    split = metadata["split"]
    frames, selected = read_frames(str(trajectory), 5., None, split_options={"split_file": root / "split.json"})
    if any(selected[name] != split.get(name, []) for name in selected):
        raise ValueError("Split IDs differ from the saved reference")
    samples = frames["train"] + frames["validation"]
    with np.load(root / "reference.npz") as reference:
        ids = split["train"] + split["validation"]
        np.testing.assert_array_equal(reference["ids"], ids)
        bucket = Bucket(len(ids) + 1, len(reference["positions"]) + 1, len(reference["_edge_index"]))
        batch = collate(samples, [bucket], "float64")
        for key in ("_edge_index", "_cell_shift", "positions", "atomic_numbers", "_image_index", "n_atoms", "cell",
                    "pbc", "_n_pairs"):
            np.testing.assert_array_equal(batch[key][:len(reference[key])], reference[key])
        for key in ("energy", "forces"):
            np.testing.assert_array_equal(batch["targets"][key][:len(reference[key])], reference[key])
    batch = collate(frames["train"][:2], [Bucket(3, 64, 2560)], "float64")
    state = torch.load(root / "painn.pt", weights_only=True, map_location="cpu")
    rep = Painn(3, 128, 5., 20).double()
    rep.load_state_dict({key.removeprefix("representation."): value for key, value in state.items()
                         if key.startswith("representation.")})
    return compare_torch(batch, rep, PaiNN(), Calibration.from_torch(state))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("--trajectory", type=Path, default=Path("example/LiFePO4.traj"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    jax.config.update("jax_platforms", "cpu")
    jax.config.update("jax_enable_x64", True)
    errors = replay(args.reference, args.trajectory)
    args.output.write_text(json.dumps(errors, indent=2) + "\n")
    for prefix in ("energy", "forces", "loss", "grad.", "updated."):
        print(prefix, max(v for k, v in errors.items() if k.startswith(prefix)))
