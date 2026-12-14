"""Replay benchmarks.reference_batch artifacts against padded CPU PaiNN.

From the repository root, run
python -m benchmarks.padded_painn /path/to/reference --output parity.json --compile
to include a Dynamo capture check using the eager backend. This measures
correctness, graph breaks and graph reuse, not compiled kernel speed.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np
import torch
from ase import Atoms
from torch import nn

from curator.data import AseDataReader, AseDataset, collate_atoms_data, micro_pad, properties as p
from curator.layer import GlobalRescaleShift, GradientOutput, PairwiseDistance
from curator.model import NeuralNetworkPotential, Painn
from curator.train import ModelOutput
from curator.train.reduction import loss_fn


PAIR = dict(graphs=3, atoms=64, edges=2560)


def load_reference(root, trajectory):
    metadata = json.loads((root / "reference.json").read_text())
    if hashlib.sha256(trajectory.read_bytes()).hexdigest() != metadata["trajectory_sha256"]:
        raise ValueError("Trajectory differs from the saved reference")
    split = metadata["split"]
    ids = split["train"] + split["validation"]
    dataset = AseDataset(str(trajectory), cutoff=5.0, default_dtype=torch.float64)
    samples = dataset.__getitems__(ids)
    batch = collate_atoms_data(samples)
    with np.load(root / "reference.npz") as ref:
        np.testing.assert_array_equal(ref["ids"], ids)
        for key in ref.files:
            if key == "ids":
                continue
            if key.endswith("_mask"):
                value = torch.isfinite(batch[key.removesuffix("_mask")])
            else:
                value = batch[key]
            np.testing.assert_array_equal(ref[key], value.numpy().reshape(ref[key].shape))

    model = NeuralNetworkPotential(
        Painn(3, 128, 5.0, 20, heads=["energy"]),
        [PairwiseDistance()], [GradientOutput(), GlobalRescaleShift(heads=["energy"])],
    ).double()
    model.load_state_dict(torch.load(root / "painn.pt", map_location="cpu", weights_only=True))
    if model.energy_derivative_scaling_version != metadata["energy_derivative_scaling_version"]:
        raise ValueError("Calibration version differs from reference")
    return model, samples


def evaluate(model, batch):
    model.eval()
    pred = model(batch)
    for key, mask in [(p.energy, "graph_mask"), (p.forces, "node_mask")]:
        if mask in batch and torch.count_nonzero(pred[key][~batch[mask]]):
            raise AssertionError(f"Nonzero dummy output for {key}")
    model.train()
    objectives = [
        ModelOutput("energy", nn.MSELoss(), 1.0, per_atom_loss=True),
        ModelOutput("forces", nn.MSELoss(), 100.0),
    ]
    labels = model.output_modules[-1].unscale(batch)
    losses, counts = loss_fn(objectives, model(batch), labels, "train")
    loss = losses["train_total_loss"]
    grad = torch.autograd.grad(loss, [v for v in model.parameters() if v.requires_grad])
    return dict(
        energy=pred[p.energy].detach(), forces=pred[p.forces].detach(), loss=loss.detach(),
        gradients=torch.cat([g.reshape(-1) for g in grad]), counts=torch.stack(list(counts.values())),
    )


def compare(model, samples, bucket):
    batch = collate_atoms_data(samples)
    padded = micro_pad(batch, buckets=[bucket])
    baseline, actual = evaluate(model, batch), evaluate(model, padded)
    result = {}
    for key, value in baseline.items():
        got = actual[key][:len(value)] if value.ndim else actual[key]
        torch.testing.assert_close(got, value, atol=1e-8, rtol=1e-7)
        result[key] = (got - value).abs().max().item()
    return result


def check_capture(model, samples):
    from torch._dynamo.utils import counters

    # Supply a tensor-only graph. The two batches have identical capacities,
    # but different physical populations and different numbers of edges.
    def inputs(frames):
        batch = micro_pad(collate_atoms_data(frames), buckets=[PAIR])
        return {key: value for key, value in batch.items()
                if torch.is_tensor(value) and key not in batch["targets"]}

    graphs = [inputs(samples[:2]), inputs(samples[:1])]
    model.eval()
    model.input_modules[0].compute_distance_from_R = True
    for batch in graphs:
        batch[p.positions].requires_grad_()
    expected = [model(batch) for batch in graphs]
    counters.clear()
    compiled = torch.compile(model, backend="eager", dynamic=False)
    graphs_per_pass, errors = [], []
    for _ in range(2):
        for batch, baseline in zip(graphs, expected):
            pred = compiled(batch)
            for key in (p.energy, p.forces):
                torch.testing.assert_close(pred[key], baseline[key], atol=1e-8, rtol=1e-7)
            force = -torch.autograd.grad(pred[p.energy].sum(), batch[p.positions])[0]
            torch.testing.assert_close(force, pred[p.forces], atol=1e-8, rtol=1e-7)
            errors.append(float((force - pred[p.forces]).abs().max()))
        graphs_per_pass.append(counters["stats"]["unique_graphs"])
    return dict(
        backend="eager", cumulative_graphs=graphs_per_pass,
        breaks=dict(counters["graph_break"]), max_abs_force_derivative=max(errors),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("--trajectory", type=Path, default=Path("example/LiFePO4.traj"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--compile", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    model, samples = load_reference(args.reference, args.trajectory)
    checks = [compare(model, samples[i:i + 2], PAIR) for i in range(0, len(samples), 2)]
    reader = AseDataReader(5.0, default_dtype=torch.float64)
    solo = reader(Atoms("H", positions=[[0.0, 0.0, 0.0]]))
    solo[p.energy] = torch.tensor([0.25], dtype=torch.float64)
    solo[p.forces] = solo[p.positions].clone()
    slab = reader(Atoms("LiO", positions=[[0, 0, 0], [2, 0, 0]], cell=[4, 4, 0], pbc=[1, 1, 0]))
    report = dict(
        frames=len(samples), pairs=len(checks), torch=torch.__version__,
        max_abs={k: max(c[k] for c in checks) for k in checks[0]},
        isolated=compare(model, [solo], dict(graphs=6, atoms=8, edges=128)),
        isolated_no_edges=compare(model, [solo], dict(graphs=6, atoms=8, edges=0)),
        mixed_missing_label=compare(model, [samples[0], slab, solo], dict(graphs=6, atoms=64, edges=1400)),
    )
    if args.compile:
        report["capture"] = check_capture(model, samples)
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
