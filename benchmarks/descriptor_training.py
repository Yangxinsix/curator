"""CPU descriptor training on a replayable ASE split with real optimizer updates."""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from ase.data import chemical_symbols
from hydra import compose, initialize_config_module
from hydra.utils import instantiate

from curator.core.artifacts import git_revision
from curator.data import AseDataset, NativeNeighborList, collate_atoms_data
from curator.data import properties as p
from curator.layer import GradientOutput, PairwiseDistance

PRESETS = ("mtp", "nep", "ace", "cace", "dpa4c", "dpa4c_small")


def _representation(preset, species, avg_num_neighbors):
    # Use the same representation as curator-train. Keep the fixed graph
    # cutoff for all comparisons, including the 6 Å DPA4C presets.
    with initialize_config_module(config_module="curator.configs", version_base=None):
        config = compose(config_name="train", overrides=[f"model/representation={preset}", "data.cutoff=5.0"])
    config.data.species = species
    config.data.avg_num_neighbors = avg_num_neighbors
    return instantiate(config.model.representation, _convert_="all")


def measure(args):
    start = perf_counter()
    torch.manual_seed(args.seed)
    torch.set_num_threads(1)
    split = json.loads(args.split.read_text())
    dataset = AseDataset(str(args.trajectory), compute_neighbor_list=False,
                         default_dtype=torch.float64, return_atoms_data=False)
    graph = NativeNeighborList(cutoff=5., num_threads=1)
    stages = defaultdict(list)

    def prepare(ids):
        begin = perf_counter()
        frames = [dataset[i] for i in ids]
        read = perf_counter()
        for frame in frames:
            if p.energy not in frame or p.forces not in frame:
                raise ValueError("benchmark requires energy and force labels on every frame")
            graph(frame)
        built = perf_counter()
        batch = collate_atoms_data(frames)
        batch = {k: (v.float() if v.is_floating_point() else v)
                 for k, v in batch.items() if torch.is_tensor(v)}
        stages["read"].append(read - begin)
        stages["graph"].append(built - read)
        stages["collate"].append(perf_counter() - built)
        return batch

    def chunks(key):
        ids = split[key]
        return [ids[i:i+args.batch_size] for i in range(0, len(ids), args.batch_size)]

    train_ids = chunks("train")
    batches = [prepare(ids) for ids in train_ids]
    validation = [prepare(ids) for ids in chunks("validation")]
    if not batches or not validation:
        raise ValueError("expected nonempty train and validation splits")
    if set(split["train"]).intersection(split["validation"]):
        raise ValueError("evaluation split overlaps training data")
    for batch in batches + validation:
        if not all(torch.isfinite(batch[k]).all() for k in (p.energy, p.forces)):
            raise ValueError("benchmark expects complete finite reference data")

    force_rms = torch.cat([b[p.forces] for b in batches]).square().mean().sqrt()
    mean = torch.cat([b[p.energy] / b[p.n_atoms] for b in batches]).mean()
    if force_rms.item() == 0.:
        raise ValueError("force RMS normalization requires nonzero training labels")
    n_edges = sum(len(b[p.edge_idx]) for b in batches)
    n_atoms = sum(len(b[p.Z]) for b in batches)
    numbers = sorted(set(torch.cat([b[p.Z] for b in batches]).tolist()))
    species = [chemical_symbols[z] for z in numbers]
    model = _representation(args.model, species, n_edges / n_atoms)
    distance, gradients = PairwiseDistance(), GradientOutput()
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=0.)
    initial = [param.detach().clone() for param in model.parameters()]
    setup = perf_counter() - start

    def predict(batch):
        inputs = {k: v for k, v in batch.items() if k not in (p.forces, p.energy)}
        # Avoid accumulating leaf gradients into the cached input batch.
        inputs[p.edge_diff] = inputs[p.edge_diff].detach()
        return model(distance(inputs))

    def train_step(index, ids):
        begin = perf_counter()
        batch = batches[index] if args.fixed else prepare(ids)
        optimizer.zero_grad(set_to_none=True)
        ready = perf_counter()
        output = predict(batch)
        forward = perf_counter()
        output = gradients(output)
        force = perf_counter()
        counts = batch[p.n_atoms]
        target = (batch[p.energy] - mean * counts) / force_rms
        energy_mse = ((output[p.energy] - target) / counts).square().mean()
        force_mse = (output[p.forces] - batch[p.forces] / force_rms).square().mean()
        loss = energy_mse + 100. * force_mse
        loss.backward()
        backward = perf_counter()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 10., error_if_nonfinite=True)
        optimizer.step()
        done = perf_counter()
        for key, elapsed in (("step", done - begin), ("energy", forward - ready),
                             ("forces", force - forward), ("loss_backward", backward - force),
                             ("clip_optimizer", done - backward)):
            stages[key].append(elapsed)
        return loss.detach()

    history = []
    for epoch in range(args.epochs + 1):
        if epoch == 1:
            stages.clear()
        start = perf_counter()
        gradients.train()
        model.train()
        losses = [train_step(i, ids) for i, ids in enumerate(train_ids)]
        trained = perf_counter()
        model.eval()
        gradients.eval()
        energy_errors, force_errors = [], []
        for batch in validation:
            output = gradients(predict(batch))
            energy_delta = (output[p.energy].detach() * force_rms - batch[p.energy]) / batch[p.n_atoms]
            energy_errors.append((energy_delta + mean).abs())
            force_errors.append((output[p.forces].detach() * force_rms - batch[p.forces]).abs())
        end = perf_counter()
        stages["training_epoch"].append(trained - start)
        stages["validation"].append(end - trained)
        stages["epoch"].append(end - start)
        history.append({
            "epoch": epoch, "train_loss": torch.stack(losses).mean().item(),
            "val_energy_mae_eV_per_atom": torch.cat(energy_errors).mean().item(),
            "val_force_mae_eV_per_A": torch.cat(force_errors).mean().item(),
        })
        if epoch == 0:
            first = end - start
    delta = max((now.detach() - before).abs().max().item()
                for now, before in zip(model.parameters(), initial))
    if not delta:
        raise RuntimeError("no parameter update")
    ms = {k: round(float(np.median(v)) * 1000., 5) for k, v in stages.items()}
    return {
        "revision": git_revision(), "model": args.model, "device": "cpu", "precision": "float32", "backend": "reference",
        "torch": str(torch.__version__), "seed": args.seed, "epochs_after_warmup": args.epochs,
        "fixed_graph": args.fixed, "batch_size": args.batch_size, "learning_rate": 5e-4,
        "split": split, "cutoff": 5., "atoms_per_train_epoch": n_atoms, "edges_per_train_epoch": n_edges,
        "train_mean_energy_per_atom": mean.item(), "train_force_rms": force_rms.item(),
        "energy_derivative_scaling_version": 1, "loss_weights": {"energy_per_atom": 1., "forces": 100.},
        "trajectory_sha256": hashlib.sha256(args.trajectory.read_bytes()).hexdigest(),
        "setup_ms": setup * 1000., "warmup_epoch_ms": first * 1000.,
        "median_ms": ms, "p95_step_ms": float(np.percentile(stages["step"], 95)) * 1000.,
        "training_atoms_per_s": n_atoms * 1000. / ms["training_epoch"],
        "training_edges_per_s": n_edges * 1000. / ms["training_epoch"],
        "max_parameter_change": delta, "history": history,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=PRESETS)
    parser.add_argument("--trajectory", type=Path, default=Path("example/LiFePO4.traj"))
    parser.add_argument("--split", type=Path, default=Path("benchmarks/lifepo4_split.json"))
    parser.add_argument("--fixed", action="store_true", help="reuse collated training batches")
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=5, help="measured epochs after one warmup")
    parser.add_argument("--seed", type=int, default=3407)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.epochs <= 0 or args.batch_size <= 0:
        parser.error("epochs and batch size must be positive")
    args.output.write_text(json.dumps(measure(args), indent=2, allow_nan=False) + "\n")
