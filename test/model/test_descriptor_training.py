"""Exercise each descriptor training preset on one labelled CPU batch."""

import json
import math
from types import SimpleNamespace

import pytest
import torch
from ase import Atoms
from ase.calculators.singlepoint import SinglePointCalculator
from ase.io import write

from benchmarks.descriptor_training import PRESETS, measure


@pytest.mark.parametrize("preset", PRESETS)
def test_cpu_descriptor_preset_updates_weights(preset, tmp_path):
    frames = []
    for r in (1., 1.2):
        atoms = Atoms("OH", positions=[[0., 0., 0.], [r, 0., 0.]])
        atoms.calc = SinglePointCalculator(atoms, energy=-r, forces=[[r, 0., 0.], [-r, 0., 0.]])
        frames.append(atoms)
    args = SimpleNamespace(
        model=preset, seed=846, fixed=True, epochs=1, batch_size=1,
        trajectory=tmp_path / "frames.traj", split=tmp_path / "split.json",
    )
    write(args.trajectory, frames)
    args.split.write_text(json.dumps({"train": [0], "validation": [1]}))
    threads = torch.get_num_threads()
    try:
        with torch.random.fork_rng(devices=[]):
            report = measure(args)
    finally:
        torch.set_num_threads(threads)
    assert report["model"] == preset and report["edges_per_train_epoch"] == 2
    assert report["max_parameter_change"] > 0.
    assert len(report["history"]) == 2
    assert all(math.isfinite(value) for row in report["history"] for value in row.values())
