"""Ordinary Lightning validation must count each dataset slot exactly once."""

from types import SimpleNamespace

import pytest
import torch
from torch.utils.data import DistributedSampler, RandomSampler, SequentialSampler, Subset

from curator.data import properties as p
from curator.data.atoms_data import AtomsData
from curator.data.datamodule import AtomsDataModule


def _frames(size):
    return [
        AtomsData({p.n_atoms: torch.tensor([1])}, {p.energy: torch.tensor([float(i)])}, "validation")
        for i in range(size)
    ]


@pytest.mark.parametrize("size,world,workers", [(5, 2, 0), (7, 2, 1), (1, 4, 0), (6, 3, 0), (0, 2, 0)])
def test_plain_validation_marks_padded_slots_without_changing_order(size, world, workers):
    frames = _frames(size)
    dm = AtomsDataModule(batch_size=4, num_workers=workers, pin_memory=False)
    dm._val_dataset = Subset(frames, range(size))
    # Inspect a loader before Trainer.fit, then attach to each rank in turn.
    assert isinstance(dm.val_dataloader().sampler, SequentialSampler)
    seen = []
    for rank in range(world):
        dm.trainer = SimpleNamespace(world_size=world, global_rank=rank)
        loader = dm.val_dataloader()
        assert dm.val_dataloader() is loader
        assert isinstance(loader.sampler, DistributedSampler)
        batches = list(loader)
        order = [i for b in batches for i in b[p.energy].tolist()]
        assert order == list(DistributedSampler(frames, world, rank, shuffle=False))
        seen.extend(i for b in batches for i in b[p.energy][b["graph_mask"]].tolist())
    assert sorted(seen) == list(range(size))
    assert all("graph_mask" not in f for f in frames)


def test_repeated_real_samples_and_training_sampler_are_preserved():
    frames = _frames(2)
    dm = AtomsDataModule(batch_size=4, num_workers=0, pin_memory=False)
    dm._val_dataset = Subset(frames, [0, 0, 1])
    dm._train_dataset = frames
    single = next(iter(dm.val_dataloader()))
    assert "graph_mask" not in single and single[p.energy].tolist() == [0., 0.]
    dm.trainer = SimpleNamespace(world_size=2, global_rank=1)
    batch = next(iter(dm.val_dataloader()))
    assert batch[p.energy].tolist() == [0., 0.]
    assert batch["graph_mask"].tolist() == [True, False]
    # The training sampler remains Lightning's responsibility.
    train = dm.train_dataloader()
    assert isinstance(train.sampler, RandomSampler)
    assert train.dataset is frames
