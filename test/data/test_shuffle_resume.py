"""Ordinary shuffled DataLoaders, including multiple unequal domains."""

from types import SimpleNamespace

from ase import Atoms
from ase.calculators.singlepoint import SinglePointCalculator
from ase.io import write
import pytest
import pytorch_lightning as pl
import torch

from curator.data.datamodule import build_datamodule


def _data(path, multi):
    sources = str(path)
    if multi:
        sources = {"main": str(path), "replay": dict(datapath=str(path), num_train=4)}
    return build_datamodule(datapath=sources, batch_size=2, num_train=10, num_val=2,
                            cutoff=2., train_val_split="sequential", shuffle=True, num_workers=0)


@pytest.fixture
def path(tmp_path):
    frames = []
    for i in range(12):
        atoms = Atoms("H2", positions=[[0, 0, 0], [0, 0, .7 + .04 * i]])
        atoms.calc = SinglePointCalculator(atoms, energy=float(i))
        frames.append(atoms)
    target = tmp_path / "frames.traj"
    write(target, frames)
    return target


def test_uninterrupted_order_matches_torch_and_distributed_loader_is_unchanged(path):
    dm = _data(path, False)
    dm.setup()
    dm.trainer = SimpleNamespace(world_size=2)
    stock = dm.train_dataloader()
    assert type(stock) is torch.utils.data.DataLoader
    assert isinstance(stock.sampler, torch.utils.data.RandomSampler)
    single = _data(path, False)
    single.setup()
    single.trainer = SimpleNamespace(
        world_size=1, fit_loop=SimpleNamespace(epoch_loop=SimpleNamespace(batch_progress=None))
    )

    def order(loader):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(3407)
            result = [batch["meta"] for _ in range(2) for batch in loader]
            return result, torch.rand(()).item()

    assert order(single.train_dataloader()) == order(stock)


@pytest.mark.parametrize("multi,save_on_epoch_end", [(False, True), (True, True), (True, False)])
def test_resume_keeps_each_shuffle_and_short_domain_cycle(tmp_path, path, multi, save_on_epoch_end):
    class Probe(pl.LightningModule):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.tensor(0.5))
            self.seen = []

        def training_step(self, batch, batch_idx):
            parts = list(batch.values()) if multi else [batch]
            self.seen.append(([p["meta"] for p in parts], torch.rand(()).item()))
            return (self.weight - sum(p["energy"].mean() for p in parts)).square()

        def validation_step(self, batch, batch_idx, dataloader_idx=0):
            return batch["energy"].mean()

        def configure_optimizers(self):
            return torch.optim.Adam(self.parameters(), lr=.01)

    def fit(checkpoint=None):
        torch.manual_seed(3407)
        callbacks = [
            pl.callbacks.ModelCheckpoint(
                dirpath=tmp_path, every_n_train_steps=1, save_top_k=-1,
                filename="step-{step}", auto_insert_metric_name=False,
            ),
            pl.callbacks.ModelCheckpoint(
                dirpath=tmp_path, every_n_epochs=1, save_top_k=-1, save_on_train_epoch_end=save_on_epoch_end,
                filename="epoch-{epoch}", auto_insert_metric_name=False,
            ),
        ]
        trainer = pl.Trainer(
            default_root_dir=tmp_path, accelerator="cpu", devices=1, max_epochs=2,
            enable_progress_bar=False, enable_model_summary=False, logger=False, num_sanity_val_steps=1,
            enable_checkpointing=checkpoint is None, callbacks=callbacks if checkpoint is None else [],
        )
        model = Probe()
        trainer.fit(model, datamodule=_data(path, multi), ckpt_path=checkpoint)
        return model

    full = fit()
    assert len(full.seen) == 10
    # Restart at exhaustion of the short domain, inside its next pass and
    # between epochs. All three checkpoints use the same full training run.
    for label, consumed in (("step-2", 2), ("step-3", 3), ("epoch-0", 5)):
        resumed = fit(tmp_path / f"{label}.ckpt")
        assert resumed.seen == full.seen[consumed:]
        assert torch.equal(resumed.weight, full.weight)
