"""Portable splits, training-only statistics and immutable Native topology."""
import json

import numpy as np
import pytest
import torch
from ase import Atoms
from ase.calculators.singlepoint import SinglePointCalculator
from ase.io import write

from curator.core.splits import resolve_split
from curator.core.statistics import TrainingStatistics
from curator.core.topology import native_edges
from curator.data import properties as p
from curator.data.datamodule import AtomsDataModule


def test_split_replay_and_validation(tmp_path):
    path = tmp_path / "split.json"
    expected = resolve_split(20, num_train=16, num_val=4, seed=123)
    path.write_text(json.dumps(expected))
    assert resolve_split(20, split_file=path, num_train=80) == expected
    for bad in ({"train": [1], "test": [1]}, {"train": [20]}, {"train": [True]},
                {"train": [3], "val": [1]}, []):
        path.write_text(json.dumps(bad))
        with pytest.raises(ValueError):
            resolve_split(20, split_file=path)
    with pytest.raises(ValueError, match="exceed"):
        resolve_split(20, num_train=19, num_val=2)


def test_streaming_reference_is_batch_independent_and_serializable():
    rng = np.random.default_rng(21)
    counts = rng.integers(1, 10, (701, 3))
    counts[:310, 2] = 0
    values = counts @ np.array([1., -2., 3.]) + rng.normal(size=len(counts))
    stats = TrainingStatistics()
    for i, (count, y) in enumerate(zip(counts, values)):
        stats.update(np.repeat([1, 6, 8], count), {"energy": y}, i)
        if i == 310:
            stats = TrainingStatistics.from_dict(json.loads(json.dumps(stats.to_dict())))
    ref = np.linalg.lstsq(counts, values, rcond=None)[0]
    expected = (values - counts @ ref) / counts.sum(axis=1)
    assert stats.reference("energy") == pytest.approx(dict(zip([1, 6, 8], ref)))
    assert stats.avg_num_neighbors == pytest.approx(sum(range(701)) / counts.sum())
    assert stats.scale_shift("energy", per_species_shift=stats.reference("energy")) == pytest.approx(
        (expected.mean(), expected.std(ddof=1)))
    assert stats.scale_shift("energy", atomwise_normalization=False) == pytest.approx(
        (values.mean(), values.std(ddof=1)))


def frames():
    for i in range(5):
        atoms = Atoms(numbers=[1, 6, 1 if i < 3 else 8],
                      positions=[[0., 0., 0.], [8.7, .1, .2], [.2, .5, .3]],
                      pbc=[True, i % 2 == 0, False], cell=[[2., 0, 0], [.1, 2., 0], [0, 0, 0]])
        labels = {"energy": 3. * (i if i < 3 else 1000.)}
        if i != 1:
            labels["forces"] = np.full((3, 3), float(i))
        atoms.calc = SinglePointCalculator(atoms, **labels)
        yield atoms
    yield Atoms("H", positions=[[0, 0, 0]])  # no edges, no labels


def make_dm(tmp_path, **opts):
    source = tmp_path / "tiny.traj"
    if not source.exists():
        write(source, list(frames()))
    kwargs = dict(datapath=str(source), batch_size=3, num_workers=0, cutoff=2.5,
                  num_train=3, num_val=2, num_test=1, train_val_split="sequential",
                  atomic_energies=None, scale_forces=True, shuffle=False)
    dm = AtomsDataModule(**{**kwargs, **opts})
    dm.setup()
    return dm


@pytest.mark.parametrize("limit", [None, 2])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_replay_graph_statistics_and_partial_pbc(tmp_path, limit, dtype, monkeypatch):
    options = dict(max_neighbors=limit, default_dtype=dtype)
    regular = make_dm(tmp_path, **options)
    options.update(cache_dir=tmp_path / "cache", cache_topology=True)
    cached = make_dm(tmp_path, **options)
    ctx = cached.build_context(["energy"])
    assert ctx == regular.build_context(["energy"])
    assert ctx.species == ["H", "C"]
    assert ctx.head_scale_shift["energy"] == pytest.approx(dict(mean=1., std=np.sqrt(2.)))
    if limit:
        assert ctx.avg_num_neighbors == 2
    sample = cached.train_dataset[0]
    edges, shifts = native_edges(sample[p.positions].numpy(), sample[p.cell].numpy(),
                                 sample[p.pbc].numpy(), 2.5, limit)
    np.testing.assert_array_equal(edges, sample[p.edge_idx])
    np.testing.assert_array_equal(shifts, sample["_cell_shift"])
    for split in ("train", "val", "test"):
        expected = next(iter(getattr(regular, split + "_dataloader")()))
        batch = next(iter(getattr(cached, split + "_dataloader")()))
        assert batch["meta"] == expected["meta"]
        for k in (p.edge_idx, p.edge_diff, p.n_pairs):
            torch.testing.assert_close(batch[k], expected[k], rtol=0, atol=0)
        if split == "train":
            assert batch["masks"][p.forces].tolist() == [True, False, True]
            center, neighbor = batch[p.edge_idx].T
            assert torch.equal(batch[p.image_idx][center], batch[p.image_idx][neighbor])
            assert ctx.avg_num_neighbors == pytest.approx(len(center) / len(batch[p.Z]))
        if split == "test":
            assert len(batch[p.edge_idx]) == 0
    monkeypatch.setattr("curator.data._indexed_dataset.scan",
                        lambda *a, **kw: pytest.fail("A cache hit must not rescan"))
    monkeypatch.setattr("curator.native.neighbor_pairs",
                        lambda *a, **kw: pytest.fail("A cache hit must not rebuild topology"))
    warm = make_dm(tmp_path, **options)
    assert ctx == warm.build_context(["energy"])
    assert warm.train_dataset.get_pbc(0) == (True, True, False)
    assert warm.train_dataset.get_n_edges(0) == len(sample[p.edge_idx])
    assert warm.train_dataset[0][p.edge_diff].equal(sample[p.edge_diff])


def test_index_rebuild_for_geometry_and_policy(tmp_path):
    cache = tmp_path / "cache"
    options = dict(cache_dir=cache, cache_topology=True)
    dm = make_dm(tmp_path, **options)
    changed = make_dm(tmp_path, max_neighbors=1, **options)
    assert dm.train_dataset.directory != changed.train_dataset.directory
    modified = list(frames())
    modified[0].positions[1, 1] += 0.2
    modified[0].calc = None
    write(tmp_path / "tiny.traj", modified)
    again = make_dm(tmp_path, **options)
    assert again.train_dataset.directory != dm.train_dataset.directory
    assert again._get_scale_shift()[0] == pytest.approx(1.5)
    with pytest.raises(ValueError, match="stochastic"):
        make_dm(tmp_path, transforms=[lambda x: x], **options)


def test_data_module_respects_explicit_split_and_train_order(tmp_path):
    split = tmp_path / "split.json"
    split.write_text(json.dumps({"train": [2, 0], "validation": [3, 1]}))
    dm = make_dm(tmp_path, split_file=split, num_train=24, cache_dir=tmp_path / "cache")
    assert dm.num_test == 0
    assert [m["index"] for m in next(iter(dm.train_dataloader()))["meta"]] == [2, 0]
    assert dm._get_scale_shift()[0] == pytest.approx(1.0)
    assert [r["id"] for r in dm.train_dataset.frames] == [2, 0]


def test_budget_and_padding_replay_at_consumed_position(tmp_path):
    options = dict(cache_dir=tmp_path / "cache", cache_topology=True,
                   batch_size=3, max_neighbors=2, bucket_by_pbc=True,
                   max_atoms_per_batch=7, max_edges_per_batch=12, bucket_seed=12, shuffle=True,
                   micro_padding={"buckets": [dict(graphs=3, atoms=8, edges=13)]})
    dm = make_dm(tmp_path, **options)
    dl = dm.train_dataloader()
    batches = list(dl)
    assert len(batches) == 2
    assert sorted(m["index"] for batch in batches for m in batch["meta"] if m) == [0, 1, 2]
    for batch in batches:
        assert len(batch["graph_mask"]) == 3
        assert len(batch["node_mask"]) == 8
        assert len(batch["edge_mask"]) == 13
        assert batch["edge_mask"].sum() == 6 * batch["graph_mask"].sum()
        moved = dm.transfer_batch_to_device(batch, torch.device("cpu"), 0)
        assert moved["targets"][p.energy] is moved[p.energy]
    assert dm.state_dict()["sampler"]["consumed"] == 0  # iterating may have prefetched
    dm.mark_consumed()
    state = dm.state_dict()
    other = make_dm(tmp_path, **options)
    other.load_state_dict(state)
    remaining = list(other.train_dataloader())
    assert len(remaining) == 1
    assert remaining[0]["meta"] == batches[1]["meta"]


def test_combined_domains_keep_individual_weights_and_replay(tmp_path):
    from curator.data.datamodule import build_datamodule

    source = make_dm(tmp_path).datapath
    dm = build_datamodule(
        datapath={
            "new": dict(datapath=source, num_train=3, max_atoms_per_batch=3),
            "replay": dict(datapath=source, num_train=1, weight=.5),
        },
        batch_size=1, num_val=1, cutoff=2.5, num_workers=0,
        train_val_split="sequential", shuffle=False)
    dm.setup()
    dm.setup("fit")
    dm.domain_modules["replay"].dataset.weight = .75
    seen = []
    for batch, _, _ in dm.train_dataloader():
        assert batch["replay"]["weight"].item() == .75
        assert batch["replay"]["domain_weight"].item() == .5
        seen.append(batch["new"]["meta"][0]["index"])
        dm.mark_consumed()
    assert seen == [0, 1, 2]


def test_dict_metadata_and_csr_collation():
    from curator.data.collate_atoms_data import collate_atoms_data
    frame = {p.n_atoms: torch.tensor([2]), p.n_pairs: torch.tensor([2]),
             p.edge_idx: torch.tensor([[0, 1], [1, 0]]), "_edge_ptr": torch.tensor([0, 1, 2]),
             p.energy: torch.tensor([7.]), "task": "A", "weight": 0.5, "meta": {"index": 9}}
    batch = collate_atoms_data([frame, frame])
    assert batch["_edge_ptr"].tolist() == [0, 1, 2, 3, 4]
    assert batch["meta"][0] == frame["meta"]
    assert batch["task"] == ["A", "A"]
    assert batch["weight"].tolist() == [.5, .5]


def test_lightning_checkpoint_replays_exactly_20_vs_10_plus_10(tmp_path):
    """Exercise actual callback ordering and a restart in the middle of epoch 4."""
    import pytorch_lightning as pl

    class Probe(pl.LightningModule):
        def __init__(self):
            super().__init__()
            self.scale = torch.nn.Parameter(torch.tensor(0.5, dtype=torch.float64))
            self.seen = []

        def training_step(self, batch, batch_idx):
            self.seen.append((self.global_step, self.current_epoch, batch["meta"][0]["index"]))
            return (self.scale - batch["energy"].mean()).square()

        def on_train_batch_end(self, outputs, batch, batch_idx):
            self.trainer.datamodule.mark_consumed()

        def configure_optimizers(self):
            return torch.optim.Adam(self.parameters(), lr=.01)

    def fit(checkpoint=None):
        model = Probe()
        callback = pl.callbacks.ModelCheckpoint(
            dirpath=tmp_path / "checkpoints", every_n_train_steps=10,
            filename="step-{step}", auto_insert_metric_name=False, save_top_k=-1,
        )
        trainer = pl.Trainer(
            accelerator="cpu", devices=1, max_steps=20, enable_progress_bar=False,
            logger=False, limit_val_batches=0, enable_checkpointing=checkpoint is None,
            callbacks=[callback] if checkpoint is None else [],
            reload_dataloaders_every_n_epochs=1, use_distributed_sampler=False,
        )
        dm = make_dm(tmp_path, batch_size=1, bucket_seed=3407, shuffle=True,
                     cache_dir=tmp_path / "cache", cache_topology=True, max_atoms_per_batch=3)
        trainer.fit(model, datamodule=dm, ckpt_path=checkpoint)
        return model

    full = fit()
    restart = fit(tmp_path / "checkpoints" / "step-10.ckpt")
    assert len(full.seen) == 20
    assert full.seen[10:] == restart.seen
    assert torch.equal(full.scale, restart.scale)


def test_cache_tracks_units_type_map_and_slices(tmp_path):
    from curator.data import NativeNeighborList, TypeMapper, UnitTransform

    source = make_dm(tmp_path).datapath
    units = UnitTransform({p.energy: 2., p.positions: 1.5, p.forces: .25})
    mapping = TypeMapper(species=["H", "C", "O"])
    topology = NativeNeighborList(cutoff=2.5)
    options = dict(datapath=source + "@0:6", transforms=[units, mapping, topology])
    direct = make_dm(tmp_path, **options)
    options.update(cache_dir=tmp_path / "cache", cache_topology=True)
    cached = make_dm(tmp_path, **options)
    plain = make_dm(tmp_path, **{**options, "transforms": [mapping, topology]})
    assert cached.train_dataset.directory != plain.train_dataset.directory
    assert direct._get_scale_shift() == pytest.approx(cached._get_scale_shift())
    assert cached._get_scale_shift() == pytest.approx((2., np.sqrt(2.) * .25))
    sample = cached.train_dataset[0]
    for key in (p.atomic_types, p.positions, p.cell, p.edge_idx, p.edge_diff):
        torch.testing.assert_close(sample[key], direct.train_dataset[0][key])
    other = make_dm(tmp_path, **{**options, "datapath": source + "@::-1"})
    assert cached.train_dataset.directory != other.train_dataset.directory
    with pytest.raises(ValueError, match="after unit conversion"):
        make_dm(tmp_path, **{**options, "transforms": [topology, units]})


def test_force_only_stats_keep_energy_offset_zero():
    dm = AtomsDataModule(batch_size=1, scale_forces=True, num_workers=0)
    dm._train_dataset = [{p.Z: torch.tensor([1]), p.forces: torch.full((1, 3), 2.)}]
    assert dm._get_scale_shift() == (0., 2.)


def test_nonfinite_components_use_the_same_denominator_as_the_loss(tmp_path):
    records = list(frames())
    records[0].calc = SinglePointCalculator(
        records[0], energy=np.nan, forces=np.array([[np.nan, -1., 1.], [2., 2., 2.], [3., np.inf, -3.]]))
    write(tmp_path / "tiny.traj", records)
    dm = make_dm(tmp_path, cache_dir=tmp_path / "cache", cache_topology=True)
    row = dm.train_dataset.frames[0]
    assert row["labels"] == ["forces"]
    assert row["valid_counts"] == {"energy": 0, "forces": 7}
    assert dm._get_scale_shift() == pytest.approx((1.5, np.sqrt((2 + 12 + 18 + 36) / 16)))


def test_masked_atomic_and_structure_references_exclude_missing_rows():
    stats = TrainingStatistics()
    stats.update([1, 6, 1], {"energy": np.nan, "atomic_energy": [np.nan, 4., 1.]}, 0)
    stats.update([1, 1], {"energy": 6., "atomic_energy": [3., np.inf]}, 0)
    assert stats.reference("atomic_energy", is_atomwise=True) == pytest.approx({1: 2., 6: 4.})
    assert stats.reference("energy") == pytest.approx({1: 3.})
    assert stats.scale_shift("energy") == pytest.approx((3., 1.))
    assert stats.rms("atomic_energy") == pytest.approx(np.sqrt(26. / 3.))


@pytest.mark.parametrize("dtype,positions,nearest", [
    (np.float64, [[0, 0, 0], [-2.7988175503266035, -2.550292022796601, .7419610928190833],
                  [-3.5740457307148876, 1.2504264057971874, .7419610928190833]], 1),
    (np.float32, [[0, 0, 0], [0., 1.97942054271698, -3.335916042327881],
                  [.7752285003662109, -3.8007185459136963, 0.]], 2),
])
def test_neighbor_cap_preserves_near_degenerate_shell_order(tmp_path, dtype, positions, nearest):
    from curator.data import NativeNeighborList

    pos = np.asarray(positions, dtype=dtype)
    edges, shifts = native_edges(pos, None, None, 5., max_neighbors=1)
    assert edges[0].tolist() == [0, nearest]
    assert not shifts.any()
    write(tmp_path / "tiny.traj", [Atoms("HHH", positions=pos)])
    opts = dict(default_dtype=torch.from_numpy(pos).dtype, max_neighbors=1, cutoff=5.,
                num_train=1, num_val=0, num_test=0)
    direct = make_dm(tmp_path, **opts)
    opts.update(cache_dir=tmp_path / "cache", cache_topology=True)
    cached = make_dm(tmp_path, **opts)
    for dm in (direct, cached):
        np.testing.assert_array_equal(edges, dm.train_dataset[0][p.edge_idx].numpy())
    legacy = NativeNeighborList(cutoff=5., max_neighbors=1)
    old = make_dm(tmp_path, **opts, transforms=[legacy])
    assert old.train_dataset.directory != cached.train_dataset.directory
    assert torch.equal(old.train_dataset[0][p.edge_idx],
                       legacy({p.positions: torch.from_numpy(pos)})[p.edge_idx])


def test_cached_neighbor_completion_matches_replay_and_edge_budget(tmp_path):
    from curator.data import NativeNeighborList

    def setup(symmetric, **kwargs):
        native = NativeNeighborList(cutoff=2.5, max_neighbors=1, symmetrize_edges=symmetric)
        return make_dm(tmp_path, transforms=[native], **kwargs)

    opts = dict(cache_dir=tmp_path / "cache", cache_topology=True)
    full, cached, directed = setup(True), setup(True, **opts), setup(False, **opts)
    assert cached.train_dataset.directory != directed.train_dataset.directory
    assert cached.train_dataset.get_n_edges(0) > directed.train_dataset.get_n_edges(0)
    for i in range(len(full.train_dataset)):
        reference = full.train_dataset[i]
        sample = cached.train_dataset[i]
        assert cached.train_dataset.get_n_edges(i) == len(sample[p.edge_idx])
        for key in (p.edge_idx, p.edge_diff, p.cell_shift, p.n_pairs):
            torch.testing.assert_close(sample[key], reference[key])
