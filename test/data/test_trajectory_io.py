"""Stable indexing and worker isolation for trajectory datasets."""

import pickle

import numpy as np
import pytest
from ase import Atoms
from ase.io import write
from ase.io.trajectory import TrajectoryReader
from torch.utils.data import DataLoader

from curator.data import AseDataset, NumpyDataset, collate_atoms_data, properties as p, read_trajectory


def frame(number):
    return Atoms(
        numbers=[number], positions=[[float(number), 0., 0.]],
        pbc=(True, False, True), cell=np.eye(3) * 5.,
    )


def test_combined_paths_keep_order_apply_slices_and_handle_negative_indices(tmp_path):
    a = tmp_path / "a.traj"
    b = tmp_path / "b.traj"
    c = tmp_path / "c.extxyz"
    write(a, [frame(i) for i in [1, 2, 3]])
    write(b, [frame(i) for i in [4, 5]])
    write(c, frame(6))
    source = [f"{a}@1:", c, f"{b}@::-1", f"{a}@0", f"{b}@0:0"]
    dataset = AseDataset(source, compute_neighbor_list=False)
    expected = [2, 3, 6, 5, 4, 1]
    assert len(dataset) == len(expected)
    assert [atoms.numbers.item() for atoms in dataset.db] == expected
    assert dataset.db[-1].numbers.item() == 1
    assert dataset.db[-len(dataset)].numbers.item() == 2
    assert [atoms.numbers.item() for atoms in dataset.db[::-2]] == expected[::-2]
    assert dataset.get_n_atoms(0) == 1
    assert dataset.get_pbc(2) == (True, False, True)
    for i in [len(dataset), -len(dataset) - 1]:
        with pytest.raises(IndexError):
            _ = dataset.db[i]
    samples = dataset.__getitems__([1, 5, 0, 1])
    assert [sample.meta["index"] for sample in samples] == [1, 5, 0, 1]
    assert [sample[p.atomic_numbers].item() for sample in samples] == [3, 1, 2, 3]
    samples[0][p.positions].zero_()
    assert samples[-1][p.positions][0, 0] == 3


def test_trajectory_and_npz_workers_do_not_share_open_files(tmp_path):
    a = tmp_path / "a.traj"
    b = tmp_path / "b.npz"
    write(a, [frame(i) for i in range(1, 65)])
    np.savez(b, z=[1], R=np.arange(1, 65).reshape(-1, 1, 1) * np.ones(3), E=np.arange(64))
    with TrajectoryReader(a) as external:
        datasets = [
            AseDataset(external[::2], compute_neighbor_list=False),
            AseDataset([f"{a}@:32:2", f"{a}@32::2"], compute_neighbor_list=False),
            NumpyDataset(b, compute_neighbor_list=False),
        ]
        for ds in datasets:
            assert ds[0][p.positions][0, 0] == 1
            clone = pickle.loads(pickle.dumps(ds))
            assert clone[0][p.positions][0, 0] == 1
            batches = DataLoader(ds, batch_size=3, num_workers=2, collate_fn=collate_atoms_data)
            seen = [int(x) for batch in batches for x in batch[p.positions][:, 0]]
            stride = 1 if isinstance(ds, NumpyDataset) else 2
            assert seen == list(range(1, 65, stride))
            assert ds[0][p.positions][0, 0] == 1


def test_stream_text_to_indexed_trajectory_once(tmp_path):
    from curator.data.utils import index_trajectory

    source = tmp_path / "data.extxyz"
    output = tmp_path / "data.traj"
    write(source, [frame(i) for i in (5, 4, 3)])
    assert index_trajectory(source, output) == 3
    with read_trajectory(output) as db:
        assert db[2].numbers.item() == 3
        assert db[0].pbc.tolist() == [True, False, True]
    with pytest.raises(FileExistsError):
        index_trajectory(source, output)


def test_numpy_preserves_per_frame_periodicity(tmp_path):
    path = tmp_path / "cells.npz"
    np.savez(
        path, z=[1], R=np.zeros((2, 1, 3)), E=[0., 1.], cell=np.eye(3),
        pbc=[[True, False, True], [False] * 3],
    )
    ds = NumpyDataset(path, compute_neighbor_list=False)
    assert ds[0][p.pbc].tolist() == [[True, False, True]]
    assert ds[1][p.pbc].tolist() == [[False] * 3]
