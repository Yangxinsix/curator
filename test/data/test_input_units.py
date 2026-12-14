import apsw
import numpy as np
import pytest
import torch
from ase import Atoms
from ase.calculators.singlepoint import SinglePointCalculator

from curator.data import AseDataset, NumpyDataset, UnitTransform, properties as p
from curator.data.sql_database import QMDatabase, Sqlite3Dataset


@pytest.mark.parametrize("reader", ["ase", "numpy", "sqlite"])
def test_input_units_applied_once_before_periodic_graph(tmp_path, reader):
    pytest.importorskip("curator.native._neighbors")
    raw = dict(positions=np.array([[0., 0., 0.], [1., 0., 0.]]),
               cell=np.eye(3) * 4., pbc=[True, False, True], atomic_numbers=[1, 1],
               energy=3., forces=np.full((2, 3), 4.), stress=np.ones(6))
    transform = UnitTransform({p.positions: 2., p.energy: 3., p.forces: 1.5, p.stress: 0.375})
    kwargs = dict(cutoff=1.5, compute_neighbor_list=True, transforms=[transform])
    if reader == "ase":
        atoms = Atoms(numbers=raw["atomic_numbers"], positions=raw["positions"], cell=raw["cell"], pbc=raw["pbc"])
        atoms.calc = SinglePointCalculator(atoms, energy=raw["energy"], forces=raw["forces"], stress=raw["stress"])
        ds = AseDataset([atoms], **kwargs)
    elif reader == "numpy":
        path = tmp_path / "frames.npz"
        np.savez(path, z=raw["atomic_numbers"], R=[raw["positions"]], E=[raw["energy"]], F=[raw["forces"]],
                 cell=raw["cell"], pbc=raw["pbc"], stress=[raw["stress"]])
        ds = NumpyDataset(path, **kwargs)
    else:
        path = tmp_path / "frames.db"
        db = QMDatabase(path, flags=apsw.SQLITE_OPEN_READWRITE | apsw.SQLITE_OPEN_CREATE)
        db.add_data(raw)
        ds = Sqlite3Dataset(path, **kwargs)
    for sample in ds.__getitems__([0, 0]):
        assert sample[p.n_pairs].item() == 0
        assert sample[p.cell][0, 0].item() == 8.
        assert sample[p.pbc].tolist() == [[True, False, True]]
        assert sample[p.energy].item() == 9.
        assert sample[p.positions][1, 0].item() == 2.
        assert sample[p.forces].tolist() == [[6.] * 3] * 2
        assert sample[p.stress].tolist() == [[0.375] * 6]
        if reader == "ase":
            torch.testing.assert_close(sample[p.virial], sample[p.stress] * -(8. ** 3))


def test_length_transform_rejects_stale_graph_and_mismatched_lattice():
    with pytest.raises(ValueError, match="before building"):
        UnitTransform({p.positions: 2.})({p.edge_idx: torch.empty(0, 2)})
    with pytest.raises(ValueError, match="length factor"):
        UnitTransform({p.positions: 2., p.cell: 1.})
    with pytest.raises(ValueError, match="discrete"):
        UnitTransform({p.pbc: 0.})({p.pbc: torch.ones(1, 3, dtype=torch.bool)})


def test_missing_targets_remain_absent_and_frame_weight_is_applied():
    atoms = Atoms("H", info={"weight": 0.25})
    ds = AseDataset([atoms], weight=2., compute_neighbor_list=False,
                    transforms=[UnitTransform({p.energy: 2., p.forces: 3.})])
    assert ds[0].weight == 0.5
    assert not ds[0].targets
    atoms.info["weight"] = -1.
    with pytest.raises(ValueError, match="weight"):
        _ = ds[0]
