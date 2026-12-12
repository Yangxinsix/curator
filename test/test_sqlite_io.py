"""SQLite schema, batch semantics and process-local readers."""

import pickle

import apsw
import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader

from curator.data import collate_atoms_data, properties as p
from curator.data.sql_database import QMDatabase, Sqlite3Dataset


CREATE = apsw.SQLITE_OPEN_READWRITE | apsw.SQLITE_OPEN_CREATE


def row(z=1, pbc=(True, True, False)):
    return {
        p.atomic_numbers: [z],
        p.pbc: pbc,
        p.cell: np.diag([2., 2., 2.]),
        p.positions: np.zeros((1, 3)),
        p.energy: z * 0.5,
    }


def test_pbc_roundtrip_and_native_neighborlist(tmp_path):
    pytest.importorskip("curator.native._neighbors")
    path = str(tmp_path / "data.db")
    db = QMDatabase(path, flags=CREATE)
    for boundary in [(True, True, False), False, torch.tensor([[True, False, True]]), True]:
        db.add_data(row(pbc=boundary))
    assert db.get_info("schema.version") == 2
    assert db[0][p.pbc].tolist() == [[True, True, False]]
    with pytest.raises(ValueError, match="pbc"):
        db.add_data(row(pbc=(True, False)))
    ds = Sqlite3Dataset(path, compute_neighbor_list=True, cutoff=2.1)
    assert ds.get_n_atoms(0) == 1
    assert ds.get_pbc(2) == (True, False, True)
    batch = collate_atoms_data(ds.__getitems__([0, 1, 2, 3]))
    assert batch[p.pbc].tolist() == [
        [True, True, False], [False] * 3, [True, False, True], [True] * 3,
    ]
    assert batch[p.n_pairs].tolist() == [4, 0, 4, 6]
    assert batch["meta"][0] == {"index": 0, "pbc_source": "axes"}


def test_legacy_pbc_is_read_only_and_traceable(tmp_path):
    path = str(tmp_path / "old.db")
    with apsw.Connection(path) as conn:
        conn.execute("CREATE TABLE data (id INTEGER PRIMARY KEY, atomic_numbers BLOB, pbc INTEGER)")
        conn.execute("CREATE TABLE metadata (id INTEGER PRIMARY KEY, N INTEGER)")
        conn.execute("INSERT INTO metadata VALUES (0, 1), (1, 2)")
        for i in range(2):
            conn.execute("INSERT INTO data VALUES (?, ?, ?)", (i, np.array([1], dtype=np.int32).tobytes(), i))
    initial = (tmp_path / "old.db").read_bytes()
    with pytest.warns(UserWarning, match="scalar"):
        ds = Sqlite3Dataset(path)
    assert ds.schema_version == 1
    assert ds[1].meta == {"index": 1, "pbc_source": "legacy_scalar"}
    assert ds[1][p.pbc].tolist() == [[True] * 3]
    assert ds[0][p.pbc].tolist() == [[False] * 3]
    with pytest.raises(ValueError, match="read-only"):
        ds.add_data(row())
    with pytest.raises(ValueError, match="read-only"):
        ds.set_info("anything", "value")
    assert initial == (tmp_path / "old.db").read_bytes()


def test_ordered_chunked_reads_projection_and_duplicate_independence(tmp_path):
    path = str(tmp_path / "data.db")
    db = QMDatabase(path, flags=CREATE)
    for z in range(1, 7):
        db.add_data(row(z))
    ids = [2, 0, 2, 4, 3, 1, 5]
    db._get_connection().limit(apsw.SQLITE_LIMIT_VARIABLE_NUMBER, 2)
    rows = db[ids]
    for i, sample in zip(ids, rows):
        single = db[i]
        assert sample.keys() == single.keys()
        for name in single:
            np.testing.assert_equal(sample[name], single[name])
    assert db[[]] == []
    assert db[np.int64(2)][p.atomic_numbers].item() == 3
    for key in (7, [1, 7]):
        with pytest.raises(KeyError, match="7"):
            db[key]
    with pytest.raises(TypeError):
        db["0 OR 1"]
    ds = Sqlite3Dataset(path, columns=[p.energy])
    samples = ds.__getitems__(torch.tensor(ids))
    assert [s.meta["index"] for s in samples] == ids
    assert set(samples[0]) == {p.energy, p.atomic_numbers, p.n_atoms}
    samples[0][p.energy].zero_()
    assert samples[2][p.energy].item() == 1.5
    assert ds.__getitems__([]) == []
    with pytest.raises(KeyError, match="not_a_column"):
        Sqlite3Dataset(path, columns=["not_a_column"])


def test_worker_reads_and_pickle(tmp_path):
    path = str(tmp_path / "data.db")
    db = QMDatabase(path, flags=CREATE)
    for z in range(1, 9):
        db.add_data(row(z))
    ds = Sqlite3Dataset(path)
    assert len(ds) == 8
    clone = pickle.loads(pickle.dumps(ds))
    assert not clone.connections
    batches = DataLoader(ds, batch_size=2, num_workers=2, collate_fn=collate_atoms_data)
    ids = [m["index"] for batch in batches for m in batch["meta"]]
    assert ids == list(range(8))
    assert ds[7][p.atomic_numbers].item() == 8


def test_projected_teacher_column_keeps_declared_precision(tmp_path):
    path = tmp_path / "teacher.db"
    key = "teacher-energy"
    spec = {"sql_type": "BLOB", "dtype": "float64", "shape": [1]}
    db = QMDatabase(path, flags=CREATE, extra_columns={key: spec})
    db.add_data({**row(), key: [1.00000000001]})
    ds = Sqlite3Dataset(path, columns=[key], default_dtype=torch.float64)
    assert ds[0][key].item() == 1.00000000001


def test_runner_import_resets_labels_and_allows_nonperiodic_frames(tmp_path):
    from ase import units
    from curator.data.sql_database import write_runner_to_db

    source = tmp_path / "input.data"
    source.write_text(
        "begin\n"
        "lattice 3 0 0\nlattice 0 4 0\nlattice 0 0 5\n"
        "atom 0 0 0 H 0.5 0 1 0 0\n"
        "energy 1.5\ncharge 0.5\nend\n"
        "begin\n"
        "atom 2 0 0 He 0 0 -1 0 0\n"
        "end\n"
    )
    output = tmp_path / "data.db"
    write_runner_to_db(source, output)
    db = QMDatabase(output)
    periodic, molecule = db[[0, 1]]
    assert periodic[p.pbc].all()
    assert periodic[p.energy].item() == pytest.approx(1.5 * units.Hartree)
    assert periodic[p.total_charge].item() == 0.5
    np.testing.assert_allclose(periodic[p.cell], np.diag([3., 4., 5.]) * units.Bohr)
    assert not molecule[p.pbc].any()
    assert p.cell not in molecule
    assert p.energy not in molecule
    assert p.total_charge not in molecule
    assert molecule[p.positions][0, 0] == pytest.approx(2 * units.Bohr)
    assert molecule[p.forces][0, 0] == pytest.approx(-units.Hartree / units.Bohr)
