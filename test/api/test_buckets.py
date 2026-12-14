"""CPU-only bucket previews must use actual directed, periodically shifted edges."""

import json
import sqlite3
import subprocess
import sys

import pytest
from ase import Atoms
from ase.io import write

from curator import api
from curator.commands.tools import inspect_main


def structures():
    return [
        Atoms("He"),
        Atoms("H2", positions=[[0, 0, 0], [.75, 0, 0]]),
        Atoms("H3", positions=[[0, 0, 0], [.75, 0, 0], [1.5, 0, 0]]),
        Atoms("He", cell=[1, 4, 4], pbc=[True, False, False]),
    ]


@pytest.mark.parametrize("extension", ["traj", "extxyz", "xyz.gz"])
def test_selected_files_and_periodic_images(tmp_path, extension):
    path = tmp_path / f"frames.{extension}"
    write(path, structures())
    data = [f"{path}@1:3", f"{path}@-1"]
    plan = api.plan_buckets(data, cutoff=1.1, batch_size=2)
    assert plan["ok"] and plan["status"] == "preview"
    assert plan["scope"] == "all_selected" and plan["frames"] == 3
    assert plan["real"] == {"graphs": 3, "atoms": 6, "edges": 8}
    assert 0 < len(plan["buckets"]) <= 6
    json.dumps(plan, allow_nan=False)
    capped = api.plan_buckets(data, cutoff=1.1, max_neighbors=1)
    assert capped["real"]["edges"] == 6
    assert api.plan_buckets(data, cutoff=0.5)["real"]["edges"] == 0


def test_sqlite_selection_and_mixed_sources(tmp_path):
    path = tmp_path / "frames.sqlite"
    connection = sqlite3.connect(path)
    try:
        connection.execute("CREATE TABLE info (key TEXT, value TEXT)")
        connection.execute("INSERT INTO info VALUES ('schema.version', '2')")
        connection.execute("CREATE TABLE data (id INTEGER, atomic_numbers BLOB, positions BLOB)")
        for index, atoms in enumerate(structures()[:2]):
            connection.execute("INSERT INTO data VALUES (?, ?, ?)", (
                index, atoms.numbers.astype("<i4").tobytes(), atoms.positions.astype("<f4").tobytes(),
            ))
        connection.commit()
    finally:
        connection.close()
    plan = api.plan_buckets([f"{path}@1", Atoms("H")], cutoff=1.1)
    assert plan["real"] == {"graphs": 2, "atoms": 3, "edges": 2}


def test_preview_scans_one_frame_at_a_time(monkeypatch):
    from curator.api import buckets
    from curator.core.topology import native_edges

    counts = []

    def count_edges(*args):
        edges, shifts = native_edges(*args)
        counts.append(len(edges))
        return edges, shifts

    def frames():
        for i in range(12):
            assert len(counts) == i
            yield structures()[1]

    monkeypatch.setattr(buckets, "native_edges", count_edges)
    result = api.plan_buckets(frames(), batch_size=8, max_atoms_per_batch=5, max_edges_per_batch=4)
    assert result["frames"] == 12 and result["batches"] == 6
    assert counts == [2] * 12
    assert result["single_bucket_reference"]["bucket"] == dict(graphs=9, atoms=6, edges=4)


def test_single_bucket_comparison_uses_same_batches_and_handles_zero_edges():
    frames = [Atoms("H"), Atoms("H3"), Atoms("H"), Atoms("H3")]
    for atoms in frames:
        atoms.positions[:, 0] = range(len(atoms))
    preview = api.plan_buckets(frames, cutoff=0.5, batch_size=2)
    baseline = preview["single_bucket_reference"]
    assert baseline["allocated"] == dict(graphs=6, atoms=14, edges=0)
    assert baseline["utilization"] == dict(graphs=4/6, atoms=8/14, edges=1.)
    assert baseline["saved_fraction"] == pytest.approx(dict(graphs=0, atoms=4/14, edges=0))


def test_cli_forwards_planner_options(tmp_path, capsys):
    from curator.core.bucketing import BucketOptions, plan_buckets

    path = tmp_path / "selected.traj"
    write(path, structures())
    assert inspect_main([
        "buckets", f"{path}@1:3", f"{path}@3", "--batch-size", "3", "--cutoff", "1.1",
        "--bucket-by-pbc", "--bucket-width", "2", "--max-buckets", "4", "--target-utilization", "0.75",
        "--max-atoms-per-batch", "6", "--max-edges-per-batch", "5", "--max-neighbors", "1", "--json",
    ]) == 0
    response = json.loads(capsys.readouterr().out)
    expected = plan_buckets(
        [2, 3, 1], [2, 3, 1], 3, options=BucketOptions(max_buckets=4, target_utilization=.75),
        pbc=[(False, False, False)] * 2 + [(True, False, False)], bucket_width=2,
        max_atoms_per_batch=6, max_edges_per_batch=5,
    ).report()
    assert response["cutoff"] == 1.1 and response["max_neighbors"] == 1
    assert {key: response[key] for key in expected} == expected
    assert inspect_main(["buckets", str(path), "--max-edges-per-batch", "0", "--json"]) == 1
    assert not json.loads(capsys.readouterr().out)["ok"]


@pytest.mark.parametrize(("data", "options", "reason"), [
    ([], {}, "No frames"),
    (Atoms(), {}, "no atoms"),
    (Atoms("He", positions=[[float("nan"), 0, 0]]), {}, "finite"),
    (Atoms("He"), {"cutoff": float("inf")}, "cutoff"),
    (Atoms("He"), {"batch_size": False}, "batch_size"),
    (Atoms("He"), {"max_neighbors": 0}, "max_neighbors"),
    (Atoms("He"), {"max_edges_per_batch": -1}, "max_edges_per_batch"),
    (Atoms("He"), {"bucket_width": 0}, "bucket_width"),
    (Atoms("He"), {"bucket_by_pbc": "false"}, "bucket_by_pbc"),
    (Atoms("He"), {"max_buckets": 0}, "max_buckets"),
    (Atoms("He"), {"target_utilization": 1.1}, "target_utilization"),
])
def test_invalid_inputs(data, options, reason):
    with pytest.raises(ValueError, match=reason):
        api.plan_buckets(data, **options)


def test_no_training_frameworks_or_output_files(tmp_path):
    path = tmp_path / "sample.xyz"
    write(path, structures()[:2])
    subprocess.run([sys.executable, "-c", """
import os
import sys
from curator.api import plan_buckets
os.chdir(sys.argv[1])
assert plan_buckets("sample.xyz")["frames"] == 2
assert not {"torch", "jax", "pytorch_lightning"} & sys.modules.keys()
""", str(tmp_path)], check=True)
    assert list(tmp_path.iterdir()) == [path]
