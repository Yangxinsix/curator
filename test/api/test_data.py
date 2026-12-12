"""The public data interface is bounded and never launches an ASE calculation."""

import json

import numpy as np
import pytest
from ase import Atoms
from ase.calculators.calculator import Calculator
from ase.calculators.singlepoint import SinglePointCalculator
from ase.io import write

from curator.api import inspect_dataset
from curator.api.data import iter_frames


def test_inspect_stored_labels_and_shapes():
    labeled = Atoms("H2O", pbc=True, cell=np.eye(3))
    labeled.calc = SinglePointCalculator(
        labeled, energy=-1.0, forces=np.zeros((3, 3)), stress=np.arange(6)
    )
    invalid = Atoms("OH", pbc=(1, 0, 1))
    invalid.info.update(energy=[0.0, 1.0], stress="invalid")
    invalid.arrays["forces"] = np.array([[0, 0, 0], [0, np.nan, 0]])

    class NeverRun(Calculator):
        implemented_properties = ["energy", "forces", "stress"]

        def calculate(self, *args, **kwargs):
            pytest.fail("Inspection must not launch a calculation")

    unlabeled = Atoms("O", calculator=NeverRun())
    result = inspect_dataset([labeled, invalid, unlabeled], limit=None)
    assert result["ok"] and result["status"] == "completed"
    assert result["num_structures"] == 3
    assert result["scope"] == "all" and result["limit"] is None
    assert result["elements"] == {"O": 3, "H": 3}
    assert result["atoms"] == {"min": 1, "max": 3, "total": 6, "mean": 2.0}
    assert result["pbc"] == {"TTT": 1, "TFT": 1, "FFF": 1}
    assert result["labels"] == {
        field: {"valid": 1, "missing": 1, "invalid": 1}
        for field in ("energy", "forces", "stress")
    }
    json.dumps(result, allow_nan=False)


def test_single_structure_labels_from_info_and_arrays():
    frame = Atoms("He", info={"energy": 0.0, "stress": np.eye(3)})
    frame.arrays["forces"] = np.zeros((1, 3))
    result = inspect_dataset(frame)
    assert result["scope"] == "all"
    assert all(label["valid"] == 1 for label in result["labels"].values())


@pytest.mark.parametrize("extension", ["xyz", "extxyz", "traj", "xyz.gz"])
def test_stream_picks_matching_indices_across_files_and_objects(tmp_path, extension):
    path = tmp_path / f"data.{extension}"
    frames = [Atoms(numbers=[i]) for i in range(1, 6)]
    write(path, frames)
    data = [f"{path}@1:5:2", frames[0], f"{path}@-1", f"{path}@3:0:-2",
            f"{path}@-3:4", f"{path}@0", f"{path}@0:0"]
    assert [int(a.numbers[0]) for a in iter_frames(data)] == [2, 4, 1, 5, 4, 2, 3, 4, 1]
    assert [int(a.numbers[0]) for a in iter_frames(path)] == [1, 2, 3, 4, 5]
    assert inspect_dataset(data, limit=3)["elements"] == {"H": 1, "He": 1, "Be": 1}


def test_xyz_prefix_does_not_scan_tail_or_later_files(tmp_path):
    path = tmp_path / "data.xyz"
    path.write_text("1\n\nHe 0 0 0\n1\n\nLi 0 0 0\ncorrupt tail\n")
    result = inspect_dataset([f"{path}@1:", tmp_path / "missing.traj"], limit=1)
    assert result["scope"] == "prefix"
    assert result["num_structures"] == result["limit"] == 1
    assert result["elements"] == {"Li": 1}
    with pytest.raises(ValueError):
        inspect_dataset(path, limit=None)


def test_default_limit_is_bounded_even_for_iterators():
    def frames():
        for _ in range(100):
            yield Atoms("H")
        pytest.fail("Read past the sample")

    result = inspect_dataset(frames())
    assert result["scope"] == "prefix"
    assert result["num_structures"] == result["limit"] == 100


@pytest.mark.parametrize("limit", [0, -1, 1.5, False])
def test_invalid_limit(limit):
    with pytest.raises(ValueError, match="limit"):
        inspect_dataset([], limit=limit)


def test_bad_slice_and_missing_file(tmp_path):
    with pytest.raises(ValueError, match="step"):
        inspect_dataset("data.xyz@::0")
    with pytest.raises(FileNotFoundError):
        inspect_dataset(tmp_path / "missing.xyz")


def test_inspect_ignores_stale_calculator_cache_without_clearing_it():
    atoms = Atoms("H")
    atoms.calc = SinglePointCalculator(atoms, energy=2.0)
    atoms.positions[0, 0] = 3
    result = inspect_dataset(atoms)
    assert result["labels"]["energy"]["missing"] == 1
    assert atoms.calc.results["energy"] == 2.0


@pytest.mark.parametrize("extension", ["xyz", "extxyz", "traj"])
def test_roundtrip_labels(tmp_path, extension):
    atoms = Atoms("He", pbc=True, cell=np.eye(3))
    atoms.calc = SinglePointCalculator(
        atoms, energy=-3.0, forces=np.ones((1, 3)), stress=np.ones(6)
    )
    path = tmp_path / f"labeled.{extension}"
    write(path, [Atoms("He"), atoms])
    result = inspect_dataset(f"{path}@-1")
    assert result["num_structures"] == 1
    assert all(label["valid"] == 1 for label in result["labels"].values())


@pytest.mark.parametrize("suffix", ["", "@::-1"])
def test_xyz_blank_lines_and_invalid_frame_boundaries(tmp_path, suffix):
    path = tmp_path / "data.xyz"
    path.write_text("1\n\nHe 0 0 0\n\n1\n\nLi 0 0 0\n\n")
    assert inspect_dataset(f"{path}{suffix}")["num_structures"] == 2
    for broken in ("-1\n", "2\n\nHe 0 0 0\n"):
        path.write_text(broken)
        with pytest.raises(ValueError, match="Invalid XYZ data"):
            inspect_dataset(f"{path}{suffix}")


def test_xyz_reads_multi_digit_atom_counts(tmp_path):
    path = tmp_path / "many.extxyz"
    frame = Atoms("H12")
    frame.calc = SinglePointCalculator(frame, energy=-2.5, forces=np.ones((12, 3)))
    write(path, [frame, Atoms("He")])
    assert [len(a) for a in iter_frames(f"{path}@::-1")] == [1, 12]
    result = inspect_dataset(path, limit=1)
    assert result["elements"] == {"H": 12}
    assert result["labels"]["forces"]["valid"] == 1
