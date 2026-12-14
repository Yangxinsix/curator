import numpy as np
import pytest
import torch

from curator.evaluate.evaluator import Evaluator


def test_evaluator_reports_per_atom_energy_and_throughput_metrics():
    evaluator = Evaluator(torch.nn.Identity())
    labels = {
        "num_structures": 2,
        "energy_true": [2.0, 8.0],
        "energy_pred": [3.0, 4.0],
        "forces_true": [],
        "forces_pred": [],
        "atomic_numbers": [],
        "n_atoms": [1, 4],
        "throughput": {
            "warmup_batches": 1,
            "timed_batches": 2,
            "timed_structures": 10,
            "seconds": 2.0,
        },
    }

    metrics = evaluator.calculate_metrics(labels)

    assert np.isclose(metrics["energy"]["mae_per_atom"], 1.0)
    assert np.isclose(metrics["energy"]["rmse_per_atom"], 1.0)
    assert np.isclose(metrics["throughput"]["samples_per_second"], 5.0)
    assert np.isclose(metrics["throughput"]["ns_per_day_at_1fs"], 0.432)


def test_sqlite_and_metrics_preserve_per_frame_pbc_and_missing_labels(tmp_path):
    from torch.utils.data import DataLoader

    from curator.data import AseDataReader, collate_atoms_data, properties as p
    from curator.data.sql_database import Sqlite3Dataset

    class Prediction(torch.nn.Module):
        model_outputs = [p.energy, p.forces]

        def forward(self, batch):
            return {
                p.energy: torch.tensor([1., 100., 100.]),
                p.forces: torch.full_like(batch[p.positions], 2.),
            }

    def structure(z, axes):
        return {
            p.atomic_numbers: torch.tensor([z, z]),
            p.n_atoms: torch.tensor([2]),
            p.positions: torch.ones(2, 3),
            p.pbc: torch.tensor([axes], dtype=torch.bool),
        }

    first = structure(1, [True, True, False])
    first[p.cell] = torch.eye(3)
    first[p.energy] = torch.tensor([1.])
    dummy = structure(2, [True] * 3)
    dummy[p.energy] = torch.tensor([10.])
    dummy[p.forces] = torch.zeros(2, 3)
    last = structure(3, [False] * 3)
    last[p.forces] = torch.tensor([[1., float("nan"), 1.], [2., 2., 2.]])

    def collate(items):
        batch = collate_atoms_data(items)
        batch["graph_mask"] = torch.tensor([True, False, True])
        return batch

    loader = DataLoader([first, dummy, last], batch_size=3, collate_fn=collate)
    path = tmp_path / "result.db"
    evaluator = Evaluator(
        Prediction(), data_reader=AseDataReader(compute_neighbor_list=False),
        plot_figure=False, output_dir=tmp_path,
    )
    evaluator.evaluate(
        loader, sqlite_output=path, batch_columns={p.energy: "reference_energy", p.pbc: "reference_pbc"},
        output_columns={p.energy: "teacher_energy"},
    )
    assert evaluator.metrics["num_structures"] == 2
    assert evaluator.metrics["energy"]["count"] == 1
    assert evaluator.metrics["energy"]["mae"] == 0.
    assert evaluator.metrics["forces"]["component_count"] == 5
    assert evaluator.metrics["forces"]["norm_mae"] == 0.
    assert np.isclose(evaluator.metrics["forces"]["mae"], 0.4)

    data = Sqlite3Dataset(path)
    assert len(data) == 2
    assert data.get_pbc(0) == (True, True, False)
    assert data.get_pbc(1) == (False, False, False)
    assert data[0]["reference_pbc"].tolist() == [[True, True, False]]
    assert data[0]["reference_energy"].item() == 1.
    assert p.forces not in data[0]
    assert p.energy not in data[1] and "reference_energy" not in data[1]
    assert data[1]["teacher_energy"].item() == 100.
    assert data[1][p.atomic_numbers].tolist() == [3, 3]


def test_stress_only_evaluation_enables_derivatives_and_keeps_absent_labels_null(tmp_path):
    from ase import Atoms

    from curator.data import AseDataReader, AseDataset, properties as p
    from curator.data.sql_database import Sqlite3Dataset

    class StressOnly(torch.nn.Module):
        model_outputs = [p.stress]

        def forward(self, batch):
            # An actual derivative distinguishes torch.enable_grad from a model flag.
            positions = batch[p.positions]
            (grad,) = torch.autograd.grad(positions.square().sum(), [positions])
            return {p.stress: torch.cat([grad, grad], dim=1)}

    evaluator = Evaluator(
        StressOnly(), data_reader=AseDataReader(compute_neighbor_list=False), plot_figure=False,
    )
    path = tmp_path / "stress.db"
    dataset = AseDataset([Atoms("H", positions=[[1., 1., 1.]])], compute_neighbor_list=False)
    evaluator.get_labels(
        dataset, sqlite_output=path, batch_columns={p.energy: "true_energy"},
        output_columns={p.stress: "teacher_stress"},
    )
    ds = Sqlite3Dataset(path, columns=["teacher_stress", "true_energy"])
    assert "true_energy" not in ds[0]
    torch.testing.assert_close(ds[0]["teacher_stress"], torch.full((1, 6), 2.))


def test_simulation_import_uses_same_metrics_and_alignment_for_sparse_batches(tmp_path):
    from ase import Atoms
    from ase.calculators.singlepoint import SinglePointCalculator
    from ase.io import write

    from curator.data import AseDataReader, UnitTransform, properties as p
    from curator.data.sql_database import Sqlite3Dataset
    from curator.simulate import Evaluator as SimulationEvaluator

    assert SimulationEvaluator is Evaluator

    class Zero(torch.nn.Module):
        model_outputs = [p.energy, p.forces]

        def forward(self, batch):
            return {
                p.energy: torch.zeros_like(batch[p.n_atoms], dtype=torch.float),
                p.forces: torch.zeros_like(batch[p.positions]),
            }

    frames = [Atoms("H"), Atoms("H"), Atoms("HH"), Atoms("H"), Atoms("H")]
    frames[1].calc = SinglePointCalculator(frames[1], energy=1.)
    frames[2].calc = SinglePointCalculator(frames[2], forces=np.ones((2, 3)))
    frames[4].calc = SinglePointCalculator(frames[4], energy=3., forces=np.full((1, 3), 4.))
    path = tmp_path / "sparse.traj"
    write(path, frames)
    by_size = []
    for size in [1, 2, 5]:
        directory = tmp_path / str(size)
        reader = AseDataReader(
            compute_neighbor_list=False, transforms=[UnitTransform({p.energy: 2., p.forces: 3.})]
        )
        evaluator = SimulationEvaluator(
            Zero(), reader, True, False, directory, "eV", "eV/Angstrom", size, 0, False, "cpu"
        )
        evaluator.evaluate((path,), sqlite_output="samples.db", batch_columns={
            p.energy: "reference_energy", p.forces: "reference_forces",
        })
        by_size.append(evaluator.metrics)
        db = Sqlite3Dataset(directory / "sparse" / "samples.db")
        assert db.get_info("units") == {"energy": "eV", "forces": "eV/Angstrom"}
        assert [i for i in range(5) if "reference_energy" in db[i]] == [1, 4]
        assert [i for i in range(5) if "reference_forces" in db[i]] == [2, 4]
        with np.load(directory / "sparse" / "results.npz") as saved:
            assert saved["energy_frame_index"].tolist() == [1, 4]
            assert saved["forces_frame_index"].tolist() == [2, 2, 4]
            assert saved["energy_true"].tolist() == [2., 6.]
            assert saved["forces_true"][:, 0].tolist() == [3., 3., 12.]
    assert by_size[0] == by_size[1] == by_size[2]
    metrics = by_size[0]
    assert metrics["num_structures"] == 5
    assert metrics["energy"]["count"] == 2
    assert metrics["energy"]["mae_per_atom"] == 4.
    assert metrics["forces"]["component_count"] == 9
    assert metrics["forces"]["vector_count"] == 3
    assert metrics["forces"]["mae"] == 6.
    evaluator.energy_unit = "meV"
    with pytest.raises(ValueError, match="different energy or force units"):
        evaluator.evaluate((path,), sqlite_output="samples.db", sqlite_append=True)
    assert len(db) == 5


def test_evaluator_enables_derivatives_after_worker_transfer(tmp_path):
    from ase import Atoms
    from ase.io import write

    from curator.data import AseDataReader, properties as p

    pytest.importorskip("curator.native._neighbors")

    class GradientModel(torch.nn.Module):
        model_outputs = [p.forces]

        def forward(self, batch):
            edges = batch[p.edge_diff]
            (gradient,) = torch.autograd.grad(edges.square().sum(), [edges])
            assert torch.isfinite(gradient).all()
            return {p.forces: torch.zeros_like(batch[p.positions])}

    path = tmp_path / "molecules.traj"
    write(path, [Atoms("HH", positions=[[0., 0., 0.], [1., 0., 0.]])] * 3)
    reader = AseDataReader(cutoff=1.5)
    evaluator = Evaluator(GradientModel(), reader, batch_size=2, num_workers=2, device="cpu")
    assert evaluator.get_labels(path)["num_structures"] == 3
    assert not reader.transforms[0].requires_grad
