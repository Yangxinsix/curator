"""Offline, CPU-only checks of the public single-point prediction API."""
import json
from pathlib import Path

import numpy as np
import pytest
import torch
from ase import Atoms
from ase.calculators.singlepoint import SinglePointCalculator
from ase.constraints import FixAtoms
from ase.io import write

from curator.api import predict


class Harmonic(torch.nn.Module):
    model_outputs = ["energy", "forces"]

    def __init__(self):
        super().__init__()
        self.register_buffer("scale", torch.tensor(2., dtype=torch.float64))

    def forward(self, graph):
        assert not self.training and torch.is_grad_enabled()
        assert not {"energy", "forces", "stress", "virial"}.intersection(graph)
        x = graph["positions"]
        assert x.dtype == self.scale.dtype
        energy = self.scale * x.square().sum() / 2
        forces, = torch.autograd.grad(-energy, [x])
        return {"energy": energy.view(1), "forces": forces}


def test_torch_unlabeled_or_labeled_same_raw_outputs():
    atoms = Atoms("H", positions=[[1, 2, 3]], constraint=FixAtoms(indices=[0]))
    atoms.info["frame_id"] = np.int64(42)
    expected = predict(Harmonic(), atoms)
    atoms.calc = SinglePointCalculator(atoms, energy=123., forces=[[9, 9, 9]])
    atoms.info["virial"] = np.arange(6)
    model = Harmonic()
    with torch.inference_mode():
        result = predict(model, atoms)
    assert result == expected
    assert json.loads(json.dumps(result, allow_nan=False)) == result
    assert result["units"] == {"energy": "eV", "forces": "eV/Angstrom"}
    assert result["predictions"] == [
        {"index": 0, "frame_id": 42, "num_atoms": 1, "symbols": ["H"],
         "energy": 14., "forces": [[-2., -4., -6.]]},
    ]
    assert atoms.get_potential_energy() == 123.
    assert atoms.info["virial"].tolist() == list(range(6))
    assert len(atoms.constraints) == 1


def test_ase_unconstrained_and_explicit_stress():
    atoms = Atoms("H", cell=[2, 2, 2], constraint=FixAtoms(indices=[0]))
    calc = SinglePointCalculator(atoms, energy=1., forces=[[1., 2., 3.]],
                                 stress=[[1, 6, 5], [6, 2, 4], [5, 4, 3]])
    row, = predict(calc, atoms, properties=["forces", "stress"])["predictions"]
    assert row["forces"] == [[1., 2., 3.]]
    assert row["stress"] == [1., 2., 3., 4., 5., 6.]
    assert "energy" not in row
    assert atoms.calc is None
    with pytest.raises(ValueError, match="stress requires"):
        predict(calc, Atoms("H"), properties="stress")
    with pytest.raises(ValueError, match="stress"):
        predict(SinglePointCalculator(atoms, energy=0.), atoms, properties="stress")


def test_torch_neighbor_derivatives_with_inferred_cutoff():
    pytest.importorskip("curator.native._neighbors")

    class Pair(torch.nn.Module):
        cutoff = 1.5

        def forward(self, graph):
            edges = graph["_edge_difference"]
            energy = edges.square().sum()
            grad, = torch.autograd.grad(energy, [edges])
            assert grad.shape == (2, 3)
            return {"energy": energy}

    atoms = Atoms("HHH", positions=[[0, 0, 0], [1, 0, 0], [4, 0, 0]])
    assert predict(Pair(), atoms, properties="energy")["predictions"][0]["energy"] == 2.


@pytest.mark.parametrize("extension", ["traj", "extxyz"])
def test_slice_limit_and_stream_to_fresh_file(tmp_path, extension):
    path = tmp_path / f"frames.{extension}"
    frames = [Atoms("H", positions=[[x, 0, 0]], info={"frame_id": f"step-{x}"}) for x in range(6)]
    write(path, frames)
    selected = f"{path}@1::2"
    out = tmp_path / "out"
    result = predict(Harmonic(), selected, properties="energy", limit=2, out=out)
    assert result["num_structures"] == 2 and "predictions" not in result
    assert result["source"] == selected
    file = Path(result["artifacts"]["predictions"])
    assert file == out / "predictions.jsonl"
    original = file.read_bytes()
    rows = [json.loads(line) for line in original.splitlines()]
    assert [(r["index"], r["frame_id"], r["energy"]) for r in rows] == [
        (0, "step-1", 1.), (1, "step-3", 9.),
    ]
    with pytest.raises(FileExistsError):
        predict(Harmonic(), frames, out=out)
    assert file.read_bytes() == original


def test_limit_never_reads_an_extra_frame():
    def frames():
        yield Atoms("H")
        raise AssertionError("loaded a frame past the requested limit")

    result = predict(Harmonic(), frames(), limit=1)
    assert result["num_structures"] == 1 and result["scope"] == "prefix"


def test_ensemble_uncertainties():
    second = Harmonic()
    second.scale.fill_(4.)
    atoms = Atoms("H", positions=[[1, 0, 0]])
    names = ["energy", "forces", "energy_sd", "force_sd"]
    row, = predict([Harmonic(), second], atoms, properties=names)["predictions"]
    assert row["energy"] == 1.5 and row["forces"] == [[-3., 0., 0.]]
    assert row["energy_sd"] == pytest.approx(np.sqrt(.5))
    assert row["force_sd"] == pytest.approx(np.sqrt(2 / 3))


@pytest.mark.parametrize(("bad", "reason"), [
    ({}, "did not return forces"),
    ({"forces": [[1., 2., float("nan")]]}, "non-finite forces"),
    ({"forces": [1., 2., 3.]}, "unexpected forces shape"),
])
def test_bad_second_prediction_never_publishes_partial_file(tmp_path, bad, reason):
    class Invalid(torch.nn.Module):
        def forward(self, graph):
            if graph["atomic_numbers"].item() == 2:
                return bad
            return {"forces": torch.zeros(1, 3)}

    with pytest.raises(ValueError, match=f"Frame 1: .*{reason}"):
        predict(Invalid(), [Atoms("H"), Atoms("He")], properties="forces", out=tmp_path)
    assert not list(tmp_path.iterdir())


def test_bad_arguments_and_empty_input():
    with pytest.raises(ValueError, match="limit"):
        predict(Harmonic(), Atoms("H"), limit=0)
    with pytest.raises(ValueError, match="properties"):
        predict(Harmonic(), Atoms("H"), properties="typo")
    with pytest.raises(ValueError, match="cutoff"):
        predict(Harmonic(), Atoms("H"), cutoff=-1.)
    with pytest.raises(ValueError, match="No structures"):
        predict(Harmonic(), [])


def test_native_checkpoint_and_scripted_model_agree(tmp_path):
    pytest.importorskip("curator.native._neighbors")
    from curator.layer import GradientOutput, PairwiseDistance
    from curator.model import NeuralNetworkPotential, Painn

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(17)
        model = NeuralNetworkPotential(
            Painn(num_interactions=1, num_features=4, num_basis=3, cutoff=3.),
            input_modules=[PairwiseDistance()],
            output_modules=[GradientOutput(model_outputs=["forces", "stress", "virial"])],
        ).double().eval()
    path = tmp_path / "model.ckpt"
    torch.save({"model": model}, path)
    compiled = tmp_path / "compiled.pt"
    torch.jit.script(model).save(str(compiled))
    atoms = Atoms("OH", positions=[[0., 0., 0.], [0.9, 0., 0.]], pbc=True, cell=[8., 8., 8.])
    names = ["energy", "forces", "stress", "virial"]
    with torch.inference_mode():
        expected, = predict(path, atoms, properties=names)["predictions"]
    actual, = predict(compiled, atoms, properties=names)["predictions"]
    for key in names:
        np.testing.assert_allclose(actual[key], expected[key], rtol=1e-6, atol=1e-8)
    assert np.linalg.norm(expected["forces"]) > 0
    np.testing.assert_allclose(expected["virial"], -np.array(expected["stress"]) * atoms.get_volume())
