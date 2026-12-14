"""Mahalanobis injection, scoring and export need no MCP runtime."""
import pytest
import torch
from ase import Atoms
from ase.io import write

from curator.data import AseDataReader
from curator.data._uncertainty import collect_uncertainty_outputs
from curator.layer import GradientOutput, PairwiseDistance
from curator.layer.feature.distance import DistanceMetrics
from curator.model.base import NeuralNetworkPotential
from curator.model.painn import Painn
from curator.simulate.uncertainty.inject import inject_uncertainty


def _model():
    return NeuralNetworkPotential(
        representation=Painn(num_interactions=1, num_features=8, cutoff=3.0),
        input_modules=[PairwiseDistance()],
        output_modules=[GradientOutput()],
    ).eval()


@pytest.mark.parametrize("implementation,kernel", [
    ("scriptable", "local-gnn"), ("scriptable", "gnn"),
    ("native", "local-full-g"), ("native", "gnn"),
])
def test_injected_model_round_trip(tmp_path, implementation, kernel):
    model = _model()
    atoms = [Atoms("H2", positions=[[0, 0, 0], [r, 0, 0]]) for r in (0.8, 1.1, 1.5)]
    dataset = tmp_path / "sample.traj"
    write(dataset, atoms)
    sample = AseDataReader(3.0)(atoms[0])
    before = model(sample)
    spec = {"method": "mahalanobis", "dataset": str(dataset), "maha": {"kernel": kernel}}
    inject_uncertainty(model, spec, implementation=implementation)
    model.eval()
    assert model.state_dict()
    assert "maha_dist" in collect_uncertainty_outputs(model)[0]
    original = model(sample)
    torch.testing.assert_close(before["forces"], original["forces"])
    torch.testing.assert_close(before["energy"], original["energy"])
    assert torch.isfinite(original["maha_dist"]).all()
    expected = model.output_modules[-1].maha_dist[:1]
    torch.testing.assert_close(original["maha_dist"], expected, rtol=1e-4, atol=1e-4)
    if implementation == "scriptable":
        other = torch.jit.script(model)
    else:
        path = tmp_path / "model.pth"
        torch.save(model, path)
        other = torch.load(path, map_location="cpu", weights_only=False).eval()
    result = other(sample)
    for key in original:
        torch.testing.assert_close(result[key], original[key])


def test_failed_native_injection_leaves_no_hooks_or_scorer(tmp_path):
    model = _model()
    layers = list(model.output_modules)
    with pytest.raises((ValueError, FileNotFoundError, RuntimeError)):
        inject_uncertainty(model, {"method": "mahalanobis", "dataset": str(tmp_path / "missing.traj")})
    assert list(model.output_modules) == layers
    assert not any(module._forward_hooks for module in model.representation.modules())


def test_streamed_and_matrix_reference_distances_match():
    values = torch.tensor([[2., 4., 1.], [3., -5., 1.], [4., 4., 1.], [3., 7., 1.]])

    class Stats:
        def iter_kernel_features(self, kernel):
            yield values[:1]
            yield values[1:3]
            yield values[3:]

    matrix = DistanceMetrics()
    matrix.fit(values)
    streamed = DistanceMetrics()
    streamed.fit_from_stats_streaming(Stats(), "gnn")
    torch.testing.assert_close(streamed.reference_distances, matrix.reference_distances)
    torch.testing.assert_close(streamed.precision, matrix.precision)
