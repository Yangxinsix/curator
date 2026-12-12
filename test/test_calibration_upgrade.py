"""End-to-end conversion of full checkpoints without rewriting model weights."""
import json

import pytest
import torch
from ase import Atoms
from ase.calculators.singlepoint import SinglePointCalculator
from ase.io import write

from curator.commands.convert import convert_main
from curator.data import properties as p
from curator.layer import GlobalRescaleShift, GradientOutput
from curator.model.base import NeuralNetworkPotential
from curator.model.calibration_upgrade import upgrade_energy_scaling
from curator.utils import load_model


class PairEnergy(torch.nn.Module):
    cutoff = 1.5

    def __init__(self):
        super().__init__()
        self.k = torch.nn.Parameter(torch.tensor(0.5, dtype=torch.float64))

    def forward(self, data):
        data[p.energy] = (0.5 * self.k * data[p.edge_diff].square().sum()).reshape(1)
        return data


def potential():
    gradient = GradientOutput()
    scale = GlobalRescaleShift([p.HeadConfig(key=p.energy, scale_by=2.5, shift_by=0.1)])
    model = NeuralNetworkPotential(PairEnergy(), output_modules=[gradient, scale], model_outputs=[p.energy])
    model.set_energy_derivative_scaling(0)
    return model.double().eval()


def frames(tmp_path):
    path = tmp_path / "data.traj"
    pair = Atoms("HH", positions=[[0., 0., 0.], [1., 0., 0.]], cell=[4.] * 3, pbc=True)
    pair.calc = SinglePointCalculator(pair, energy=100., forces=[[100.] * 3] * 2, stress=[100.] * 6)
    molecule = Atoms("HH", positions=pair.positions)
    write(path, [pair, molecule])
    return path


@pytest.mark.parametrize("unversioned", [False, True])
def test_convert_scaling_preserves_file_parameters_and_requested_outputs(tmp_path, unversioned):
    pytest.importorskip("curator.native._neighbors")
    path = tmp_path / "old.ckpt"
    data = frames(tmp_path)
    model = potential()
    if unversioned:
        del model.energy_derivative_scaling_version
        torch.save(model, path)
    else:
        torch.save({
            "model": model,
            "state_dict": model.state_dict(),
            "energy_derivative_scaling_version": 0,
            "epoch": 7,
        }, path)
    original = path.read_bytes()
    argv = [str(path), "--upgrade-energy-scaling", "--comparison-data", str(data)]
    if unversioned:
        with pytest.warns(UserWarning, match="unversioned"):
            assert convert_main(argv) == 0
    else:
        assert convert_main(argv) == 0
    assert path.read_bytes() == original
    result = tmp_path / "old_scaling_v1.ckpt"
    upgraded = load_model(result, device="cpu")
    assert upgraded.energy_derivative_scaling_version == 1
    assert upgraded.model_outputs == model.model_outputs
    assert p.stress not in upgraded.output_modules[0].model_outputs
    for key, value in model.state_dict().items():
        torch.testing.assert_close(value, upgraded.state_dict()[key], atol=0., rtol=0.)
    if not unversioned:
        obj = torch.load(result, map_location="cpu", weights_only=False)
        assert obj["epoch"] == 7 and obj["energy_derivative_scaling_version"] == 1
        for key, value in model.state_dict().items():
            torch.testing.assert_close(value, obj["state_dict"][key], atol=0., rtol=0.)

    report = json.loads(result.with_suffix(".comparison.json").read_text())
    assert report["declared_checkpoint_scaling_version"] == (None if unversioned else 0)
    assert report["summary"]["energy"]["max_abs_delta"] == 0.
    assert report["summary"]["forces"]["max_abs_delta"] == pytest.approx(1.5)
    assert report["summary"]["stress"]["max_abs_delta"] == pytest.approx(1.5 / 64)
    assert report["summary"]["stress"]["count"] == 6
    assert abs(report["frames"][0]["forces"]["v0"]) == pytest.approx(1.)
    assert abs(report["frames"][0]["forces"]["v1"]) == pytest.approx(2.5)
    assert "stress_unavailable" in report["frames"][1]
    with pytest.raises(FileExistsError):
        convert_main(argv)


def test_conversion_requires_explicit_inputs_and_never_overwrites(tmp_path):
    path = tmp_path / "source.ckpt"
    torch.save({"state_dict": potential().state_dict()}, path)
    with pytest.raises(ValueError, match="comparison-data"):
        convert_main([str(path), "--upgrade-energy-scaling"])
    with pytest.raises(ValueError, match="only one"):
        convert_main([str(path), "--upgrade-energy-scaling", "--update"])
    with pytest.raises(ValueError, match="require"):
        convert_main([str(path), "--comparison-data", "unused"])
    with pytest.raises(FileExistsError):
        upgrade_energy_scaling(path, "unused", output_path=path)
    with pytest.raises(FileExistsError):
        upgrade_energy_scaling(path, "unused", report_path=path)
    with pytest.raises(TypeError, match="full Curator potential"):
        upgrade_energy_scaling(path, "unused")
    assert list(tmp_path.iterdir()) == [path]


def test_failed_comparison_leaves_no_artifacts(tmp_path):
    pytest.importorskip("curator.native._neighbors")
    path = tmp_path / "source.ckpt"
    torch.save(potential(), path)
    data = frames(tmp_path)
    with pytest.raises(ValueError, match="no frames"):
        upgrade_energy_scaling(path, f"{data}@0:0")
    assert set(tmp_path.iterdir()) == {path, data}
