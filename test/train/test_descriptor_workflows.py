"""Exercise variable-size training, checkpoint inference and LAMMPS export together."""

import numpy as np
import pytest
from ase import Atoms
from ase.calculators.singlepoint import SinglePointCalculator
from ase.io import write

from curator import api
from curator.simulate.lammps_package import read_manifest


@pytest.mark.parametrize("family", ["ace", "cace", "dpa4c", "dpa4c_small"])
def test_descriptor_training_to_lammps(tmp_path, family):
    frames = []
    for index, n_atoms in enumerate((2, 3, 4, 2, 3, 4)):
        t = np.arange(n_atoms)
        xyz = np.column_stack((t * (.85 + .01 * index), np.sin(t), np.cos(t)))
        xyz -= xyz.mean(axis=0)
        atoms = Atoms(numbers=np.where(t % 2, 8, 14), positions=xyz)
        atoms.calc = SinglePointCalculator(atoms, energy=float(np.square(xyz).sum() / 2), forces=-xyz)
        frames.append(atoms)
    source = tmp_path / "frames.traj"
    write(source, frames)
    result = api.train({
        "run_path": str(tmp_path / "run"), "device": "cpu", "deploy_model": False,
        "data": {
            "datapath": str(source), "num_train": 4, "num_val": 2, "train_val_split": "sequential",
            "batch_size": 2, "num_workers": 0, "batching": "auto",
        },
        "trainer": {
            "accelerator": "cpu", "devices": 1, "max_epochs": 1, "enable_progress_bar": False,
            "enable_model_summary": False, "num_sanity_val_steps": 0, "logger": False,
        },
    }, overrides=[f"model/representation={family}"])
    assert result["training"]["progress"]["updates"] == 2
    assert result["bucketing"]["mode"] == "auto"
    checkpoint = result["best_checkpoint"]
    predictions = api.predict(checkpoint, source, limit=2)["predictions"]
    assert len(predictions) == 2
    for prediction, atoms in zip(predictions, frames):
        assert np.isfinite(prediction["energy"])
        assert np.shape(prediction["forces"]) == (len(atoms), 3)
        assert np.isfinite(prediction["forces"]).all()

    backend = "native_cuda"
    if family == "dpa4c_small":
        with pytest.raises(ValueError, match="supports only Nano"):
            api.deploy(checkpoint, format="lammps", backend=backend, out=tmp_path / "unsupported")
        backend = "torchscript"
    package = api.deploy(checkpoint, format="lammps", backend=backend, out=tmp_path / "package")
    manifest = read_manifest(package["artifacts"]["model"])
    assert manifest["backend"] == backend
    assert manifest["family"] == family.removesuffix("_small")
    assert manifest["species"] == ["O", "Si"]
    if backend == "native_cuda":
        assert manifest["fallback"]["backend"] == "mliap"
