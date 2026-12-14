"""An embedded ML-IAP interpreter should be able to unpickle an inference model alone."""

import os
import subprocess
import sys

from hydra.utils import get_class


def test_inference_imports_without_lightning():
    code = """
import sys
from curator.data import DataContext
from curator.model import NeuralNetworkPotential, Painn
from curator.layer import GradientOutput, PairwiseDistance
from curator.simulate.lammps_mliap_interface import LAMMPS_MLIAP

potential = NeuralNetworkPotential(Painn(1, 8, 4., num_basis=4), [PairwiseDistance()], [GradientOutput()])
adapter = LAMMPS_MLIAP(potential, ["Si"])
assert not {"pytorch_lightning", "lightning_fabric", "torchmetrics"}.intersection(sys.modules)
"""
    subprocess.run([sys.executable, "-c", code], check=True, timeout=60,
                   env=dict(os.environ, CUDA_VISIBLE_DEVICES=""))


def test_training_targets_are_still_available():
    from curator import data, model
    from curator.core.statistics import DataContext
    from curator.data.datamodule import AtomsDataModule
    from curator.model.lit_module import LitNNP

    assert data.DataContext is DataContext
    assert "AtomsDataModule" in dir(data) and "LitNNP" in dir(model)
    assert get_class("curator.data.AtomsDataModule") is AtomsDataModule
    assert get_class("curator.model.LitNNP") is get_class("curator.model.base.LitNNP") is LitNNP
