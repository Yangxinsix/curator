import subprocess
import sys

import pytest
from omegaconf import OmegaConf

from curator.config_utils import read_user_config


def test_jax_config_no_torch_or_runtime_imports():
    subprocess.run([sys.executable, "-c", """
import sys
from curator.commands.hydra_entrypoints import train
from curator.commands.evaluate import evaluate_main
from curator.config_utils import read_user_config
cfg = read_user_config(overrides="training_backend=jax")
assert (cfg.device, cfg.deploy_model) == ("cpu", False)
assert cfg.model.representation.num_features == 128
assert not {"jax", "torch", "pytorch_lightning"} & sys.modules.keys()
"""], check=True)


def test_legacy_config_and_cli_precedence(tmp_path):
    from curator.utils import read_user_config as legacy
    assert legacy is read_user_config
    file = tmp_path / "train.yaml"
    OmegaConf.save(OmegaConf.create({
        "data": {"datapath": "it's a: path.traj", "batch_size": 17, "heads": ["energy", "test"]},
        "trainer": {"max_epochs": 8}, "task": {"loss_weights": {"energy": 2.5}},
    }), file)
    cfg = legacy(file, overrides=["data.heads=[energy]", "data.batch_size=2"])
    assert cfg.device == "cuda" and cfg.training_backend == "torch" and cfg.deploy_model
    assert cfg.data.batch_size == 2 and cfg.data.heads == ["energy"]
    assert cfg.data.datapath == "it's a: path.traj"
    assert cfg.task.outputs[0].loss_weight == 2.5
    assert cfg.trainer.max_epochs == 8 and cfg.task.optimizer.lr == 0.0005


def test_backend_and_wrapper_are_independent():
    cfg = read_user_config({"training_backend": "jax", "deploy_model": True,
                            "wrapper": {"backend": "cueq"},
                            "jax": {"buckets": [{"graphs": 3, "atoms": 64, "edges": 2560}]}})
    assert cfg.deploy_model and cfg.wrapper.backend == "cueq"
    assert cfg.jax.buckets[0].edges == 2560
    with pytest.raises(ValueError, match="training_backend"):
        read_user_config(overrides=["training_backend=cueq"])


def test_only_requested_derivatives_require_differentiable_edges():
    from curator.layer import GradientOutput, PairwiseDistance
    from curator.model import NeuralNetworkPotential, Painn

    automatic = PairwiseDistance()
    explicit = PairwiseDistance(compute_forces=True)
    model = NeuralNetworkPotential(Painn(1, 8, 5.), [automatic, explicit])
    assert not automatic.compute_forces and explicit.compute_forces
    model.output_modules.append(GradientOutput(model_outputs=["stress"]))
    assert automatic.compute_forces
    model.set_energy_derivative_scaling(0)
    assert automatic.compute_forces


@pytest.mark.parametrize("backend", ["torch", "jax"])
def test_evaluate_cli_shares_resolved_config(tmp_path, monkeypatch, backend):
    import importlib
    command = importlib.import_module("curator.commands.evaluate")
    received = []
    monkeypatch.setattr(command, "run_evaluate_config", received.append)
    out = str(tmp_path / "directory with a space")
    command.evaluate_main(["--training-backend", backend, "--device=cpu", "-m", "saved.ckpt",
                           "-d", "batch.traj", "--out", out, "--batch-size", "3",
                           "--num-workers", "2", "--save-data", "--no-plot"])
    cfg, = received
    assert cfg.training_backend == backend
    assert cfg.model_path == ["saved.ckpt"] and cfg.datapath == ["batch.traj"]
    assert cfg.run_path == cfg.evaluator.output_dir == out
    assert cfg.device == cfg.evaluator.device == "cpu"
    assert cfg.evaluator.save_data and not cfg.evaluator.plot_figure
    assert cfg.evaluator.batch_size == 3 and cfg.evaluator.num_workers == 2
