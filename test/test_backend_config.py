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
