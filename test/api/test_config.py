import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
from hydra import compose, initialize_config_dir
from hydra.errors import ConfigCompositionException
from omegaconf import DictConfig, OmegaConf

from curator.api import prepare_config, resolve_config


@pytest.mark.parametrize(("command", "missing"), [
    ("train", ["data.datapath"]),
    ("tmptrain", ["data.datapath"]),
    ("evaluate", ["datapath", "model_path"]),
    ("select", ["model_path", "pool_set"]),
    ("simulate", ["model_path", "simulator.init_traj"]),
    ("label", ["pool_set"]),
])
def test_preview_is_not_validation(command, missing):
    preview = resolve_config(command)
    assert preview["command"] == command
    assert preview["ok"] and preview["status"] == "preview"
    assert preview["missing"] == missing
    assert preview["config"]["cfg"] is None
    json.dumps(preview, allow_nan=False)


def test_lightweight_composition_has_no_job_side_effects(tmp_path):
    subprocess.run([sys.executable, "-c", """
import os
import sys
from curator.api.config import COMMANDS, resolve_config
os.chdir(sys.argv[1])
for command in COMMANDS:
    resolve_config(command, overrides="run_path=unexpected")
assert not {"torch", "jax", "pytorch_lightning", "ase.calculators.vasp"} & sys.modules.keys()
""", str(tmp_path)], check=True)
    assert not list(tmp_path.iterdir())


def test_preview_inputs_and_overrides(tmp_path):
    source = tmp_path / "train.yaml"
    source.write_text("training_backend: jax\ndata:\n  train_path: a.traj\n  batch_size: 5\n")
    cfg = {"cfg": str(source), "data": {"batch_size": 7}, "trainer": {"max_epochs": 8}}
    preview = resolve_config(cfg=cfg, overrides=["data.batch_size=3", "run_path=out"])
    assert not preview["missing"]
    values = preview["config"]
    assert values["data"]["batch_size"] == 3
    assert values["data"]["train_path"] == "a.traj"
    assert values["trainer"]["max_epochs"] == 8
    assert values["trainer"]["default_root_dir"] == "out"
    assert values["device"] == "cpu" and values["deploy_model"] is False
    assert cfg["cfg"] == str(source) and cfg["data"]["batch_size"] == 7
    assert not resolve_config("select", {"data_url": "file:///a", "model_path": "x"})["missing"]


def test_prepared_config_is_self_contained(tmp_path):
    from curator.config_utils import command_config

    source = tmp_path / "train.yaml"
    source.write_text("cfg: missing-original.yaml\ntraining_backend: jax\ndata:\n  batch_size: 5\n")
    prepared = prepare_config("train", source, "data.batch_size=7")
    assert isinstance(prepared, DictConfig)
    assert prepared.cfg is None
    source.unlink()
    assert command_config(prepared, "train").data.batch_size == 7


def test_preview_accounts_for_explicit_calculator_and_split_jobs():
    simulator = {"init_traj": "a.traj", "callbacks": [
        {"_target_": "curator.simulate.callbacks.calc.CalculatorAssign",
         "calculator": {"_target_": "ase.calculators.emt.EMT"}},
    ]}
    assert not resolve_config("simulate", {"simulator": simulator})["missing"]
    label = {"pool_set": "a.traj", "split_jobs": 2}
    assert resolve_config("label", label)["missing"] == ["job_order"]
    assert not resolve_config("label", label, "job_order=0")["missing"]


def test_previews_restore_outer_hydra_context(tmp_path):
    (tmp_path / "outer.yaml").write_text("setting: original\n")
    with initialize_config_dir(config_dir=str(tmp_path), version_base=None):
        def preview(index):
            config = prepare_config("train", {"run_path": Path(str(index)), "trainer": {"callbacks": []}})
            assert config.trainer.callbacks == []
            return config.run_path

        with ThreadPoolExecutor(max_workers=3) as pool:
            assert list(pool.map(preview, range(3))) == ["0", "1", "2"]
        with pytest.raises(ConfigCompositionException):
            prepare_config("train", overrides="typo=true")
        assert compose(config_name="outer").setting == "original"


def test_programmatic_run_train_config_preserves_nested_values(tmp_path, monkeypatch):
    from curator.commands import train

    source = tmp_path / "train.yaml"
    source.write_text("data:\n  datapath: a.traj\n  batch_size: 5\ntrainer:\n  max_epochs: 2\n")
    cfg = OmegaConf.create({"cfg": str(source), "data": {"batch_size": 7}, "device": "cpu"})
    monkeypatch.setattr("curator.config_utils.prune_config_targets", lambda config: None)
    monkeypatch.setattr(train, "_torch_train", lambda config, temporary: config)
    result = train.run_train_config(cfg)
    assert result.data.batch_size == 7 and result.data.datapath == "a.traj"
    assert result.device == "cpu" and result.trainer.max_epochs == 2
    assert result.cfg is None and cfg.cfg == str(source)


def test_hydra_cli_replays_only_explicit_arguments(tmp_path):
    source = tmp_path / "train.yaml"
    source.write_text("device: cpu\ndata:\n  batch_size: 5\ntrainer:\n  max_epochs: 2\n")
    subprocess.run([sys.executable, "-c", """
import sys
from curator import config_utils
from curator.commands import train
config_utils.prune_config_targets = lambda config: None
observed = []
train._torch_train = lambda config, temporary: observed.append(config)
train.train()
result, = observed
assert result.cfg is None and result.device == "cpu"
assert result.data.batch_size == 7 and result.trainer.max_epochs == 2
""", f"cfg={source}", "data.batch_size=7", f"hydra.run.dir={tmp_path}"], check=True)


def test_invalid_config_arguments(tmp_path):
    with pytest.raises(ValueError, match="Unsupported command"):
        prepare_config("deploy")
    with pytest.raises(ValueError, match="training_backend"):
        prepare_config("label", {"training_backend": "jax"})
    with pytest.raises(ValueError, match="cfg"):
        prepare_config("train", overrides=["cfg=file.yaml"])
    with pytest.raises(TypeError, match="overrides"):
        prepare_config("train", overrides={"data.batch_size": 4})
    source = tmp_path / "invalid.yaml"
    source.write_text("- one\n- two\n")
    with pytest.raises(ValueError, match="YAML mapping"):
        prepare_config("train", source)


def test_reject_unused_training_section():
    with pytest.raises(ValueError, match="trainer.max_steps.*task.optimizer.lr"):
        resolve_config("train", {"training": {"max_steps": 3, "lr": 0.001}})
