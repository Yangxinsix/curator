"""Check the queue plan without submitting jobs to a cluster."""
from pathlib import Path

import pytest
from omegaconf import OmegaConf

import curator.workflow as workflow
from curator.config_utils import read_user_config


@pytest.fixture
def plan(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(workflow, "run", lambda **job: job["folder"])

    def submit(job, iteration):
        cfg = OmegaConf.create({"general": {"resources": {"cores": 1}}, "si": job})
        tasks, pools = workflow.simulate([], ["model.json"], cfg, iteration)
        snapshot = tasks["si"] / "simulate.yaml"
        return read_user_config(snapshot, config_name="simulate.yaml"), pools["si"]

    return submit


def test_resolve_list_paths_for_yaml_and_python(tmp_path):
    data = {"train_path": ["a", "b"], "nested": {"load_model": False},
            "outputs": {"restart_source": "${run_path}/state.traj"}}
    cfg = OmegaConf.create(data)
    for value in (data, cfg):
        workflow.resolve_paths(value, tmp_path)
        assert list(value["train_path"]) == [str(tmp_path / name) for name in ("a", "b")]
        assert value["nested"]["load_model"] is False
    assert OmegaConf.is_interpolation(cfg.outputs, "restart_source")
    cfg = OmegaConf.create({"root": str(tmp_path), "init_traj": "${root}/start.traj"})
    workflow.resolve_paths(cfg, tmp_path)
    assert cfg.init_traj == str(tmp_path / "start.traj")


def test_lammps_queues_selection_and_labeling_in_the_same_order(tmp_path, plan):
    job = {"defaults": [{"simulator": "lammps"}], "simulator": {"init_traj": "seed.traj"},
           "outputs": {"restart_source": "${run_path}/saved.traj"}}
    initial, _ = plan(job, 0)
    job["outputs"] = {"restart_source": "${run_path}/other.traj"}
    cfg, pool = plan(job, 1)
    assert cfg.simulator.init_traj == initial.outputs.restart_source
    assert cfg.simulator.start_index == -1
    assert pool == [cfg.outputs.pool_set, cfg.outputs.uncertain_set]
    settings = OmegaConf.create({"general": {"resources": {"cores": 1}}, "si": {}})
    tasks, info = workflow.select({"si": "simulate"}, ["run.pt"], {"si": pool}, settings, 1)
    labels = workflow.label(tasks, {"si": pool}, info, settings, 1)
    assert OmegaConf.load(tasks["si"] / "select.yaml").pool_set == pool
    saved = OmegaConf.load(labels[0] / "label.yaml")
    assert saved.pool_set == pool and saved.al_info == info["si"]


def test_restart_override_and_optional_warnings(plan):
    job = {"defaults": [{"simulator": "lammps"}],
           "simulator": {"read_traj": "external.traj", "image_index": 4},
           "outputs": {"uncertain_set": None}}
    cfg, pool = plan(job, 2)
    assert cfg.simulator.init_traj == "external.traj"
    assert cfg.simulator.start_index == 4
    assert "read_traj" not in cfg.simulator and "image_index" not in cfg.simulator
    assert pool == [cfg.outputs.pool_set]


def test_per_system_trajectory_names_are_known_before_submission(plan):
    job = {"simulator": {"init_traj": "both.traj", "start_index": [0, 1]}}
    cfg, pool = plan(job, 0)
    paths = [str(Path(cfg.run_path) / f"trajectory_sys{i}.traj") for i in range(2)]
    assert pool == [*paths, cfg.outputs.uncertain_set]
    restarted, _ = plan(job, 1)
    assert restarted.simulator.init_traj == paths
    assert restarted.simulator.start_index == -1


def test_indeterminate_batch_does_not_schedule_missing_files(plan):
    job = {"simulator": {"init_traj": ["a.traj", "b.traj"]}}
    with pytest.raises(ValueError, match="explicit start_index"):
        plan(job, 0)
