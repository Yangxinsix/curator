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
    settings = OmegaConf.create({"general": {"resources": {"cores": 1}}, "si": {"data_url": "stale.traj"}})
    tasks, info = workflow.select({"si": "simulate"}, ["run.pt"], {"si": pool}, settings, 1)
    labels = workflow.label(tasks, {"si": pool}, info, settings, 1)
    selected = OmegaConf.load(tasks["si"] / "select.yaml")
    assert selected.pool_set == pool and selected.data_url is None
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


def test_combined_writer_restarts_every_system_in_frame_order(plan):
    from ase import Atoms
    from hydra.utils import instantiate

    from curator.simulate.core.context import SimContext, load_atoms_or_traj

    job = {"simulator": {
        "init_traj": "seed.traj", "start_index": [0, 1],
        "callbacks": {"traj": {"path": "${run_path}/combined.traj", "per_system": False}},
    }}
    cfg, pool = plan(job, 0)
    writer = instantiate(next(cb for cb in cfg.simulator.callbacks if cb._target_.endswith(".TrajectoryWriter")))
    ctx = SimContext(atoms=[Atoms("H"), Atoms("O")], step=1)
    writer.on_sim_start(ctx)
    writer.on_step(ctx)
    ctx.step = 2
    ctx.atoms = [Atoms("He"), Atoms("Ni")]
    writer.on_step(ctx)
    writer.on_sim_end(ctx)
    restarted, _ = plan(job, 1)
    sim = restarted.simulator
    assert sim.init_traj == pool[0] and sim.start_index == [-2, -1]
    frames = load_atoms_or_traj(sim.init_traj, sim.start_index, all_frames=True)
    assert [a.get_chemical_formula() for a in frames] == ["He", "Ni"]
    job["simulator"]["image_index"] = 0
    assert plan(job, 2)[0].simulator.start_index == 0


def test_all_frames_can_be_read_without_guessing_a_combined_restart(plan):
    job = {"simulator": {"init_traj": ["a.traj", "b.traj"], "start_index": [None, 0]}}
    with pytest.raises(ValueError, match="explicit start_index"):
        plan(job, 0)
    job["simulator"]["callbacks"] = {"traj": {"per_system": False}}
    cfg, pool = plan(job, 0)
    assert cfg.simulator.start_index == [None, 0]
    with pytest.raises(ValueError, match="image_index"):
        plan(job, 1)
    job["simulator"]["image_index"] = [-3, -2, -1]
    restarted, _ = plan(job, 1)
    assert restarted.simulator.init_traj == pool[0]
    assert restarted.simulator.start_index == [-3, -2, -1]


@pytest.mark.parametrize(("sources", "starts", "count"), [
    ("a.traj", [0, 1], 2),
    (["a.traj", "b.traj"], [0], 2),
    (["a.traj", "b.traj"], [[0, 1], 0], 3),
    (["a.traj", "b.traj"], [None, 0], 2),
])
def test_batch_false_still_writes_each_selected_system(plan, sources, starts, count):
    cfg, pool = plan({"simulator": {"init_traj": sources, "start_index": starts, "batch": False}}, 0)
    assert pool[:-1] == [str(Path(cfg.run_path) / f"trajectory_sys{i}.traj") for i in range(count)]


def test_completed_trajectories_keep_numeric_system_order(plan):
    from curator.simulate.outputs import simulation_outputs

    cfg, pool = plan({"simulator": {"init_traj": "seed.traj", "start_index": list(range(12))}}, 0)
    for filename in reversed(pool[:-1]):
        Path(filename).touch()
    (Path(cfg.run_path) / "trajectory_sys1_extra.traj").touch()
    for start in (list(range(12)), None):
        cfg.simulator.batch = True
        cfg.simulator.start_index = start
        assert [str(v) for k, v in simulation_outputs(cfg) if k == "trajectories"] == pool[:-1]
