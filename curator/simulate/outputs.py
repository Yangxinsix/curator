"""Locate simulation artifacts for in-process execution and queued workflows."""
from glob import escape, glob
from pathlib import Path

from omegaconf import ListConfig


def _trajectory_paths(simulator, callback, planning):
    path = callback.path
    if not callback.get("per_system"):
        yield Path(path)
        return

    if "{i}" not in path:
        base = Path(path)
        path = str(base.with_name(base.stem + "_sys{i}" + (base.suffix or ".traj")))
    start = simulator.get("start_index")
    sizes = [len(v) if isinstance(v, (list, tuple, ListConfig)) else 1
             for v in (simulator.get("init_traj"), start)]
    batch = simulator.get("batch")
    if batch is None:
        batch = max(sizes) > 1
    if not batch:
        yield Path(path.format(i=0))
    elif planning:
        # Without an index, a batch can include every frame of an input
        # trajectory. A queued simulation may have no files to count yet.
        if start is None:
            raise ValueError(
                "Batched workflow trajectories need explicit start_index values "
                "or a combined TrajectoryWriter with per_system=false."
            )
        for index in range(max(sizes)):
            yield Path(path.format(i=index))
    else:
        for name in sorted(glob(escape(path).replace("{i}", "[0-9]*"))):
            yield Path(name)


def simulation_outputs(config, *, planning=False):
    """Include callback paths such as trajectory_sys{i}.traj, even for one system."""
    root = Path(config.run_path)
    yield "config", root / "config.yaml"
    yield "log", root / "simulation.log"
    simulator = config.simulator
    engine = simulator.get("engine") or {}
    if engine.get("outputs"):
        for key, path in engine.outputs.items():
            if path and key != "raw_dir":
                yield key, root / path
    for callback in simulator.get("callbacks") or []:
        target = callback.get("_target_", "").split(".")[-1]
        if target == "TrajectoryWriter":
            for path in _trajectory_paths(simulator, callback, planning):
                yield "trajectories", path
        elif target == "SimulationSummaryWriter":
            yield "summary", Path(callback.get("path", "simulation_summary.json"))
        elif target in ("ThermoWithUncertainty", "MDLogger", "TorchSimThermoLogger"):
            default = None if target == "TorchSimThermoLogger" else "warning_struct.traj"
            save_path = callback.get("save_path", default)
            if save_path:
                yield "uncertain_set", Path(save_path)
