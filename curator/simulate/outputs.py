"""Locate simulation artifacts for in-process execution and queued workflows."""
from glob import escape, glob
from pathlib import Path

from omegaconf import ListConfig


_SEQUENCES = (list, tuple, ListConfig)


def trajectory_system_count(simulator):
    """Mirror load_atoms_or_traj without opening a future queue job's input."""
    sources = simulator.get("init_traj")
    start = simulator.get("start_index")
    n_sources = len(sources) if isinstance(sources, _SEQUENCES) else 1
    indices = list(start) if isinstance(start, _SEQUENCES) else None
    if not n_sources or indices == []:
        raise ValueError("init_traj and start_index lists must be nonempty.")
    batch = simulator.get("batch")
    if batch is None:
        batch = n_sources > 1 or len(indices or []) > 1

    # batch controls whether a missing index reads all frames or a random
    # frame. Explicit indices and multiple sources always yield all entries.
    if indices is None:
        return None if batch and start is None else n_sources
    if n_sources == 1:
        if None in indices:
            raise ValueError("Use start_index: null with batch=true to read every frame of one input.")
        return len(indices)
    if len(indices) == 1:
        indices *= n_sources
    if len(indices) != n_sources:
        raise ValueError("Provide one start_index per init_traj source or one value to broadcast.")
    if batch and None in indices:
        return None
    return sum(len(i) if isinstance(i, _SEQUENCES) else 1 for i in indices)


def _trajectory_paths(simulator, callback, planning):
    path = callback.path
    if not callback.get("per_system"):
        yield Path(path)
        return

    if "{i}" not in path:
        base = Path(path)
        path = str(base.with_name(base.stem + "_sys{i}" + (base.suffix or ".traj")))
    count = trajectory_system_count(simulator)
    if count is not None:
        for index in range(count):
            yield Path(path.format(i=index))
    elif planning:
        raise ValueError(
            "Batched workflow trajectories need explicit start_index values for every input "
            "or a combined TrajectoryWriter with per_system=false to read all frames."
        )
    else:
        # All-frame runs have no known size. Sort actual system IDs so that
        # IDs 10 and 11 follow 9, keeping frame and anchor indices stable.
        prefix, _, suffix = path.partition("{i}")
        found = []
        for name in glob(escape(path).replace("{i}", "[0-9]*")):
            index = name.removeprefix(prefix).removesuffix(suffix)
            if index.isdecimal():
                found.append((int(index), Path(name)))
        for _, filename in sorted(found):
            yield filename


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
