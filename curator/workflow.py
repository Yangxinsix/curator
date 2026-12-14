#!/usr/bin/env python3
from myqueue.workflow import run
from myqueue.task import Task
from typing import Optional, Dict, Tuple, Final, Union
from omegaconf import DictConfig, ListConfig, OmegaConf
from curator.config_utils import read_user_config, register_resolvers
from curator.simulate.outputs import simulation_outputs, trajectory_system_count
from pathlib import Path

register_resolvers()

# TODO: manage restart all job

# paths for jobs
train_path: Final = 'train'
simulate_path: Final = 'simulate'
select_path: Final = 'select'
label_path: Final = 'label'

# keys inferred in workflow: model_path, init_traj, pool_set, al_info, start_index
# user specified arguments that can be different from worflow defaults: read_traj (init_traj), image_index (start_index)

path_set = set([
    'run_path', 
    'datapath',
    'train_path',
    'val_path',
    'test_path',
    'model_path',
    'load_model',       # used to load specific model but not model trained in workflow
    'init_traj',
    'read_traj',        # used to load specific initial trajectory but not trajectory generated in workflow
])

def resolve_paths(config: Union[DictConfig, dict], base_dir='.', path_set=path_set):
    # Task-local interpolations (e.g. outputs under run_path) are
    # resolved only after each iteration's directory has been assigned.
    items = config.items_ex(resolve=False) if isinstance(config, DictConfig) else config.items()
    for key, value in items:
        if key in path_set:
            value = config[key]
            if isinstance(value, str):
                abs_path = Path(base_dir) / value
                config[key] = str(abs_path.resolve())
            elif isinstance(value, (list, tuple, ListConfig)):
                config[key] = [str((Path(base_dir) / item).resolve()) if isinstance(item, str) else item
                               for item in value]
        elif isinstance(value, (dict, DictConfig)):
            resolve_paths(value, base_dir, path_set)

def train(
    deps: list[Task],
    config: DictConfig,
    iteration: Optional[int] = 0,
) -> Tuple[list[str], list[Task]]:
    ''' 
    Runs a train task for each model in the ensemble.
    This is done through the three steps for each model:
        - Create a new directory 
        - Save user_cfg file
        - Run task
    '''
    tasks = []
    model_paths = []              # collect models for simulation and active learning
    arguments = ['cfg=train.yaml']
    config = config.copy()

    # get general keys
    general = config.pop('general')

    # load multiple models
    for i, (name, job_config) in enumerate(config.items()):
        # define start_iteration:
        start_iteration = job_config.pop('start_iteration', 0)
        if iteration >= start_iteration:
            # load parameters, create run directory, and save user_cfg file
            job_config = OmegaConf.merge(general, job_config)
            cfg = read_user_config(job_config, config_name='train.yaml')
            if "defaults" in job_config:
                cfg.defaults = job_config.defaults   # here cfg has no defaults list
            run_path = Path(train_path) / f'iter_{iteration}' / name
            run_path.mkdir(parents=True, exist_ok=True)
            cfg.run_path = str(run_path.resolve())
            model_paths.append(cfg.run_path + '/model_path')
            # parse node resources
            job_resources = cfg.pop('resources')

            # TODO: load old model
            if iteration > start_iteration:
                load_model = cfg.pop('load_model', True)           # load_specific model
                if isinstance(load_model, bool):
                    if load_model:
                        model_path = Path(train_path) / f'iter_{iteration-1}' / name / 'model_path'
                        model_path = str(model_path.resolve())
                    else:
                        model_path = None
                elif load_model is None:
                    model_path = None
                elif isinstance(load_model, str):
                    model_path = load_model
                else:
                    raise ValueError("Invalid value for load_model!")
                
                cfg.model_path = model_path

            # save config file
            OmegaConf.save(cfg, run_path / 'train.yaml', resolve=False)

            tasks.append(run(
                shell='curator-train',
                deps=deps,
                args=arguments,
                folder=run_path,
                name='train',
                **job_resources,
            ))
    return tasks, model_paths


def _simulation_files(cfg):
    """Keep selection and labeling in the same frame order across files."""
    pool, warnings, restart = [], [], []
    for key, path in simulation_outputs(cfg, planning=True):
        if key in ("pool_set", "trajectories"):
            target = pool
        elif key == "uncertain_set":
            target = warnings
        elif key == "restart_source":
            target = restart
        else:
            continue
        target.append(str((Path(cfg.run_path) / path).resolve()))
    # An earlier iteration can predate the engine/callback output schema.
    if not pool and cfg.simulator.get("out_traj"):
        pool.append(str((Path(cfg.run_path) / cfg.simulator.out_traj).resolve()))
    if not pool:
        raise ValueError("Workflow simulations need an engine pool_set or a TrajectoryWriter.")
    # Warning frames are selection candidates only. Continue from the
    # regular trajectory when the engine has no separate restart file.
    source = restart or pool
    return list(dict.fromkeys(pool + warnings)), source[0] if len(source) == 1 else source


def _restart_index(previous, source):
    """A combined writer appends a full group of systems on each callback."""
    simulator = previous.simulator
    engine_outputs = (simulator.get("engine") or {}).get("outputs") or {}
    combined = any(
        callback.get("_target_", "").split(".")[-1] == "TrajectoryWriter" and not callback.get("per_system")
        for callback in simulator.get("callbacks") or []
    )
    if engine_outputs.get("restart_source") or not combined:
        return -1
    if isinstance(source, list):
        raise ValueError("Multiple trajectory writers include a combined file. Set simulator.read_traj and image_index.")
    count = trajectory_system_count(simulator)
    if count is None:
        raise ValueError(
            "Cannot infer the system count for a combined trajectory restart. "
            "Set simulator.image_index to the final indices (e.g. [-2, -1] for two systems) "
            "or provide simulator.read_traj for the next round."
        )
    return -1 if count == 1 else list(range(-count, 0))


def simulate(
    deps: list[Task],
    model_path: list[str],
    config: DictConfig,
    iteration: Optional[int] = 0,
) -> Tuple[Dict[str, Task], Dict[str, list[str]]]:
    ''' 
    Runs a simulate task for each model in the ensemble.
    This is done through the three steps for each model:
        - Create a new directory 
        - Save user_cfg file
        - Run task
    '''
    tasks = {}
    pool_path = {}                       # collect pool data set for active learning selection
    arguments = ['cfg=simulate.yaml']
    config = config.copy()

    # get general keys
    general = config.pop('general')

    # run multiple simulations
    for name, job_config in config.items():
        start_iteration = job_config.pop('start_iteration', 0)
        if iteration >= start_iteration:
            # load parameters, create run directory, and save user_cfg file
            job_config = OmegaConf.merge(general, job_config)
            # These workflow controls are not Simulator constructor arguments.
            # Consume them before Hydra prunes unknown target fields.
            sim = job_config.get("simulator")
            options = sim if isinstance(sim, DictConfig) else {}
            read_traj = options.pop("read_traj", None)
            explicit_index = "image_index" in options
            image_index = options.pop("image_index", -1)
            cfg = read_user_config(job_config, config_name='simulate.yaml')
            if "defaults" in job_config:
                cfg.defaults = job_config.defaults   # here cfg has no defaults list
            run_path = Path(simulate_path) / f'iter_{iteration}' / name
            run_path.mkdir(parents=True, exist_ok=True)
            cfg.run_path = str(run_path.resolve())

            # parse node resources
            job_resources = cfg.pop('resources')

            cfg.model_path = model_path
            if iteration > start_iteration:
                if read_traj is None:
                    previous = Path(simulate_path) / f"iter_{iteration - 1}" / name
                    snapshot = previous / "simulate.yaml"
                    # Resolve the previous job's actual output paths, including
                    # custom restart sources and per-system callback filenames.
                    prior = OmegaConf.load(snapshot) if snapshot.is_file() else cfg.copy()
                    prior.run_path = str(previous.resolve())
                    _, read_traj = _simulation_files(prior)
                    if not explicit_index:
                        image_index = _restart_index(prior, read_traj)
                cfg.simulator.init_traj = read_traj
                cfg.simulator.start_index = image_index

            pool_path[name], _ = _simulation_files(cfg)

            OmegaConf.save(cfg, run_path / 'simulate.yaml', resolve=False)

            tasks[name] = run(
                shell='curator-simulate',
                deps=deps,
                args=arguments,
                folder=run_path,
                name=name,
                **job_resources,
            )
    return tasks, pool_path

def select(
    deps: Dict[str, Task],
    model_path: list[str],
    pool_path: Dict[str, list[str]],
    config: DictConfig,
    iteration: Optional[int] = 0,
) -> Tuple[Dict[str, Task], Dict[str, str]]:
    ''' 
    Runs a select task for each model in the ensemble.
    This is done through the three steps for each model:
        - Create a new directory 
        - Save user_cfg file
        - Run task
    '''
    tasks = {}
    al_info = {}
    arguments = ['cfg=select.yaml']
    config = config.copy()

    # get general keys
    general = config.pop('general')

    # selection for multiple systems
    for name, job_config in config.items():
        start_iteration = job_config.pop('start_iteration', 0)
        if iteration >= start_iteration:
            # load parameters, create run directory, and save user_cfg file
            job_config = OmegaConf.merge(general, job_config)
            cfg = read_user_config(job_config, config_name='select.yaml')
            if "defaults" in job_config:
                cfg.defaults = job_config.defaults   # here cfg has no defaults list
            run_path = Path(select_path) / f'iter_{iteration}' / name
            run_path.mkdir(parents=True, exist_ok=True)
            cfg.run_path = str(run_path.resolve())

            # parse node resources
            job_resources = cfg.pop('resources')

            # TODO: load old model and get pool_set and al_info
            cfg.model_path = model_path
            cfg.pool_set = pool_path[name]
            # A stale standalone data_url takes priority over pool_set in the CLI.
            # The labels must use exactly the pool whose indices were selected.
            cfg.data_url = None
            al_info[name] = cfg.run_path + '/selected.json'

            OmegaConf.save(cfg, run_path / 'select.yaml', resolve=False)

            tasks[name] = run(
                shell='curator-select',
                deps=[deps[name]],
                args=arguments,
                folder=run_path,
                name=name,
                **job_resources,
            )
    return tasks, al_info

def label(
    deps: Dict[str, Task],
    pool_path: Dict[str, list[str]],
    al_info: Dict[str, str],
    config: DictConfig,
    iteration: Optional[int] = 0,
) -> list[Task]:
    ''' 
    Runs a label task for each model in the ensemble.
    This is done through the three steps for each model:
        - Create a new directory 
        - Save user_cfg file
        - Run task
    '''
    tasks = []
    arguments = ['cfg=label.yaml']
    config = config.copy()

    # get general keys
    general = config.pop('general')

    # selection for multiple systems
    for name, job_config in config.items():
        start_iteration = job_config.pop('start_iteration', 0)
        if iteration >= start_iteration:
            # load parameters, create run directory, and save user_cfg file
            job_config = OmegaConf.merge(general, job_config)
            cfg = read_user_config(job_config, config_name='label.yaml')
            if "defaults" in job_config:
                cfg.defaults = job_config.defaults   # here cfg has no defaults list

            # parse node resources
            job_resources = cfg.pop('resources')

            # TODO: get atoms that need to be labelled, possibly overall datapath in training
            cfg.pool_set = pool_path[name]
            cfg.al_info = al_info[name]

            # split jobs if needed
            if cfg.split_jobs is not None:
                for i in range(cfg.split_jobs):
                    run_path = Path(label_path) / f'iter_{iteration}' / name / f'{i}'
                    run_path.mkdir(parents=True, exist_ok=True)
                    cfg.job_order = i
                    cfg.run_path = str(run_path.resolve())
                    OmegaConf.save(cfg, run_path / 'label.yaml', resolve=False)
                    tasks.append(run(
                        shell='curator-label',
                        deps=[deps[name]],
                        args=arguments,
                        folder=run_path,
                        name=name,
                        **job_resources,
                    ))
            else:
                run_path = Path(label_path) / f'iter_{iteration}' / name
                run_path.mkdir(parents=True, exist_ok=True)
                cfg.run_path = str(run_path.resolve())
                OmegaConf.save(cfg, run_path / 'label.yaml', resolve=False)
                tasks.append(run(
                    shell='curator-label',
                    deps=[deps[name]],
                    args=arguments,
                    folder=run_path,
                    name=name,
                    **job_resources,
                ))
    return tasks


def workflow(cfg='user_cfg.yaml'):
    cfg = OmegaConf.load(cfg)
    resolve_paths(cfg, base_dir=cfg.get('run_path', '.'))
    label_tasks = []

    for iteration in range(10):
        train_tasks, model_path = train(deps=label_tasks, config=cfg.train, iteration=iteration)

        simulate_tasks, pool_path = simulate(deps=train_tasks, model_path=model_path, config=cfg.simulate, iteration=iteration)

        select_tasks, al_info = select(deps=simulate_tasks, model_path=model_path, pool_path=pool_path, config=cfg.select, iteration=iteration)

        label_tasks = label(deps=select_tasks, pool_path=pool_path, al_info=al_info, config=cfg.label, iteration=iteration)
