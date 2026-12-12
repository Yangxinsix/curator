import json
import logging
import os
import socket
from shutil import copy

from omegaconf import DictConfig, OmegaConf

from ..core.splits import split_list
from .common import configure_cli_logger, ensure_resolvers, log, log_logo, prepare_cli_environment, prepare_run_path


def _job_images(images, *, split_jobs, imgs_per_job, job_order):
    if split_jobs is not None and imgs_per_job is not None:
        raise ValueError("split_jobs and imgs_per_job are mutually exclusive")
    if split_jobs is None and imgs_per_job is None:
        return images
    if split_jobs is not None:
        jobs = split_list(images, split_jobs)
    else:
        jobs = split_list(images, imgs_per_job, by_chunk_size=True)
    if type(job_order) is not int or not 0 <= job_order < len(jobs):
        raise ValueError(f"job_order must be an integer in [0, {len(jobs)}), got {job_order!r}")
    return jobs[job_order]


def run_label_config(config: DictConfig):
    prepare_cli_environment()
    ensure_resolvers()
    from ase.db import connect
    from ase.io import Trajectory
    from hydra.utils import instantiate

    from ..data import read_trajectory
    from ..config_utils import command_config

    config = command_config(config, "label")
    prepare_run_path(config.run_path)

    configure_cli_logger(
        log,
        os.path.join(config.run_path, "labelling.log"),
        logging.Formatter("%(asctime)s - %(levelname)7s - %(message)s"),
        stream=True,
    )
    log_logo(log)
    OmegaConf.save(config, f"{config.run_path}/config.yaml", resolve=False)
    log.debug("Running on host: " + str(socket.gethostname()))

    if config.pool_set:
        images = read_trajectory(config.pool_set)
        indices = config.indices
        if config.al_info:
            with open(config.al_info) as handle:
                indices = json.load(handle)["selected"]
                log.debug(f"Labelling {len(indices)} active learning selected structures: {config.al_info}")
        elif indices is not None:
            log.debug(f"Labelling {len(indices)} selected structures: {config.indices}")
        images = [images[i] for i in indices] if indices is not None else [atoms for atoms in images]
    else:
        raise ValueError("pool_set is required for labeling.")

    if config.split_jobs is not None or config.imgs_per_job is not None:
        images = _job_images(images, split_jobs=config.split_jobs, imgs_per_job=config.imgs_per_job,
                             job_order=config.get("job_order"))
        log.debug(f"Rank {config.job_order}. Total structures: {len(images)}")

    database = os.path.join(config.run_path, "dft_structures.db")
    db = connect(database)
    db.metadata = {"path": database}
    annotator = instantiate(config.annotator)

    all_converged = []
    skipped = 0
    for i, atoms in enumerate(images):
        log.debug(f"Labeling structure {i}.")
        try:
            existing = db[i + 1]
        except KeyError:
            converged = annotator.annotate(atoms)
            db.write(atoms, converged=converged)
        else:
            if existing.toatoms() != atoms:
                raise ValueError(f"Structure {i} differs from {database}. Use a separate run_path.")
            if not existing.get("converged"):
                converged = annotator.annotate(atoms)
                db.update(id=i + 1, atoms=atoms, converged=converged)
                log.debug(f"Recomputing structure {i} converged: {converged}")
            else:
                converged = True
                skipped += 1
                log.debug(f"Structure {i} converged. Skipping...")
        all_converged.append(converged)

        if os.path.exists("OSZICAR") and (not os.path.exists(f"OSZICAR_{i}") or not converged):
            copy("OSZICAR", f"OSZICAR_{i}")
        if os.path.exists("vasp.out") and (not os.path.exists(f"vasp.out_{i}") or not converged):
            copy("vasp.out", f"vasp.out_{i}")

    appended = 0
    if config.datapath is not None:
        log.debug(f"Write atoms to {config.datapath}.")
        with Trajectory(config.datapath, "a") as total_dataset:
            for row in db.select(converged=True):
                if row.id > len(images) or row.get("stored"):
                    continue
                total_dataset.write(row.toatoms())
                db.update(id=row.id, stored=True)
                appended += 1
                log.debug(f"Write structure {row.id - 1} to <{config.datapath}>")

    if not all(all_converged):
        failed = [i for i, converged in enumerate(all_converged) if not converged]
        raise RuntimeError(f"Structures {failed} are not converged!")
    annotator.sweep()
    return {
        "count": len(images),
        "converged": len(images),
        "skipped": skipped,
        "appended": appended,
        "artifacts": {"database": database, "dataset": config.datapath if appended else None},
    }


from .hydra_entrypoints import label
