"""JAX host datasets for a single domain or independent replay and training domains."""

from dataclasses import dataclass

import numpy as np

from curator.core.bucketing import domain_settings
from .cache import statistics_path
from .frames import Frame, read_frames, statistics, species_number
from .sources import dataset_sha256, open_sources, paths


@dataclass
class DomainData:
    name: str
    index: int
    weight: float
    train: list[Frame]
    validation: list[Frame]
    splits: dict
    topology: dict
    dataset_sha256: str
    statistics: dict
    calibration: dict
    species: list[int]
    avg_num_neighbors: float
    config: dict


def sqlite_frames(path, indices, cutoff=5., max_neighbors=None):
    """Read offline teacher labels in requested order, including repeated ids."""
    frames, _ = read_frames(path, cutoff, max_neighbors, indices=indices)
    return frames["evaluation"]


def domain_configs(data):
    """Expand shared settings and per-domain overrides in Curator replay-first order."""
    source = data.get("datapath")
    weights = data.get("domain_weights") or {}
    if not isinstance(source, dict):
        source = {"default": source}
    if not source:
        raise ValueError("data.datapath requires at least one domain")
    if not isinstance(weights, dict) or set(weights) - set(source):
        raise ValueError("data.domain_weights must map existing domains to weights")
    shared = {k: v for k, v in data.items() if k not in ("datapath", "domain_weights")}
    configs = {}
    for name in sorted(source, key=lambda key: not str(key).lower().startswith("replay")):
        if not isinstance(name, str) or not name:
            raise ValueError("Domain names must be nonempty strings")
        entry = source[name]
        config = domain_settings(shared, entry if isinstance(entry, dict) else {"datapath": entry})
        weight = float(config.get("weight", weights.get(name, 1.)))
        if not np.isfinite(weight) or weight < 0:
            raise ValueError(f"Domain weight for {name} must be finite and nonnegative")
        config["weight"] = weight
        if config.get("cache_topology") and not config.get("cache_dir"):
            raise ValueError("data.cache_topology requires data.cache_dir")
        if config.get("datapath") is not None:
            if any(config.get(k) is not None for k in ("train_path", "val_path", "test_path")):
                raise ValueError(f"Domain {name} must use either datapath or separate split paths")
            paths(config["datapath"])
        else:
            if not config.get("train_path") or not config.get("val_path"):
                raise ValueError(f"Domain {name} requires datapath or both train_path and val_path")
            if config.get("split_file"):
                raise ValueError("split_file requires datapath")
        configs[name] = config
    return configs


def _read_domain(config, name, index, seed, topology):
    options = dict(domain_id=index, domain_weight=config["weight"], domain_name=name,
                   cache_dir=config.get("cache_dir"), cache_topology=config.get("cache_topology", False),
                   **topology)
    if config.get("datapath") is not None:
        source = config["datapath"]
        split_seed = config.get("split_seed")
        split_options = dict(
            split_file=config.get("split_file"), seed=seed if split_seed is None else split_seed,
            mode=config.get("train_val_split", "random"), num_train=config.get("num_train", .9),
            num_val=config.get("num_val", .1), num_test=config.get("num_test"),
        )
        digest = dataset_sha256(source)
        frames, splits = read_frames(source, **options, split_options=split_options, source_digest=digest)
        return frames, splits, digest

    sources = {"train": config["train_path"], "validation": config["val_path"], "test": config.get("test_path")}
    digest = dataset_sha256(sources)
    frames, splits = {}, {"test": []}
    for name, source in sources.items():
        if source is None:
            continue
        if name == "test":
            with open_sources(source) as (size, _):
                splits[name] = list(range(size))
            continue
        loaded, ids = read_frames(source, **options, source_digest=digest, split_name=name)
        frames[name], splits[name] = loaded["evaluation"], ids["evaluation"]
        if not frames[name]:
            raise ValueError(f"Empty {name} data")
    return frames, splits, digest


def training_domains(data, seed=3407):
    """Build each domain's ordered frames, split metadata and training-only context."""
    domains = {}
    for i, (name, config) in enumerate(domain_configs(data).items()):
        topology = dict(cutoff=config.get("cutoff", 5.), max_neighbors=config.get("max_neighbors"))
        frames, splits, digest = _read_domain(config, name, i, seed, topology)
        cache = None
        if config.get("cache_dir"):
            cache = statistics_path(config["cache_dir"], digest, splits["train"], name, topology)
        calibration, stats = statistics(
            frames["train"], normalize=config.get("normalization", True),
            scale_forces=config.get("scale_forces", True),
            atomic_energies=config.get("atomic_energies"), cache=cache,
        )
        species = config.get("species")
        if species in (None, "auto"):
            species = stats["species"]
        else:
            species = sorted({species_number(key) for key in species})
            if not set(stats["species"]).issubset(species):
                raise ValueError(f"data.species excludes training elements from domain {name}")
        avg = config.get("avg_num_neighbors")
        if avg in (None, "auto"):
            avg = stats["n_edges"] / stats["n_atoms"]
        if not np.isfinite(float(avg)) or float(avg) < 0:
            raise ValueError(f"Invalid avg_num_neighbors for {name}")
        domains[name] = DomainData(
            name=name, index=i, weight=config["weight"], train=frames["train"],
            validation=frames["validation"], splits=splits, topology=topology,
            dataset_sha256=digest, statistics=stats, calibration=calibration,
            species=species, avg_num_neighbors=float(avg), config=config,
        )
    return domains
