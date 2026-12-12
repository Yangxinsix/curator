import pytorch_lightning as pl
import torch
from typing import Union, Optional, List, Dict, Callable, Tuple, Literal
from dataclasses import replace
from ._replay import ReplayLoader, WorkerSeedLoader
from ._transform import Transform, UnitTransform
from ._type_mapper import TypeMapper
from ._neighborlist import NeighborListTransform, NativeNeighborList
from .dataset import collate_atomsdata, AseDataset
from .atoms_data import AtomsData
from ._indexed_dataset import PortableNativeNeighborList, fetch_many, index_dataset, scan
from .sampler import BucketBatchSampler, DistributedValidationSampler, ReplicaAwareDataset, structure_sizes
from .padding import PaddedCollate
from .collate_atoms_data import move_atoms_batch
from curator.core.batching import _count
from curator.core.bucketing import BucketPlan, auto_options, domain_settings, plan_buckets
from curator.core.index import file_fingerprint
from curator.core.splits import resolve_split
from curator.core.statistics import DataContext
from . import properties
from .properties import resolve_heads, normalize_head_flag
from ase.data import chemical_symbols, atomic_numbers
import logging
from torch.utils.data import ConcatDataset, Dataset, Subset
from pytorch_lightning.utilities.combined_loader import CombinedLoader


logger = logging.getLogger(__name__)

DataTypeName = Literal["Ase", "Numpy", "Bamboo", "Sqlite3"]
SplitMode = Literal["random", "sequential"]

def _is_replay_name(name: str) -> bool:
    return str(name).lower().startswith("replay")


class _DomainTaggedDataset(Dataset):
    def __init__(self, dataset: Dataset, domain_id: int, task: Optional[str] = None, weight: float = 1.0):
        self.dataset = dataset
        self.domain_id = int(domain_id)
        self.task = task
        self.weight = float(weight)

    def __len__(self) -> int:
        return len(self.dataset)

    def _tag(self, sample):
        # Do not mutate dataset records or overwrite per-example weights.
        fields = {properties.domain: torch.tensor([self.domain_id]),
                  "domain_weight": torch.tensor([self.weight])}
        if isinstance(sample, AtomsData):
            return replace(sample, atoms={**sample.atoms, **fields}, task=self.task or sample.task)
        return {**sample, **fields, "task": self.task or sample.get("task", "default")}

    def __getitem__(self, idx):
        return self._tag(self.dataset[idx])

    def __getitems__(self, ids):
        return [self._tag(sample) for sample in fetch_many(self.dataset, ids)]

    def __getattr__(self, name):
        if name in ("get_n_atoms", "get_n_edges", "get_pbc"):
            return getattr(self.dataset, name)
        raise AttributeError(name)


class _BucketLoader(torch.utils.data.DataLoader):
    """Expose the Lightning epoch length separately from remaining sampler work."""
    progress = None
    cycle = False

    def __len__(self):
        remaining = super().__len__()
        if self.progress is None:
            return remaining
        # Lightning restores its own processed-batch counter and compares it to
        # this length. Returning only the suffix would subtract progress twice.
        return remaining + self.batch_sampler.state_dict()["consumed"]

    def state_dict(self):
        state = self.batch_sampler.state_dict()
        if self.progress is not None:
            # Lightning's checkpoint callback runs after step processing but
            # *before* the module's on_train_batch_end calls mark_consumed.
            count = self.progress.current.processed
            if self.cycle and len(self):
                count %= len(self)
            state["consumed"] = count
        return state

    def load_state_dict(self, state):
        if self.progress is not None and self.batch_sampler.sampler.epoch > state["epoch"]:
            return  # finished-epoch checkpoint, already repacked for the next epoch
        self.batch_sampler.load_state_dict(state)


class AtomsDataModule(pl.LightningDataModule):
    def __init__(
        self,
        batch_size: int,
        data_type: DataTypeName = 'Ase',         # select from ['Ase', 'Numpy', 'Bamboo', 'Sqlite3']
        datapath: Union[List[str], str, None] = None,
        train_path: Union[List[str], str, None] = None,
        val_path: Union[List[str], str, None] = None,
        test_path: Union[List[str], str, None] = None,
        cutoff: Optional[float] = None,        # cutoff must be larger than the largest cutoff that needed in the model (i.e., different modules may need different cutoff)
        compute_neighbor_list: bool = True,
        val_batch_size: Optional[int] = None,
        test_batch_size: Optional[int] = None,
        transforms: Optional[List[Transform]] = None,
        collate_fn: Callable = collate_atomsdata,
        split_file: Optional[str] = None,
        num_train: Union[int, float, None] = None,
        num_val: Union[int, float, None] = 0.1,
        num_test: Union[int, float, None] = None,
        val_only: bool = True,
        train_val_split: SplitMode = "random",  # could be random or sequential
        shuffle: bool = True,
        num_workers: int = 1,
        pin_memory: bool = True,
        species: Union[List[str], str, None] = "auto",
        avg_num_neighbors: Union[float, str, None] = "auto",
        atomic_energies: Union[Dict[int, float], Dict[str, float], None, str] = "auto",
        normalization: bool = True,
        atomwise_normalization: bool = True,
        scale_by: Union[float, List[float], None] = None,
        shift_by: Union[float, List[float], None] = None,
        scale_forces: bool = False,
        default_dtype: torch.dtype = torch.get_default_dtype(),
        head_reference_by_species: Optional[Dict[str, Dict[Union[int, str], float]]] = None,
        heads: Optional[List] = None,
        rescale_shift_heads: Optional[List] = None,
        split_seed: Optional[int] = None,
        cache_dir: Optional[str] = None,
        cache_topology: bool = False,
        max_neighbors: Optional[int] = None,
        bucket_width: Optional[int] = None,
        bucket_by_pbc: bool = False,
        bucket_seed: int = 0,
        max_atoms_per_batch: Optional[int] = None,
        max_edges_per_batch: Optional[int] = None,
        micro_padding: Optional[Dict] = None,
        prefetch_factor: Optional[int] = None,
        persistent_workers: bool = False,
        batching: Optional[str] = None,
        bucketing: Optional[Dict] = None,
    ) -> None:
        super().__init__()

        if isinstance(default_dtype, str):
            try:
                default_dtype = getattr(torch, default_dtype)
            except AttributeError as exc:
                raise ValueError(f"Unknown default_dtype '{default_dtype}'.") from exc

        self.datapath = datapath
        self.data_type = data_type
        self.train_path = train_path
        self.val_path = val_path
        self.test_path = test_path
        self.transforms = list(transforms or [])
        self.cutoff = float(cutoff) if cutoff is not None else None
        self.split_seed = split_seed
        self.cache_dir = cache_dir
        self.cache_topology = cache_topology
        self.max_neighbors = max_neighbors
        self._stats = None
        self._native = None
        if cache_topology and (not cache_dir or not compute_neighbor_list or data_type == "Bamboo"):
            raise ValueError("cache_topology requires cache_dir and a computed native neighbor list")
        if cache_dir:
            supported = (NativeNeighborList, UnitTransform, TypeMapper)
            if any(type(t) not in supported for t in self.transforms):
                raise ValueError("Static caching does not support custom or stochastic transforms")
            if any(isinstance(t, NativeNeighborList) for t in self.transforms[:-1]):
                raise ValueError("Static caching requires one final neighbor list after unit conversion")
        neighbor = next((t for t in self.transforms if isinstance(t, NeighborListTransform)), None)
        if neighbor is not None and max_neighbors is not None and neighbor.max_neighbors != max_neighbors:
            raise ValueError("max_neighbors conflicts with the supplied neighbor transform")
        if isinstance(neighbor, NativeNeighborList):
            self._native = neighbor
            if cache_topology and neighbor.return_distance:
                raise ValueError("cache_topology requires return_distance=False")
        elif neighbor is None and self.cutoff is not None and data_type != "Bamboo":
            # Existing explicit NativeNeighborList transforms retain their Torch
            # distance ordering. The new loader-level cap is shared with JAX.
            builder = NativeNeighborList if max_neighbors is None else PortableNativeNeighborList
            self._native = builder(cutoff=self.cutoff, max_neighbors=max_neighbors)
        if cache_topology and self._native is None:
            raise ValueError("cache_topology requires a cutoff")
        self.compute_neighbor_list = compute_neighbor_list
        # batch size parameters
        self.auto_bucketing = auto_options(batching, bucketing, manual=micro_padding is not None)
        if self.auto_bucketing:
            _count("batch_size", batch_size, 1)
            if val_batch_size is not None:
                _count("val_batch_size", val_batch_size, 1)
            if test_batch_size is not None:
                _count("test_batch_size", test_batch_size, 1)
        self.batch_size = batch_size
        self.val_batch_size = val_batch_size or test_batch_size or max(1, batch_size // 2)
        self.test_batch_size = test_batch_size or val_batch_size or max(1, batch_size // 2)
        self.default_dtype = default_dtype
        if heads is None or (isinstance(heads, str) and heads.lower() == "auto"):
            heads = ["energy"]
        self.heads = heads
        self.scale_forces = bool(scale_forces)
        self.rescale_shift_heads = rescale_shift_heads or []
        
        # splitting parameters
        self.split_file = split_file
        self.num_train = num_train
        if num_train is None and num_val is not None and 0 < num_val < 1.0 and val_only and not num_test:
            self.num_train = 1 - num_val
        self.num_val = num_val
        self.num_test = num_test
        self.datalen = None
        self.train_idx = None
        self.val_idx = None
        self.test_idx = None
        self.train_val_split = train_val_split
        self.shuffle = shuffle
        
        self._num_workers = num_workers
        try:
            cuda_available = torch.cuda.is_available()
        except Exception:
            cuda_available = False
        self._pin_memory = pin_memory and cuda_available
        self._prefetch_factor = prefetch_factor
        self._persistent_workers = persistent_workers
        self.bucket_width = bucket_width
        self.bucket_by_pbc = bucket_by_pbc
        self.bucket_seed = bucket_seed
        self.max_atoms_per_batch = max_atoms_per_batch
        self.max_edges_per_batch = max_edges_per_batch
        self._collate_fn = collate_fn
        self.bucket_plans: dict[str, BucketPlan] = {}
        self._buckets = None
        if micro_padding is not None:
            options = dict(micro_padding)
            options.setdefault("cutoff", self.cutoff if self.cutoff is not None else 5.0)
            self._buckets = options.get("buckets")
            self._collate_fn = PaddedCollate(collate_fn, **options)
        self.uses_bucket_sampler = (
            bucket_width is not None or bucket_by_pbc or max_atoms_per_batch is not None
            or max_edges_per_batch is not None or self._buckets is not None or self.auto_bucketing is not None
        )
        self._pending_sampler_state = None
        self._pending_loader_state = None
        
        # dataset and dataloaders
        self.dataset = None
        self._train_dataset = None
        self._val_dataset = None
        self._test_dataset = None
        self._train_dataloader = None
        self._val_dataloader = None
        self._val_shard = None
        self._test_dataloader = None
        
        # data used for constructing model
        self.normalization = normalization
        self.atomwise_normalization = atomwise_normalization
        self.species = species
        self.avg_num_neighbors = avg_num_neighbors
        self.atomic_energies = atomic_energies
        self.mean = shift_by
        self.std = scale_by
        self.head_reference_by_species = head_reference_by_species or {}

    def setup(self, stage: Optional[str] = None) -> None:
        if self._train_dataset is not None:
            return
        if self.datapath is not None:
            if any(p is not None for p in (self.train_path, self.val_path, self.test_path)):
                raise ValueError("Use either datapath or separate split paths")
            self.dataset = self.setup_dataset(self.data_type, self.datapath)
            self.datalen = len(self.dataset)
            self._split_data()
        elif self.split_file:
            raise ValueError("split_file requires datapath")
        for attr in ("train", "val", "test"):
            path = getattr(self, attr + "_path")
            if path is not None:
                dataset = self.setup_dataset(self.data_type, path)
                setattr(self, "_" + attr + "_dataset", dataset)
                setattr(self, "num_" + attr, len(dataset))
            elif self.dataset is None:
                setattr(self, "num_" + attr, 0)
        if self.cache_dir:
            self._index_splits()
        # Make training shapes available before the trainer creates its loaders.
        # A held-out test split is planned only when test_dataloader is requested.
        self._plan_split("train", self.train_dataset, self.batch_size)
        self._plan_split("validation", self.val_dataset, self.val_batch_size)

    def _plan_split(self, split, dataset, batch_size):
        if self.auto_bucketing is None or dataset is None or not len(dataset):
            return None
        if split not in self.bucket_plans:
            sizes, pbc, edges = structure_sizes(dataset, self.bucket_by_pbc, include_edges=True)
            self.bucket_plans[split] = plan_buckets(
                sizes, edges, batch_size, options=self.auto_bucketing, pbc=pbc,
                bucket_width=self.bucket_width, max_atoms_per_batch=self.max_atoms_per_batch,
                max_edges_per_batch=self.max_edges_per_batch,
            )
        return self.bucket_plans[split]

    def setup_dataset(self, data_type: DataTypeName, datapath: str) -> Dataset:
        if data_type == "Bamboo":
            from .dataset import BambooDataset
            return BambooDataset(datapath, task="bamboo")
        if data_type == "Ase":
            factory = AseDataset
        elif data_type == "Numpy":
            from .dataset import NumpyDataset
            factory = NumpyDataset
        elif data_type == "Sqlite3":
            from .sql_database import Sqlite3Dataset
            factory = Sqlite3Dataset
        else:
            raise ValueError(f"Unknown data type {data_type!r}")
        transforms = list(self.transforms)
        if self.compute_neighbor_list and self._native is not None and self._native not in transforms:
            transforms.append(self._native)
        # Cached datasets store half pairs separately and materialize the
        # differentiable geometry after fetching each raw frame.
        return factory(datapath, cutoff=self.cutoff, task=data_type.lower(),
                       compute_neighbor_list=self.compute_neighbor_list and not self.cache_topology,
                       transforms=[t for t in transforms if not self.cache_topology or t is not self._native],
                       default_dtype=self.default_dtype, meta={})

    def _split_data(self):
        # Keep the historical Torch RNG stream unless an explicit portable
        # split seed or file is requested.
        permutation = None
        if self.split_file is None and self.split_seed is None and self.train_val_split == "random":
            permutation = torch.randperm(self.datalen).tolist()
        split = resolve_split(
            self.datalen, split_file=self.split_file, num_train=self.num_train,
            num_val=self.num_val, num_test=self.num_test, mode=self.train_val_split,
            seed=self.split_seed, permutation=permutation,
        )
        self.train_idx, self.val_idx, self.test_idx = split["train"], split["validation"], split["test"]
        self.num_train, self.num_val, self.num_test = map(len, (self.train_idx, self.val_idx, self.test_idx))
        self._train_dataset = Subset(self.dataset, self.train_idx)
        self._val_dataset = Subset(self.dataset, self.val_idx)
        self._test_dataset = Subset(self.dataset, self.test_idx) if self.test_idx else None

    def _index_splits(self):
        def source_digest(path):
            return file_fingerprint(path, allow_slice=self.data_type == "Ase")

        source = source_digest(self.datapath) if self.datapath is not None else None
        for attr, split in (("train", "train"), ("val", "validation"), ("test", "test")):
            dataset = getattr(self, attr + "_dataset")
            if dataset is None:
                continue
            ids = getattr(self, attr + "_idx")
            options = dict(
                version=2, source=source or source_digest(getattr(self, attr + "_path")),
                data_type=self.data_type, split=split, ids=ids if ids is not None else list(range(len(dataset))),
                domain=getattr(self, "domain_name", "default"),
                units={"energy": "eV", "forces": "eV/angstrom", "stress": "eV/angstrom^3"},
                dtype=str(self.default_dtype), cache_topology=self.cache_topology,
                compute_neighbor_list=self.compute_neighbor_list, neighbor=repr(self._native),
                ordering=("numpy-stable-v1" if isinstance(self._native, PortableNativeNeighborList)
                          else "torch-native-v1"),
                transforms=[{"units": t.unit_dict} if isinstance(t, UnitTransform)
                            else {"type_map": dict(t.symbol_to_type)} if isinstance(t, TypeMapper)
                            else repr(t) for t in self.transforms],
            )
            indexed = index_dataset(dataset, self.cache_dir, options, self._native)
            setattr(self, "_" + attr + "_dataset", indexed)
            if split == "train":
                self._stats = indexed.stats

    @property
    def train_dataset(self) -> torch.utils.data.Dataset:
        return self._train_dataset

    @property
    def val_dataset(self) -> torch.utils.data.Dataset:
        return self._val_dataset

    @property
    def test_dataset(self) -> torch.utils.data.Dataset:
        return self._test_dataset
    
    def _loader(self, dataset, batch_size, shuffle=False, *, split, val_shard=None):
        options = dict(collate_fn=self._collate_fn, pin_memory=self._pin_memory,
                       num_workers=self._num_workers)
        if self._num_workers:
            options.update(persistent_workers=self._persistent_workers)
            if self._prefetch_factor is not None:
                options.update(prefetch_factor=self._prefetch_factor)
        if not self.uses_bucket_sampler:
            if val_shard is not None:
                dataset = ReplicaAwareDataset(dataset)
                options["sampler"] = DistributedValidationSampler(dataset, *val_shard, shuffle=False)
            # Distributed training keeps Lightning's sampler replacement.
            if self.trainer is not None and self.trainer.world_size == 1:
                if split == "train":
                    return ReplayLoader(dataset, batch_size=batch_size, shuffle=shuffle,
                                        progress=self.trainer.fit_loop.epoch_loop.batch_progress, **options)
                if self._num_workers and self._persistent_workers:
                    return WorkerSeedLoader(dataset, batch_size=batch_size, **options)
            return torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, **options)

        plan = self._plan_split(split, dataset, batch_size)
        if plan is not None:
            options["collate_fn"] = PaddedCollate(
                self._collate_fn, buckets=plan.buckets, cutoff=self.cutoff if self.cutoff is not None else 5.0,
            )
            sampler = BucketBatchSampler(
                plan.n_atoms, batch_size, auto_plan=plan, shuffle=shuffle, seed=self.bucket_seed,
            )
        else:
            need_edges = self.max_edges_per_batch is not None or self._buckets is not None
            sizes, pbc, *edges = structure_sizes(dataset, self.bucket_by_pbc, include_edges=need_edges)
            sampler = BucketBatchSampler(
                sizes, batch_size, pbc=pbc, n_edges=edges[0] if need_edges else None,
                bucket_width=16 if self.bucket_width is None else self.bucket_width,
                max_atoms_per_batch=self.max_atoms_per_batch, max_edges_per_batch=self.max_edges_per_batch,
                shuffle=shuffle, seed=self.bucket_seed, buckets=self._buckets,
            )
        return _BucketLoader(ReplicaAwareDataset(dataset), batch_sampler=sampler, **options)

    def train_dataloader(self):
        if self._train_dataloader is None and self.train_dataset is not None:
            self._train_dataloader = self._loader(self.train_dataset, self.batch_size, self.shuffle, split="train")
        if self._pending_loader_state is not None and isinstance(self._train_dataloader, ReplayLoader):
            state = self._pending_loader_state
            self._pending_loader_state = None
            torch.set_rng_state(state["rng"].cpu())
            self._train_dataloader.load_state_dict(state["loader"])
            self._train_dataloader.finish_validation = state.get("finish_validation", False)
            if state["validation_workers"] is not None:
                validation = self.val_dataloader()
                if isinstance(validation, WorkerSeedLoader):
                    validation.restore_worker_seed(state["validation_workers"])
        if self._train_dataloader is not None and self.uses_bucket_sampler:
            sampler = self._train_dataloader.batch_sampler
            if self._pending_sampler_state is not None:
                sampler.load_state_dict(self._pending_sampler_state)
                self._pending_sampler_state = None
            # Lightning queries length before setting epoch. Repack first so
            # that shuffling variable-size frames cannot drop a longer tail.
            if self.trainer is not None:
                sampler.set_epoch(self.trainer.current_epoch)
                self._train_dataloader.progress = self.trainer.fit_loop.epoch_loop.batch_progress
                self._train_dataloader.cycle = isinstance(self.train_dataset, _DomainTaggedDataset)
        return self._train_dataloader

    def val_dataloader(self):
        shard = None
        if not self.uses_bucket_sampler and self.trainer is not None and self.trainer.world_size > 1:
            shard = (self.trainer.world_size, self.trainer.global_rank)
        # A loader inspected before Trainer.fit may predate distributed setup.
        if self.val_dataset is not None and (self._val_dataloader is None or self._val_shard != shard):
            self._val_dataloader = self._loader(self.val_dataset, self.val_batch_size, split="validation", val_shard=shard)
            self._val_shard = shard
        return self._val_dataloader

    def test_dataloader(self):
        if self._test_dataloader is None and self.test_dataset is not None:
            self._test_dataloader = self._loader(self.test_dataset, self.test_batch_size, split="test")
        return self._test_dataloader

    def mark_consumed(self, *, cycle=False):
        if self.uses_bucket_sampler and self._train_dataloader is not None:
            sampler = self._train_dataloader.batch_sampler
            sampler.mark_consumed()
            if cycle and not len(sampler):
                sampler.restart_cycle()

    def state_dict(self):
        if isinstance(self._train_dataloader, ReplayLoader):
            return dict(train_idx=self.train_idx, rng=torch.get_rng_state(),
                        loader=self._train_dataloader.state_dict(),
                        finish_validation=self.trainer.validating and self._train_dataloader.progress.is_last_batch,
                        validation_workers=getattr(self._val_dataloader, "worker_start", None))
        if not self.uses_bucket_sampler or self._train_dataloader is None:
            return {}
        return dict(train_idx=self.train_idx, sampler=self._train_dataloader.state_dict())

    def load_state_dict(self, state_dict):
        if "loader" in state_dict:
            if self.auto_bucketing is not None:
                raise ValueError("Cannot restore an unbucketed loader into an automatic bucket plan")
            if self.train_idx != state_dict["train_idx"]:
                raise ValueError("Training split differs from the checkpoint")
            self._pending_loader_state = state_dict
        if "sampler" in state_dict:
            if not self.uses_bucket_sampler:
                raise ValueError("Cannot resume a bucketed checkpoint without a bucket sampler")
            if self.train_idx != state_dict["train_idx"]:
                raise ValueError("Training split differs from the checkpoint")
            self._pending_sampler_state = state_dict["sampler"]

    def transfer_batch_to_device(self, batch, device, dataloader_idx):
        return move_atoms_batch(batch, device)

    def _statistics(self):
        if self._stats is None:
            if self.train_dataset is None:
                raise KeyError("No training split available")
            self._stats, _ = scan(self.train_dataset, self._native)
        return self._stats

    def _get_species(self, force_process=False) -> Optional[List[str]]:
        if self.species == "auto" or self.species is None or force_process:
            self.species = [chemical_symbols[z] for z in self._statistics().species]
        return self.species

    def _get_avg_num_neighbors(self, *, raw=False) -> Optional[float]:
        if self.avg_num_neighbors == "auto":
            average = self._statistics().avg_num_neighbors
            # Isolated atoms have no messages to normalize. Keep the observed
            # zero for aggregation, but never use it as a divisor.
            return 1.0 if average == 0 and not raw else average
        return self.avg_num_neighbors

    def _get_head_per_species_shift(
        self, property_key: str, is_atomwise: Optional[bool] = None,
    ) -> Optional[Dict[int, float]]:
        override = self.head_reference_by_species.get(property_key)
        if override is None and property_key == properties.energy:
            override = self.atomic_energies
        if isinstance(override, dict):
            return {atomic_numbers[k] if isinstance(k, str) else k: v for k, v in override.items()}
        return self._statistics().reference(property_key, bool(is_atomwise))

    def _get_scale_shift(
        self, property_key: str = properties.energy, atomwise_normalization: Optional[bool] = None,
        per_species_shift: Optional[Dict[int, float]] = None,
    ) -> Tuple[float, float]:
        if not self.normalization:
            return 0.0, 1.0
        use_atomwise = self.atomwise_normalization if atomwise_normalization is None else atomwise_normalization
        shifts = {atomic_numbers[k] if isinstance(k, str) else k: v
                  for k, v in (per_species_shift or {}).items()}
        try:
            mean, std = self._statistics().scale_shift(property_key, use_atomwise, shifts)
        except KeyError:
            if property_key != properties.energy or not self.scale_forces:
                raise
            # Force-only training can still calibrate the shared energy scale.
            mean, std = 0.0, 1.0
        if property_key == properties.energy and self.scale_forces:
            try:
                std = self._get_rms(properties.forces) or 1.0
            except KeyError:
                logger.warning("No training forces available; using the energy standard deviation")
        return mean, std

    def _get_rms(self, property_key: str = properties.forces) -> float:
        return self._statistics().rms(property_key)

    def build_context(self, heads: List) -> "DataContext":
        # heads may be HeadConfig or dict-like with key field
        ctx = DataContext()
        ctx.species = self._get_species() or []
        ctx.avg_num_neighbors = self._get_avg_num_neighbors()

        resolved = resolve_heads(heads)
        for h in resolved:
            key = h.key
            domains = getattr(h, "domains", None)
            if domains is not None and "default" not in domains and len(domains) > 0:
                # if head is restricted to specific domains and this datamodule is not named, still compute stats;
                # filtering per-domain happens when contexts are consumed.
                pass
            atomwise_norm = h.atomwise_normalization

            # determine per-species shift request
            per_species_scale_cfg = h.per_species_scale
            per_species_scale_vals = None
            if isinstance(per_species_scale_cfg, dict):
                per_species_scale_vals = {
                    atomic_numbers[k] if isinstance(k, str) else k: v
                    for k, v in per_species_scale_cfg.items()
                }

            per_species_cfg = h.per_species_shift
            if key == properties.energy and per_species_cfg is None:
                if self.atomic_energies == "auto":
                    h.per_species_shift = "auto"
                    per_species_cfg = h.per_species_shift
                elif isinstance(self.atomic_energies, Dict):
                    h.per_species_shift = dict(self.atomic_energies)
                    per_species_cfg = h.per_species_shift
            # check if we need to calculate per_species_shift with structure-based property (e.g., energy) or atom-based property (e.g., atomic_energy)
            is_atomwise = bool(h.is_atomwise and h.reduction is None)
            per_species_vals = None
            if isinstance(per_species_cfg, dict):
                per_species_vals = {atomic_numbers[k] if isinstance(k, str) else k: v for k, v in per_species_cfg.items()}
            elif isinstance(per_species_cfg, str) and per_species_cfg == "auto":
                try:
                    per_species_vals = self._get_head_per_species_shift(key, is_atomwise=is_atomwise)
                except KeyError:
                    per_species_vals = None
            elif per_species_cfg is None:
                # fall back to datamodule-level manual config
                try:
                    per_species_vals = self.head_reference_by_species.get(key, None)
                    if per_species_vals is not None:
                        per_species_vals = {atomic_numbers[k] if isinstance(k, str) else k: v for k, v in per_species_vals.items()}
                except KeyError:
                    per_species_vals = None

            scale_mode = normalize_head_flag(h.scale_by)
            shift_mode = normalize_head_flag(h.shift_by)
            mean = None
            std = None
            if scale_mode == "default" or shift_mode == "default":
                try:
                    mean, std = self._get_scale_shift(
                        property_key=key,
                        atomwise_normalization=atomwise_norm,
                        per_species_shift=per_species_vals,
                    )
                except KeyError:
                    mean, std = None, None

            if scale_mode == "rms":
                try:
                    std = self._get_rms(property_key=key)
                except KeyError:
                    pass
            elif isinstance(scale_mode, (int, float)) and not isinstance(scale_mode, bool):
                std = float(scale_mode)

            if isinstance(shift_mode, (int, float)) and not isinstance(shift_mode, bool):
                mean = float(shift_mode)

            if scale_mode is None or std is None:
                std = 1.0
            if shift_mode is None or mean is None:
                mean = 0.0

            ctx.head_scale_shift[key] = {"mean": float(mean), "std": float(std)}

            if per_species_vals is not None:
                ctx.head_species_shift[key] = per_species_vals
            if per_species_scale_vals is not None:
                ctx.head_species_scale[key] = per_species_scale_vals
        return ctx
    
    def __repr__(self):
        return self._format_table()

    def __str__(self):
        # Avoid Lightning's default __str__ which inspects dataloaders.
        return self.__repr__()

    def log_summary(self) -> str:
        heads = self._heads_summary()
        return self._format_table(heads=heads)

    def _heads_summary(self) -> str:
        heads = list(self.heads) if self.heads is not None else ["energy"]
        if isinstance(heads, str):
            heads = [heads]

        rescale_heads = [properties.energy]
        for h in self.rescale_shift_heads or []:
            if h not in rescale_heads:
                rescale_heads.append(h)

        display_heads = list(heads)
        for h in rescale_heads:
            if h not in display_heads:
                display_heads.append(h)

        ctx = None
        try:
            resolved = resolve_heads(rescale_heads)
            ctx = self.build_context(resolved)
        except Exception:
            ctx = None

        rescale_config = {}
        try:
            rescale_config = {h.key: h for h in resolve_heads(rescale_heads)}
        except Exception:
            rescale_config = {}

        head_parts = []
        for h in resolve_heads(display_heads):
            rescale_head = rescale_config.get(h.key)
            if rescale_head is None:
                head_parts.append(str(h.key))
                continue

            stats = ctx.head_scale_shift.get(h.key, {}) if ctx is not None else {}
            scale = stats.get("std") if normalize_head_flag(rescale_head.scale_by) is not None else None
            shift = stats.get("mean") if normalize_head_flag(rescale_head.shift_by) is not None else None
            shift_str = f"{shift:.3f}" if shift is not None else "None"
            scale_str = f"{scale:.3f}" if scale is not None else "None"
            head_parts.append(f"{h.key}(shift={shift_str},scale={scale_str})")
        return ", ".join(head_parts)

    def _format_table(self, heads: Optional[str] = None) -> str:
        train_size = len(self._train_dataset) if self._train_dataset is not None else (self.num_train if isinstance(self.num_train, (int, float)) else 0)
        val_size = len(self._val_dataset) if self._val_dataset is not None else (self.num_val if isinstance(self.num_val, (int, float)) else 0)
        test_size = len(self._test_dataset) if self._test_dataset is not None else (self.num_test if isinstance(self.num_test, (int, float)) else 0)
        path = self.datapath or self.train_path or self.val_path or self.test_path or "N/A"

        headers = ["Train", "Val", "Test", "Batch", "Cutoff", "Path"]
        row = [str(train_size), str(val_size), str(test_size), str(self.batch_size), str(self.cutoff), str(path)]
        domain_name = getattr(self, "domain_name", None)
        if domain_name is not None:
            headers = ["Domain"] + headers
            row = [str(domain_name)] + row
        if heads is not None:
            headers = headers + ["Heads"]
            row = row + [heads]

        fixed = {
            "Domain": 12,
            "Train": 8,
            "Val": 8,
            "Test": 8,
            "Batch": 8,
            "Cutoff": 8,
            "Path": 48,
            "Heads": 60,
        }
        widths = [
            max(fixed.get(headers[i], 0), len(headers[i]), len(row[i]))
            for i in range(len(headers))
        ]

        def fmt(values):
            return " | ".join(v.ljust(widths[i]) for i, v in enumerate(values))

        line = "-+-".join("-" * w for w in widths)
        table = "\n".join([fmt(headers), line, fmt(row)])
        return f"{self.__class__.__name__}(\n{table}\n)"


def build_datamodule(datapath=None, domain_weights: Optional[Dict[str, float]] = None, **kwargs):
    """
    Factory that returns a single AtomsDataModule or a MultiDomainDataModule
    when ``datapath`` is provided as a dict. Domain entries can override any
    AtomsDataModule argument; unspecified fields fall back to the shared kwargs.
    """
    if isinstance(datapath, dict):
        domain_modules = {}
        collected_weights = {}
        shared_kwargs = {k: v for k, v in kwargs.items() if k != "datapath"}
        items = list(datapath.items())
        replay_items = [(name, cfg) for name, cfg in items if _is_replay_name(name)]
        other_items = [(name, cfg) for name, cfg in items if not _is_replay_name(name)]
        for domain, domain_cfg in replay_items + other_items:
            domain_kwargs = dict(shared_kwargs)
            if isinstance(domain_cfg, dict):
                if "weight" in domain_cfg:
                    collected_weights[domain] = float(domain_cfg["weight"])
                domain_kwargs = domain_settings(shared_kwargs, {k: v for k, v in domain_cfg.items() if k != "weight"})
                domain_kwargs["datapath"] = domain_cfg.get("datapath", None)
            else:
                domain_kwargs["datapath"] = domain_cfg
            domain_modules[domain] = AtomsDataModule(**domain_kwargs)
        merged_weights = dict(domain_weights or {})
        merged_weights.update(collected_weights)
        return MultiDomainDataModule(domain_modules, domain_weights=merged_weights)
    return AtomsDataModule(datapath=datapath, **kwargs)

class DataModuleFactory:
    """
    Thin wrapper to let Hydra instantiate a factory. Hydra expects `_target_`
    to resolve to a class; overriding `__new__` returns the actual datamodule.
    """

    def __new__(cls, datapath=None, **kwargs):
        return build_datamodule(datapath=datapath, **kwargs)

class MultiDomainDataModule(pl.LightningDataModule):
    """
    Utility wrapper that combines train datasets across domains while keeping
    domain-specific validation and test loaders.
    """

    def __init__(
        self,
        domain_modules: Dict[str, AtomsDataModule],
        domain_weights: Optional[Dict[str, float]] = None,
        train_batch_size: Optional[int] = None,
        train_num_workers: Optional[int] = None,
        train_shuffle: Optional[bool] = None,
        train_pin_memory: Optional[bool] = None,
    ) -> None:
        super().__init__()
        self.domain_modules = domain_modules
        self.uses_bucket_sampler = any(dm.uses_bucket_sampler for dm in domain_modules.values())
        if self.uses_bucket_sampler:
            # Lightning sharding is disabled for the entire trainer. Consequently
            # each domain must shard its batches, even one without a budget.
            for dm in domain_modules.values():
                dm.uses_bucket_sampler = True
        self.domain_weights = domain_weights or {}
        self.domain_to_id = {name: i for i, name in enumerate(self.domain_modules.keys())}
        self.id_to_domain = {i: name for name, i in self.domain_to_id.items()}
        self._train_batch_size = train_batch_size
        self._train_num_workers = train_num_workers
        self._train_shuffle = train_shuffle
        self._train_pin_memory = train_pin_memory

        self._train_dataset = None
        self._setup_logged = False

    def setup(self, stage: Optional[str] = None) -> None:
        for name, dm in self.domain_modules.items():
            if not self._setup_logged:
                logger.debug(f"Building data module for: {name}")
            dm.trainer = self.trainer
            dm.domain_name = name
            dm.setup(stage)
            if isinstance(dm.train_dataset, _DomainTaggedDataset):
                continue
            domain_id = self.domain_to_id[name]
            domain_weight = self.domain_weights.get(name, 1.0)
            if dm._train_dataset is not None:
                dm._train_dataset = _DomainTaggedDataset(dm._train_dataset, domain_id, task=name, weight=domain_weight)
            if dm._val_dataset is not None:
                dm._val_dataset = _DomainTaggedDataset(dm._val_dataset, domain_id, task=name, weight=domain_weight)
            if dm._test_dataset is not None:
                dm._test_dataset = _DomainTaggedDataset(dm._test_dataset, domain_id, task=name, weight=domain_weight)
            dm._train_dataloader = None
            dm._val_dataloader = None
            dm._test_dataloader = None

        train_datasets = [dm.train_dataset for dm in self.domain_modules.values() if dm.train_dataset is not None]
        self._train_dataset = ConcatDataset(train_datasets) if len(train_datasets) > 0 else None
        self._setup_logged = True

    def log_summary(self) -> str:
        tables = []
        for name, dm in self.domain_modules.items():
            prev_domain = getattr(dm, "domain_name", None)
            try:
                dm.domain_name = name
                tables.append(dm.log_summary())
            finally:
                if prev_domain is None:
                    try:
                        delattr(dm, "domain_name")
                    except AttributeError:
                        pass
                else:
                    dm.domain_name = prev_domain
        return "\n".join(tables)

    def train_dataloader(self) -> Optional[torch.utils.data.DataLoader]:
        loaders = {name: dm.train_dataloader() for name, dm in self.domain_modules.items() if dm.train_dataset is not None}
        if not loaders:
            return None
        return CombinedLoader(loaders, mode="max_size_cycle")

    def val_dataloader(self):
        return [dl for dm in self.domain_modules.values() if (dl := dm.val_dataloader()) is not None]

    def test_dataloader(self):
        return [dl for dm in self.domain_modules.values() if (dl := dm.test_dataloader()) is not None]

    def mark_consumed(self):
        for dm in self.domain_modules.values():
            dm.mark_consumed(cycle=True)

    def state_dict(self):
        states = {name: dm.state_dict() for name, dm in self.domain_modules.items()}
        return states if any(states.values()) else {}

    def load_state_dict(self, state_dict):
        if state_dict and set(state_dict) != set(self.domain_modules):
            raise ValueError("Training domains differ from the checkpoint")
        for name, state in state_dict.items():
            self.domain_modules[name].load_state_dict(state)

    def transfer_batch_to_device(self, batch, device, dataloader_idx):
        if properties.n_atoms in batch:
            return move_atoms_batch(batch, device)
        return {name: move_atoms_batch(value, device) for name, value in batch.items()}

    def __repr__(self):
        domain_info = ", ".join(self.domain_modules.keys())
        n_train = sum(len(dm.train_dataset) for dm in self.domain_modules.values() if dm.train_dataset is not None)
        n_val = [len(dm.val_dataset) for dm in self.domain_modules.values() if dm.val_dataset is not None]
        n_test = [len(dm.test_dataset) for dm in self.domain_modules.values() if dm.test_dataset is not None]
        return f"{self.__class__.__name__}(domains=[{domain_info}], train_size={n_train}, val_sizes={n_val}, test_sizes={n_test})"

    def __str__(self):
        return self.__repr__()

    def build_contexts(self, heads: List) -> Dict[str, DataContext]:
        contexts: Dict[str, DataContext] = {}
        species_union = set()
        for name, dm in self.domain_modules.items():
            ctx = dm.build_context(heads)
            contexts[str(self.domain_to_id[name])] = ctx
            species_union.update(ctx.species or [])
        global_ctx = DataContext()
        global_ctx.species = sorted(list(species_union))
        global_ctx.avg_num_neighbors = self._get_avg_num_neighbors()
        contexts["global"] = global_ctx
        return contexts

    def _get_species(self):
        species_union = set()
        for dm in self.domain_modules.values():
            get_species = getattr(dm, "_get_species", None)
            if callable(get_species):
                species_union.update(get_species() or [])
        return sorted(species_union)

    def _get_avg_num_neighbors(self) -> Optional[float]:
        avg_neighbors = []
        for dm in self.domain_modules.values():
            get_avg = getattr(dm, "_get_avg_num_neighbors", None)
            if callable(get_avg):
                # Apply the fallback after the domain maximum. A zero-edge
                # domain must not raise a positive fractional mean to 1.
                value = get_avg(raw=True) if isinstance(dm, AtomsDataModule) else get_avg()
                if value is not None:
                    avg_neighbors.append(value)
        if not avg_neighbors:
            return None
        return max(avg_neighbors) or 1.0
