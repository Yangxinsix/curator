"""Size- and boundary-aware sampling, adapted from curator-velm@021f44e."""

from collections import defaultdict
from dataclasses import replace
from hashlib import sha256
from operator import index

import torch
from torch.utils.data import BatchSampler, Dataset, DistributedSampler, Subset

from curator.core.batching import pack_batches
from . import properties as p
from .atoms_data import AtomsData


def structure_sizes(dataset, group_by_pbc=False, include_edges=False):
    """Collect frame counts in *subset* order, preferring cached metadata.

    Edge budgets are based on the actual directed graph after neighbor limits.
    Never estimate edge counts from the number of atoms.
    """
    indices = range(len(dataset))
    while isinstance(dataset, Subset):
        indices = [int(dataset.indices[i]) for i in indices]
        dataset = dataset.dataset
    metadata = (
        hasattr(dataset, "get_n_atoms")
        and (not group_by_pbc or hasattr(dataset, "get_pbc"))
        and (not include_edges or hasattr(dataset, "get_n_edges"))
    )
    sizes, boundaries, edges = [], [], []
    for i in indices:
        if metadata:
            sizes.append(int(dataset.get_n_atoms(i)))
            if group_by_pbc:
                boundaries.append(tuple(dataset.get_pbc(i)))
            if include_edges:
                edges.append(int(dataset.get_n_edges(i)))
            continue
        sample = dataset[i]
        sizes.append(int(sample[p.n_atoms]))
        if group_by_pbc:
            boundary = sample.get(p.pbc)
            boundaries.append(
                (False,) * 3 if boundary is None else tuple(torch.as_tensor(boundary).reshape(-1).tolist())
            )
        if include_edges:
            if p.edge_idx in sample:
                edges.append(len(sample[p.edge_idx]))
            elif p.n_pairs in sample:
                edges.append(int(sample[p.n_pairs]))
            else:
                raise ValueError("An edge budget requires precomputed neighbor lists or edge counts")
    result = sizes, boundaries if group_by_pbc else None
    return (*result, edges) if include_edges else result


class _ReplicaIndex(int):
    """Carry the marker when an older DataLoader fetches one frame at a time."""


class DistributedValidationSampler(DistributedSampler):
    """Keep equal evaluation lengths without counting Torch's padded indices."""

    def __iter__(self):
        # DistributedSampler pads before taking a strided slice for each rank.
        # Mark by global slot, not by index, since equal frames can be genuine.
        size = len(self.dataset)
        for offset, idx in enumerate(super().__iter__()):
            position = self.rank + offset * self.num_replicas
            yield idx if position < size else _ReplicaIndex(idx)


class ReplicaBatch(list):
    """A complete DDP batch repeated solely to keep all ranks in step."""

    def __init__(self, indices):
        super().__init__(map(_ReplicaIndex, indices))


class ReplicaAwareDataset(Dataset):
    """Carry DDP tail markers through batched fetching and worker processes.

    BucketBatchSampler and DistributedValidationSampler mark duplicate slots.
    Their shapes and labels survive fetching, but graph_mask excludes them.
    """

    def __init__(self, dataset):
        self.dataset = dataset

    def __len__(self):
        return len(self.dataset)

    @staticmethod
    def _mark(sample, valid):
        # Never modify shared dataset records in place.
        mask = torch.tensor([valid], dtype=torch.bool)
        if "graph_mask" in sample:
            mask = mask & sample["graph_mask"]
        if isinstance(sample, AtomsData):
            return replace(sample, atoms={**sample.atoms, "graph_mask": mask})
        return {**sample, "graph_mask": mask}

    def __getitem__(self, idx):
        return self._mark(self.dataset[int(idx)], not isinstance(idx, _ReplicaIndex))

    def __getitems__(self, indices):
        get_many = getattr(self.dataset, "__getitems__", None)
        if get_many is None:
            return [self[i] for i in indices]
        samples = get_many([int(i) for i in indices])
        return [
            self._mark(sample, not isinstance(i, _ReplicaIndex))
            for i, sample in zip(indices, samples, strict=True)
        ]


class BucketBatchSampler(BatchSampler):
    """Distribute complete batches after packing by domain, PBC and atom count.

    Pass ReplicaAwareDataset to the loader and disable Lightning's additional
    sharding. The nested DistributedSampler is only a source of rank and epoch.
    An auto_plan already owns grouping and packing for one dataset domain.
    Call mark_consumed *after* a training batch, never at iterator yield time:
    workers can prefetch unprocessed batches well ahead of a checkpoint.
    """

    def __init__(
        self, n_atoms, batch_size, *, n_edges=None, pbc=None, domains=None,
        bucket_width=16, max_atoms_per_batch=None, max_edges_per_batch=None,
        buckets=None, auto_plan=None, shuffle=True, seed=0, drop_last=False,
        num_replicas=None, rank=None, sampler=None,
    ):
        self.auto_plan = auto_plan
        if auto_plan is not None:
            if drop_last:
                raise ValueError("drop_last is not supported with automatic bucketing")
            if any(value is not None for value in (buckets, pbc, domains, max_atoms_per_batch, max_edges_per_batch)):
                raise ValueError("Set grouping and budgets in plan_buckets and pass one auto_plan per domain")
            if (batch_size != auto_plan.batch_size or tuple(n_atoms) != auto_plan.n_atoms
                    or (n_edges is not None and tuple(n_edges) != auto_plan.n_edges)):
                raise ValueError("auto_plan does not match the batch size or frame counts")
            self.sizes, self.edges = auto_plan.n_atoms, auto_plan.n_edges
            self.capacities = auto_plan.buckets
            self._auto_identity = auto_plan.identity()
        else:
            if index(bucket_width) < 1:
                raise ValueError("bucket_width must be positive")
            self.sizes = tuple(index(n) for n in n_atoms)
            self.edges = None if n_edges is None else tuple(index(n) for n in n_edges)
            self.capacities = None if buckets is None else tuple(buckets)
            self.buckets = self._groups(pbc, domains, bucket_width)
        self.seed = index(seed)
        self.shuffle = shuffle
        self.max_atoms_per_batch = max_atoms_per_batch
        self.max_edges_per_batch = max_edges_per_batch

        if sampler is None:
            distributed = torch.distributed.is_available() and torch.distributed.is_initialized()
            replicas = torch.distributed.get_world_size() if distributed else 1
            process = torch.distributed.get_rank() if distributed else 0
            sampler = DistributedSampler(
                self.sizes, num_replicas=replicas if num_replicas is None else num_replicas,
                rank=process if rank is None else rank, shuffle=False,
            )
        if not isinstance(sampler, DistributedSampler):
            raise TypeError("sampler must supply DistributedSampler rank, num_replicas and epoch")
        super().__init__(sampler, batch_size, drop_last)
        self._epoch = None
        self._local_batches()  # Validate counts and reject oversized frames before training.

    def _groups(self, pbc, domains, bucket_width):
        for name, values in (("pbc", pbc), ("domains", domains)):
            if values is not None and len(values) != len(self.sizes):
                raise ValueError(f"{name} and n_atoms must have the same number of frames")
        groups = defaultdict(list)
        for i, n in enumerate(self.sizes):
            boundary = () if pbc is None else tuple(bool(v) for v in pbc[i])
            if pbc is not None and len(boundary) != 3:
                raise ValueError("pbc requires three axes per frame")
            domain = None if domains is None else domains[i]
            if torch.is_tensor(domain):
                domain = domain.item()
            groups[(domain, boundary, (n - 1) // bucket_width)].append(i)
        return list(groups.values())

    def set_epoch(self, epoch):
        self.sampler.set_epoch(index(epoch))

    def _global_batches(self, epoch):
        if self.auto_plan is not None:
            return self.auto_plan.batches(seed=self.seed if self.shuffle else None, epoch=epoch)
        generator = torch.Generator().manual_seed(self.seed + epoch)

        def permuted(values):
            if not self.shuffle:
                return values
            return [values[i] for i in torch.randperm(len(values), generator=generator).tolist()]

        batches = []
        for bucket in self.buckets:
            batches.extend(pack_batches(
                permuted(bucket), self.sizes, self.edges, self.batch_size,
                max_atoms_per_batch=self.max_atoms_per_batch,
                max_edges_per_batch=self.max_edges_per_batch,
                buckets=self.capacities, drop_last=self.drop_last,
            ))
        return permuted(batches)

    def _local_batches(self):
        epoch = self.sampler.epoch
        if epoch == self._epoch:
            return self._batches
        batches = self._global_batches(epoch)
        replicas = self.sampler.num_replicas
        if self.drop_last:
            del batches[len(batches) // replicas * replicas:]
        elif batches:
            count = len(batches)
            batches.extend(ReplicaBatch(batches[i % count]) for i in range(-count % replicas))
        # Rank 0's checkpoint can restore any rank of the same synchronous job.
        # Preserve legacy hashes. Equal frame indices can have different padded
        # shapes, so automatic plans also bind capacities and packing policy.
        identity = (replicas, batches)
        if self.auto_plan is not None:
            identity += (self._auto_identity, self.shuffle)
        self._plan_id = sha256(repr(identity).encode()).hexdigest()
        self._batches = batches[self.sampler.rank::replicas]
        self._epoch = epoch
        self._consumed = 0
        return self._batches

    def __iter__(self):
        return iter(self._local_batches()[self._consumed:])

    def __len__(self):
        return len(self._local_batches()) - self._consumed

    def mark_consumed(self, count=1):
        count = index(count)
        if count < 0 or count > len(self):
            raise ValueError("Consumed count exceeds remaining batches")
        self._consumed += count

    def restart_cycle(self):
        """Replay a shorter domain in Lightning's max_size_cycle within this epoch."""
        self._consumed = 0

    def state_dict(self):
        self._local_batches()
        return dict(seed=self.seed, epoch=self._epoch, consumed=self._consumed, plan_id=self._plan_id)

    def load_state_dict(self, state):
        self.seed = index(state["seed"])
        self._epoch = None
        self.set_epoch(state["epoch"])
        self._local_batches()
        if self._plan_id != state["plan_id"]:
            raise ValueError("Checkpoint batch plan differs from the current dataset, budgets or world size")
        self.mark_consumed(state["consumed"])
