"""Host-side domain sampling, optional teacher labels and calibration."""

from dataclasses import asdict, dataclass, field

from curator.core.bucketing import BucketPlan, auto_options, plan_buckets

from .. import data
from ..tasks import distill
from ..data.datasets import training_domains
from ..tasks.calibration import Calibration


def by_domain(mapping):
    """Keep the original single-domain manifest layout."""
    return next(iter(mapping.values())) if len(mapping) == 1 else mapping


def calibration(domains):
    tables = [d.calibration for d in domains.values()]
    if len(tables) == 1:
        return Calibration(**tables[0])
    refs = None
    if any(t.get("atomic_energies") is not None for t in tables):
        refs = [t.get("atomic_energies") or [0.] * 119 for t in tables]
    return Calibration(shift=[t["shift"] for t in tables], scale=[t["scale"] for t in tables],
                       atomic_energies=refs)


def collate(frames, buckets, dtype, targets, probes=None, teacher=None):
    keys = {t.label for t in targets if not t.is_penalty}
    if teacher and teacher.teacher is not None:
        keys = {key for key in keys if not key.startswith("teacher_")}
    elif teacher and any(t.dynamic for t in teacher.targets) and "teacher_energy_hessian_projected" in keys:
        keys.remove("teacher_energy_hessian_projected")
        keys.add("teacher_energy_hessian")
    return data.collate(frames, buckets, dtype, target_keys=keys, num_probes=probes,
                        include_extra_labels=False)


@dataclass
class Stream:
    domain: object
    buckets: list
    dtype: str
    size: int
    seed: int | None
    budgets: dict
    teacher: object
    num_probes: int | None
    sampling: dict | None
    bucket_plans: dict[str, BucketPlan] = field(default_factory=dict)

    def identity(self):
        cfg = self.domain.config
        sampler = dict(shuffle_seed=self.seed, batch_size=self.size, sampling=self.sampling,
                       buckets=[asdict(b) for b in self.buckets], **self.budgets,
                       bucket_width=cfg.get("bucket_width"), bucket_by_pbc=cfg.get("bucket_by_pbc", False),
                       weight=self.domain.weight, distillation=self.teacher.identity if self.teacher else None)
        # Keep the exact pre-bucketing identity for default and manual capacities.
        if self.bucket_plans:
            sampler["bucketing"] = {split: plan.identity() for split, plan in self.bucket_plans.items()}
        return sampler

    def plan(self, epoch):
        if self.bucket_plans:
            return self.bucket_plans["train"].batches(seed=self.seed, epoch=epoch)
        cfg = self.domain.config
        return data.plan(self.domain.train, self.size, self.buckets, seed=self.seed,
                         epoch=epoch, bucket_width=cfg.get("bucket_width"),
                         bucket_by_pbc=cfg.get("bucket_by_pbc", False), **self.budgets)

    def batch(self, indices, targets, step, training=True):
        split = "train" if training else "validation"
        source = getattr(self.domain, split)
        frames = [source[i] for i in indices]
        buckets = self.bucket_plans[split].buckets if self.bucket_plans else self.buckets
        batch = collate(frames, buckets, self.dtype, targets, self.num_probes, self.teacher)
        if self.teacher:
            batch = self.teacher.apply(batch, step=step, training=training, frames=frames)
        if self.sampling and distill.INDICES not in batch and any(
            t.prediction == distill.SAMPLED for t in targets
        ):
            batch[distill.INDICES] = distill.sample_rows(batch, step=step if training else 0, **self.sampling)
        return batch

    def validation(self, targets, step):
        if self.bucket_plans:
            batches = self.bucket_plans["validation"].batches()
        else:
            batches = data.plan(self.domain.validation, self.size, self.buckets, **self.budgets)
        for ids in batches:
            yield self.batch(ids, targets, step, training=False)


def _bucket_plans(domain, size, budgets, manual):
    """Plan from the actual directed graphs once, independently for each split."""
    config = domain.config
    options = auto_options(config.get("batching"), config.get("bucketing"), manual=manual)
    if options is None:
        return {}
    val_size = config.get("val_batch_size")
    plans = {}
    for split, batch_size in (("train", size), ("validation", size if val_size is None else val_size)):
        frames = getattr(domain, split)
        plans[split] = plan_buckets(
            [len(f.numbers) for f in frames], [len(f.edges) for f in frames], batch_size,
            options=options, bucket_width=config.get("bucket_width"),
            pbc=[f.pbc for f in frames] if config.get("bucket_by_pbc") else None,
            **budgets,
        )
    return plans


def prepare(cfg, seed, targets):
    domains = training_domains(cfg["data"], seed=seed)
    if not any(d.weight for d in domains.values()):
        raise ValueError("At least one data domain needs a positive weight")
    sampling = None
    if any(t.prediction == distill.SAMPLED for t in targets):
        sampling = dict(count=cfg["task"].get("hessian_num_samples", 4),
                        mask_key=cfg["task"].get("hessian_mask_key"), seed=seed)
    streams = {}
    for name, domain in domains.items():
        config = domain.config
        size = config.get("batch_size", 8)
        budgets = {k: config.get(k) for k in ("max_atoms_per_batch", "max_edges_per_batch")}
        manual = cfg["jax"]["buckets"]
        plans = _bucket_plans(domain, size, budgets, manual=bool(manual))
        if plans:
            buckets = list(plans["train"].buckets)
        else:
            buckets = data.capacities(domain.train + domain.validation, size, manual, **budgets)
        teacher = distill.prepare(
            {**cfg, "data": config}, {"train": domain.train, "validation": domain.validation},
            domain=name if len(domains) > 1 else None,
        )
        probes = (cfg["task"].get("projected_hessian") or {}).get("num_probes")
        shuffle = seed if config.get("shuffle", True) else None
        streams[name] = Stream(domain, buckets, cfg["jax"]["dtype"], size, shuffle, budgets,
                               teacher, probes, sampling, bucket_plans=plans)
    return domains, streams


def legacy_batch_count(streams, progress):
    """Recover the old cursor only when shuffling cannot change epoch length."""
    if not progress["epoch"]:
        return progress["batch"]
    for stream in streams.values():
        if stream.bucket_plans:
            return None
        if stream.seed is None:
            continue
        capacity, = data.capacities(stream.domain.train, stream.size, [])
        if any(value is not None for value in stream.budgets.values()) or not any(
            bucket.fits(capacity.graphs - 1, capacity.atoms - 1, capacity.edges)
            for bucket in stream.buckets
        ):
            return None
    length = max(len(stream.plan(0)) for stream in streams.values())
    return progress["epoch"] * length + progress["batch"]


def epoch_windows(streams, progress, width, targets):
    """Cycle shorter domains, with one batch from each per position in the window."""
    plans = {name: stream.plan(progress["epoch"]) for name, stream in streams.items()}
    if any(not plan for plan in plans.values()):
        raise ValueError("Every training domain needs at least one batch")
    end = max(map(len, plans.values()))
    for start in range(progress["batch"], end, width):
        stop = min(start + width, end)
        batches = [
            streams[name].batch(plan[i % len(plan)], targets, progress["step"])
            for i in range(start, stop) for name, plan in plans.items()
        ]
        yield stop, stop == end, batches
