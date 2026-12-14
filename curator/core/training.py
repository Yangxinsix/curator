"""Validation policy shared by native training engines. No framework or I/O."""

from collections.abc import Mapping
from dataclasses import asdict, dataclass
from math import isfinite


def validate_scheduler_interval(interval: str, *, plateau: bool | None = None) -> None:
    """Validate scheduler timing without importing an optimizer implementation."""
    if interval not in ("auto", "step", "epoch", "validation"):
        raise ValueError("task.scheduler_interval must be auto, step, epoch or validation")
    if plateau is True and interval == "step":
        raise ValueError("task.scheduler_interval=step requires a scheduler independent of validation metrics")
    if plateau is False and interval == "validation":
        raise ValueError("task.scheduler_interval=validation requires ReduceLROnPlateau")


@dataclass(frozen=True)
class Monitor:
    name: str = "val_total_loss"
    mode: str = "min"

    def __post_init__(self):
        if not isinstance(self.name, str) or not self.name.strip() or self.mode not in ("min", "max"):
            raise ValueError("A monitor requires a metric name and mode 'min' or 'max'")

    def value(self, metrics):
        score = metrics.get(self.name)
        key, slash, domain = self.name.partition("/")
        if key.endswith("_loss") and metrics.get(key[:-5] + "_count" + slash + domain) == 0:
            raise ValueError(f"Monitor {self.name!r} has no valid observations")
        if score is None or not isfinite(score):
            raise ValueError(
                f"Monitor {self.name!r} is missing or non-finite. "
                f"Check validation labels. Available: {sorted(metrics)}"
            )
        return float(score)

    def improved(self, value, best, delta=0.):
        if best is None:
            return True
        return value + delta < best if self.mode == "min" else value - delta > best


@dataclass(frozen=True)
class Policy:
    checkpoint: Monitor | None = Monitor()
    early_stopping: Monitor | None = None
    patience: int = 0
    min_delta: float = 0.
    min_epochs: int = 0

    def __post_init__(self):
        if self.patience < 0 or self.min_epochs < 0 or not isfinite(self.min_delta) or self.min_delta < 0:
            raise ValueError("patience, min_epochs and finite min_delta must be nonnegative")


@dataclass(frozen=True)
class Validation:
    """An eligible event is numbered independently of optimizer steps.

    Epoch is one-based. Counts are cumulative. Older checkpoints may lack
    enough information to reconstruct the true batch or update count.
    """

    sequence: int
    epoch: int
    batches: int | None
    updates: int | None
    global_step: int | None
    metrics: Mapping[str, float]
    eligible: bool = True


@dataclass(frozen=True)
class TrainingState:
    last_validation: int = 0
    best: float | None = None
    best_validation: int | None = None
    stop_best: float | None = None
    bad_epochs: int = 0  # Number of eligible validation checks, including intra-epoch checks.


@dataclass(frozen=True)
class Decision:
    save_best: bool = False
    should_stop: bool = False


def decide(policy: Policy, state: TrainingState, event: Validation) -> tuple[TrainingState, Decision]:
    """Evaluate a validation once. Ranking and patience can use different scores."""
    if not event.eligible or event.sequence <= state.last_validation:
        return state, Decision()
    best, best_at = state.best, state.best_validation
    stop_best, wait = state.stop_best, state.bad_epochs
    save = stop = False
    if policy.checkpoint is not None:
        score = policy.checkpoint.value(event.metrics)
        save = policy.checkpoint.improved(score, best)
        if save:
            best, best_at = score, event.sequence
    if policy.early_stopping is not None:
        value = policy.early_stopping.value(event.metrics)
        if policy.early_stopping.improved(value, stop_best, policy.min_delta):
            stop_best, wait = value, 0
        else:
            wait += 1
            stop = wait >= policy.patience and event.epoch >= policy.min_epochs
    return TrainingState(event.sequence, best, best_at, stop_best, wait), Decision(save, stop)


def training_record(engine, policy, state, event, *, artifacts, properties, domains,
                    status="completed", resumable=True, reporting=None):
    """Build the same serializable manifest section for all three entry points."""
    from .validation import UNITS, metric_info

    metrics = {key: value if isfinite(value) else None for key, value in event.metrics.items()}
    monitor = None
    if policy.checkpoint:
        name = policy.checkpoint.name
        monitor = dict(
            **asdict(policy.checkpoint), best=state.best, best_validation=state.best_validation,
            value=metrics.get(name), **metric_info(name, metrics, properties, engine=engine, domains=domains),
        )
    stop = None
    if policy.early_stopping:
        stop = dict(**asdict(policy.early_stopping), patience=policy.patience, min_delta=policy.min_delta,
                    min_epochs=policy.min_epochs, best=state.stop_best, wait_count=state.bad_epochs)
    return dict(
        schema=1, engine=engine, status=status, resumable=bool(resumable and artifacts.get("last_checkpoint")),
        reporting=reporting or {}, units={key: UNITS.get(prop) for key, prop in properties.items()},
        progress=dict(epoch=event.epoch, batches=event.batches, updates=event.updates,
                      global_step=event.global_step, validation=state.last_validation, eligible=event.eligible),
        domains=domains, metrics=metrics, monitor=monitor, early_stopping=stop, artifacts=artifacts,
    )
