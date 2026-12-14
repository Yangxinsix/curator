"""Adapt the standard Curator callbacks to Lightning's validation lifecycle."""

from dataclasses import asdict, replace
import logging
import math
from pathlib import Path
import shutil
from time import perf_counter

from hydra.utils import instantiate
from omegaconf import OmegaConf
import pytorch_lightning as pl
import torch

from curator.core.training import Decision, Monitor, Policy, TrainingState, Validation, decide
from .callbacks import ModelCheckpoint as RestartCheckpoint


# Keep the Lightning class names. Its state keys use __qualname__, the
# monitor and the trigger settings, so existing callback states still load.
class ModelCheckpoint(RestartCheckpoint):
    """Lightning handles checkpoint timing, serialization and file retention."""

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        super().on_train_batch_end(trainer, pl_module, outputs, batch, batch_idx)
        if (trainer.max_steps < 0 or trainer.global_step != trainer.max_steps
                or self.save_last is not True or trainer.fast_dev_run or pl_module._pending_batches):
            return
        # Lightning marks the epoch processed before on_train_epoch_end even
        # when max_steps left a suffix. Save while the loader can still resume
        # in this epoch. A validation due now must save after its scheduler.
        every = trainer.check_val_every_n_epoch
        if trainer.enable_validation and (every is None or (trainer.current_epoch + 1) % every == 0):
            index = trainer.fit_loop.total_batch_idx if every is None else batch_idx
            if (index + 1) % trainer.val_check_batch == 0:
                return
        self._save_last_checkpoint(trainer, self._monitor_candidates(trainer))

    def on_validation_end(self, trainer, pl_module):
        if self.management.event is not None and not self.management.event.eligible:
            return
        super().on_validation_end(trainer, pl_module)

    def on_train_epoch_end(self, trainer, pl_module):
        event = self.management.event
        if event is not None and event.eligible and event.global_step == trainer.global_step:
            return super().on_train_epoch_end(trainer, pl_module)
        # The final batch can fall between validations. Ask Lightning for
        # a restart point without ranking stale validation scores again.
        if (self.save_last is True and not pl_module._pending_batches
                and not self._should_skip_saving_checkpoint(trainer)):
            self._save_last_checkpoint(trainer, self._monitor_candidates(trainer))

    def check_monitor_top_k(self, trainer, current=None):
        run = self.management
        if current is None or run.event is None or run.event.global_step != trainer.global_step:
            return False
        return trainer.strategy.reduce_boolean_decision(run.decision.save_best)


class EarlyStopping(pl.callbacks.EarlyStopping):
    """Publish the shared decision through Lightning's normal stop signal."""

    def on_validation_end(self, trainer, pl_module):
        run = self.management
        if trainer.sanity_checking or trainer.fast_dev_run or trainer.state.fn != "fit":
            return
        if run.state.stop_best is not None:
            self.best_score = torch.tensor(run.state.stop_best, dtype=torch.float64)
        self.wait_count = run.state.bad_epochs
        if trainer.strategy.reduce_boolean_decision(run.decision.should_stop, all=False):
            self.stopped_epoch = trainer.current_epoch
            trainer.should_stop = True


def make_trainer(config):
    """Bind only the supported preset policies. Keep custom Lightning hooks intact."""
    spec = OmegaConf.to_container(config, resolve=True)
    entries = [entry for entry in spec.get("callbacks") or [] if entry]
    if spec.get("logger") is False:
        # Lightning's LR monitor requires an external logger.
        entries = [c for c in entries if c.get("_target_") != "pytorch_lightning.callbacks.LearningRateMonitor"]
    spec["callbacks"] = entries
    options = {
        "ModelCheckpoint": {"monitor", "mode", "save_top_k", "save_last", "dirpath", "filename"},
        "EarlyStopping": {"monitor", "mode", "min_delta", "patience"},
    }
    for kind, supported in options.items():
        matches = [c for c in entries if c.get("_target_") == "pytorch_lightning.callbacks." + kind]
        if len(matches) != 1:
            continue
        entry = matches[0]
        if set(entry) - supported - {"_target_"} or not str(entry.get("monitor")).startswith("val_"):
            continue
        if entry.get("save_top_k", 1) != 1 or entry.get("save_last") == "link" or "://" in str(entry.get("dirpath")):
            continue
        entry["_target_"] = __name__ + "." + kind
        if kind == "EarlyStopping":
            entry["check_on_train_epoch_end"] = False
        elif isinstance(spec.get("val_check_interval"), int) or spec.get("max_steps", -1) > 0:
            # Integer 1 means every batch. Step-limited fits also need to
            # resume before Lightning advances the processed epoch counter.
            entry["save_on_train_epoch_end"] = False

    trainer = instantiate(spec)
    run = TrainingManager(trainer)
    trainer.callbacks.insert(0, run)
    return trainer, run


def _local_best(trainer, checkpoint):
    """Carry an earlier best into the new run, even if it never improves."""
    if not checkpoint.best_model_path:
        return None
    source = Path(checkpoint.best_model_path)
    if not source.is_file() and trainer.ckpt_path:
        source = Path(trainer.ckpt_path).with_name(source.name)
    if not source.is_file():
        return None
    folder = Path(checkpoint.dirpath)
    if source.parent.resolve() == folder.resolve():
        return str(source)
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / source.name
    version = 0
    while target.exists():
        version += 1
        target = folder / f"{source.stem}-previous-{version}.ckpt"
    shutil.copyfile(source, target)
    return str(target)


class TrainingManager(pl.Callback):
    """Observe actual optimizer calls and decide once per completed validation."""

    def __init__(self, trainer):
        for callback in trainer.callbacks:
            if isinstance(callback, (ModelCheckpoint, EarlyStopping)):
                callback.management = self
        checkpoint = next((c for c in trainer.callbacks if isinstance(c, ModelCheckpoint)), None)
        early = next((c for c in trainer.callbacks if isinstance(c, EarlyStopping)), None)
        self.policy = Policy(
            checkpoint=Monitor(checkpoint.monitor, checkpoint.mode) if checkpoint else None,
            early_stopping=Monitor(early.monitor, early.mode) if early else None,
            patience=early.patience if early else 0,
            min_delta=abs(early.min_delta) if early else 0.,
            min_epochs=trainer.min_epochs or 0,
        )
        self.state = TrainingState()
        self.identity = {}
        self.decision = Decision()
        self.event = None
        self.batches = self.updates = 0
        self.bucket_usage = {}
        self.epoch_times = []
        self.resumable = False
        self._hook = None

    def state_dict(self):
        return dict(policy=asdict(self.policy), state=asdict(self.state), identity=self.identity,
                    batches=self.batches, updates=self.updates, bucket_usage=self.bucket_counts())

    def bucket_counts(self):
        """Transfer counters at checkpoints, never synchronize a GPU on each training step."""
        return {shape: {key: int(value) for key, value in row.items()}
                for shape, row in self.bucket_usage.items()}

    def load_state_dict(self, state_dict):
        if state_dict["policy"] != asdict(self.policy):
            raise ValueError("Cannot resume with a changed validation policy. Use weights mode for a new run.")
        for key, digest in state_dict.get("identity", {}).items():
            if digest != self.identity.get(key):
                raise ValueError(f"Cannot resume Torch checkpoint: {key} changed. Use weights mode for a new run.")
        self.state = TrainingState(**state_dict["state"])
        self.batches = state_dict["batches"]
        self.updates = state_dict["updates"]
        self.bucket_usage = state_dict.get("bucket_usage", {})

    def on_load_checkpoint(self, trainer, pl_module, checkpoint):
        previous = checkpoint.get("callbacks", {})
        if self.state_key in previous:
            return
        # Pre-management Lightning checkpoints have no reliable count of
        # skipped optimizer steps. Preserve the original callback scores.
        self.batches = self.updates = None
        best = stop_best = None
        wait = 0
        if self.policy.checkpoint:
            saved = previous.get(trainer.checkpoint_callback.state_key, {})
            best = saved.get("best_model_score")
        if self.policy.early_stopping:
            saved = previous.get(trainer.early_stopping_callback.state_key, {})
            stop_best, wait = saved.get("best_score"), saved.get("wait_count", 0)
        self.state = TrainingState(best=float(best) if best is not None else None, bad_epochs=wait,
                                   stop_best=float(stop_best) if stop_best is not None and math.isfinite(stop_best) else None)

    def on_train_start(self, trainer, pl_module):
        # Lightning 2.5 can finish the saved epoch during FitLoop.reset but
        # leave its mid-epoch flag set after a final batch without validation.
        # The new epoch then skips its start hook and may replay validation
        # before shuffling. Clear that flag only if the epoch already closed.
        fit = trainer.fit_loop
        loop = fit.epoch_loop
        if (getattr(fit, "restarted_mid_epoch", False)
                and getattr(loop, "restarted_on_train_batch_end", False)
                and loop.batch_progress.is_last_batch
                and fit.epoch_progress.current.completed == fit.epoch_progress.current.started):
            fit.reset_restart_stage()
            loop.restarting = False
            # The skipped restart branch normally accounts for the last
            # optimizer step in the logger, after the checkpoint was written.
            if getattr(loop, "_batches_that_stepped", None) == trainer.global_step - 1:
                loop._batches_that_stepped += 1

        checkpoint = trainer.checkpoint_callback
        if self.policy.checkpoint and self.state.best is not None:
            path = _local_best(trainer, checkpoint) if trainer.is_global_zero else None
            path = trainer.strategy.broadcast(path)
            if not path:
                logging.getLogger(__name__).warning("Previous best checkpoint unavailable. Ranking resumed validations.")
                self.state = replace(self.state, best=None, best_validation=None)
                checkpoint.best_model_path, checkpoint.best_model_score = "", None
                checkpoint.best_k_models = {}
            else:
                score = torch.tensor(self.state.best, dtype=torch.float64)
                checkpoint.best_model_path = checkpoint.kth_best_model_path = path
                checkpoint.best_model_score = checkpoint.kth_value = score
                checkpoint.best_k_models = {path: score}
        optimizer, = trainer.optimizers
        if hasattr(optimizer, "register_step_post_hook"):
            self._hook = optimizer.register_step_post_hook(self._step_finished)

    def _step_finished(self, optimizer, args, kwargs):
        self._stepped = True

    def on_train_epoch_start(self, trainer, pl_module):
        self.epoch_times.append(perf_counter())

    def on_train_end(self, trainer, pl_module):
        self.epoch_times.append(perf_counter())

    def teardown(self, trainer, pl_module, stage):
        if self._hook is not None:
            self._hook.remove()
            self._hook = None

    def on_train_batch_start(self, trainer, pl_module, batch, batch_idx):
        if not self.epoch_times:  # Lightning skips on_train_epoch_start on a mid-epoch restart.
            self.epoch_times.append(perf_counter())
        self._stepped = self._hook is None
        if trainer.is_global_zero and isinstance(batch, dict):
            if "n_atoms" in batch and "graph_mask" not in batch:
                return
            for part in ((batch,) if "graph_mask" in batch else batch.values()):
                if not isinstance(part, dict) or not {"graph_mask", "node_mask", "edge_mask"} <= part.keys():
                    continue
                masks = [part[name] for name in ("graph_mask", "node_mask", "edge_mask")]
                shape = "x".join(str(len(m)) for m in masks)
                row = self.bucket_usage.setdefault(shape, dict(steps=0, graphs=0, atoms=0, edges=0))
                row["steps"] += 1
                for name, mask in zip(("graphs", "atoms", "edges"), masks):
                    row[name] += mask.sum()

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        # A zero-label window can still call optimizer.step(). Conversely,
        # GradScaler can skip the call even when labels were present.
        pl_module._optimizer_updated = pl_module._optimizer_updated and self._stepped
        if self.batches is not None:
            self.batches += 1
        if self.updates is not None and pl_module._optimizer_updated:
            self.updates += 1

    def on_validation_start(self, trainer, pl_module):
        self.sequence = self.state.last_validation + 1
        self.decision = Decision()

    def on_validation_end(self, trainer, pl_module):
        if trainer.sanity_checking or trainer.state.fn != "fit":
            return
        self.event = Validation(
            self.sequence, trainer.current_epoch + 1, self.batches, self.updates,
            trainer.global_step, pl_module.validation_metrics,
            eligible=not trainer.fast_dev_run and not pl_module._pending_batches,
        )
        self.state, self.decision = decide(self.policy, self.state, self.event)

    def on_save_checkpoint(self, trainer, pl_module, checkpoint):
        self.resumable = "optimizer_states" in checkpoint and not pl_module._pending_batches
