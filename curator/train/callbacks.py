import pytorch_lightning as pl
from pytorch_lightning.callbacks import Callback
from torch_ema import ExponentialMovingAverage as EMA
import logging
from math import isfinite
from weakref import ref

logger = logging.getLogger(__name__)


class ModelCheckpoint(pl.callbacks.ModelCheckpoint):
    """Keep the latest restart independent of the ranked validation result."""

    def _save_unranked_last(self, trainer):
        # Lightning 2.6 can omit last.ckpt when no score entered the top k.
        # The guard also covers sanity checks and an already completed save.
        if (self.save_last is True and self._every_n_epochs >= 1
                and (trainer.current_epoch + 1) % self._every_n_epochs == 0
                and not self._should_skip_saving_checkpoint(trainer)):
            self._save_last_checkpoint(trainer, self._monitor_candidates(trainer))

    def on_validation_end(self, trainer, pl_module):
        super().on_validation_end(trainer, pl_module)
        if not self._should_save_on_train_epoch_end(trainer):
            self._save_unranked_last(trainer)

    def on_train_epoch_end(self, trainer, pl_module):
        super().on_train_epoch_end(trainer, pl_module)
        if self._should_save_on_train_epoch_end(trainer):
            self._save_unranked_last(trainer)


class ValidationScheduler(Callback):
    """Advance a metric scheduler once per completed fitting validation loop."""

    def __init__(self, monitor):
        self.monitor = monitor
        self.scheduler = None
        self.last_validation_step = None
        self._pending_state = None

    @property
    def state_key(self):
        return f"{type(self).__qualname__}[monitor={self.monitor}]"

    def on_fit_start(self, trainer, pl_module):
        self.scheduler = getattr(pl_module, "_validation_scheduler", None)
        if self.scheduler is not None and self._pending_state is not None:
            self.scheduler.load_state_dict(self._pending_state)
            self._pending_state = None

    def on_validation_end(self, trainer, pl_module):
        if self.scheduler is None or trainer.sanity_checking or trainer.state.fn != "fit":
            return
        if getattr(pl_module, "schedule_before_checkpoint", False):
            if trainer.fast_dev_run or pl_module._pending_batches:
                return
            from curator.core.training import Monitor

            value = Monitor(self.monitor).value(pl_module.validation_metrics)
            self.scheduler.step(value)
            self.last_validation_step = trainer.global_step
            return
        metrics = trainer.callback_metrics
        if self.monitor not in metrics:
            raise RuntimeError(f"Validation scheduler metric {self.monitor!r} is missing; available: {list(metrics)}")
        self.scheduler.step(metrics[self.monitor])
        self.last_validation_step = trainer.global_step

    def state_dict(self):
        return {
            "scheduler": self.scheduler.state_dict() if self.scheduler is not None else self._pending_state,
            "last_validation_step": self.last_validation_step,
        }

    def load_state_dict(self, state_dict):
        self._pending_state = state_dict.get("scheduler")
        self.last_validation_step = state_dict.get("last_validation_step")
        if self.scheduler is not None and self._pending_state is not None:
            self.scheduler.load_state_dict(self._pending_state)
            self._pending_state = None

    def on_load_checkpoint(self, trainer, pl_module, checkpoint):
        # Curator previously registered its single plateau scheduler with Lightning.
        if self.state_key not in checkpoint.get("callbacks", {}) and checkpoint.get("lr_schedulers"):
            self.load_state_dict({"scheduler": checkpoint["lr_schedulers"][0]})


class DistillLossWeightSchedule(Callback):
    """Reduce an auxiliary loss once after an eligible fit validation."""

    def __init__(self, output_name: str, monitor: str, reference_value: float,
                 relative_tolerance: float = 0.05, factor: float = 0.5) -> None:
        super().__init__()
        self.output_name = str(output_name)
        self.monitor = str(monitor)
        self.reference_value = float(reference_value)
        self.relative_tolerance = float(relative_tolerance)
        self.factor = float(factor)
        if not isfinite(self.reference_value) or self.reference_value < 0:
            raise ValueError("reference_value must be finite and nonnegative.")
        if not isfinite(self.relative_tolerance) or self.relative_tolerance < 0:
            raise ValueError("relative_tolerance must be finite and nonnegative.")
        if not 0 < self.factor <= 1:
            raise ValueError("factor must be in (0, 1].")
        self.reduced = False
        self.original_weight = None
        self.reduced_epoch = None
        self.reduced_step = None

    @property
    def state_key(self) -> str:
        return f"{type(self).__qualname__}:{self.output_name}:{self.monitor}"

    def _output(self, pl_module):
        matches = [out for out in pl_module.outputs if out.name == self.output_name]
        if len(matches) != 1:
            names = [out.name for out in pl_module.outputs]
            raise ValueError(f"Expected one task output named {self.output_name!r}, got {names}.")
        return matches[0]

    def on_fit_start(self, trainer, pl_module):
        output = self._output(pl_module)
        if self.original_weight is None:
            self.original_weight = float(output.loss_weight)
        output.loss_weight = self.original_weight * (self.factor if self.reduced else 1.)

    def on_train_start(self, trainer, pl_module):
        # Some Lightning strategies restore callback state after on_fit_start.
        self.on_fit_start(trainer, pl_module)

    def on_validation_end(self, trainer, pl_module):
        from curator.core.training import Monitor

        if (self.reduced or trainer.sanity_checking or trainer.state.fn != "fit"
                or trainer.fast_dev_run or getattr(pl_module, "_pending_batches", None)):
            return
        # LitNNP finalizes its current validation metrics after callback
        # on_validation_epoch_end. Lightning's cache can still have stale labels.
        metrics = getattr(pl_module, "validation_metrics", None)
        if metrics is None:
            metrics = trainer.callback_metrics
        key = self.monitor
        if key not in metrics and f"{key}_epoch" in metrics:
            key += "_epoch"
        try:
            value = Monitor(key).value(metrics)
        except ValueError as exc:
            logger.warning("Skipping %s weight update. %s", self.output_name, exc)
            return
        threshold = self.reference_value * (1. + self.relative_tolerance)
        if value >= threshold:
            return
        output = self._output(pl_module)
        output.loss_weight = self.original_weight * self.factor
        self.reduced = True
        self.reduced_epoch = int(trainer.current_epoch)
        self.reduced_step = int(trainer.global_step)
        logger.info("Reduced %s weight from %.8g to %.8g at step %d (%s %.8g < %.8g).",
                    self.output_name, self.original_weight, output.loss_weight,
                    self.reduced_step, key, value, threshold)
        if trainer.is_global_zero:
            for sink in trainer.loggers:
                sink.log_metrics({f"{self.output_name}_loss_weight": output.loss_weight},
                                 step=self.reduced_step)

    def state_dict(self):
        return dict(reduced=self.reduced, original_weight=self.original_weight,
                    reduced_epoch=self.reduced_epoch, reduced_step=self.reduced_step)

    def load_state_dict(self, state_dict):
        self.reduced = bool(state_dict.get("reduced", False))
        self.original_weight = state_dict.get("original_weight")
        self.reduced_epoch = state_dict.get("reduced_epoch")
        self.reduced_step = state_dict.get("reduced_step")


class ExponentialMovingAverage(Callback):
    def __init__(self, decay: float, use_num_updates: bool=True, *args, **kwargs):
        self.decay = decay
        self.ema = None
        self.use_num_updates = use_num_updates
        self._to_load = None
        self._model_ref = None

    def setup(self, trainer, pl_module, stage):
        if stage == "fit":
            self._to_load = None

    def on_fit_start(self, trainer: "pl.Trainer", pl_module: "pl.LightningModule"):
        self._model_ref = ref(pl_module.model)
        self.ema = EMA(pl_module.model.parameters(), decay=self.decay, use_num_updates=self.use_num_updates)
        self._load_fit_state(pl_module)

    def _load_fit_state(self, pl_module):
        if self._to_load is None:
            return
        self.ema.load_state_dict(self._to_load)
        self._to_load = None
        # Validation checkpoints hold the averaged model and the raw optimizer
        # weights here. Older raw checkpoints can carry a stale backup.
        if self.ema.collected_params is not None and all(
            param.equal(shadow)
            for param, shadow in zip(pl_module.model.parameters(), self.ema.shadow_params)
        ):
            self.ema.restore()
        self.ema.collected_params = None

    def _use_average(self):
        self._restore_weights()
        self.ema.store()
        self.ema.copy_to()

    def _restore_weights(self):
        if self.ema is not None and self.ema.collected_params is not None:
            self.ema.restore()
            self.ema.collected_params = None

    def on_train_start(self, trainer, pl_module):
        # Some strategies restore callbacks after on_fit_start.
        self._load_fit_state(pl_module)

    def on_train_epoch_start(self, trainer, pl_module):
        self._restore_weights()

    def on_train_batch_start(self, trainer, pl_module, batch, batch_idx):
        self._restore_weights()

    def on_train_batch_end(self, trainer, pl_module, *args, **kwargs):
        if getattr(pl_module, '_optimizer_updated', True):
            self.ema.update()

    def on_validation_epoch_start(self, trainer, pl_module):
        if trainer.state.fn == "fit":
            self._load_fit_state(pl_module)
            self._use_average()
        else:
            self._use_in_memory_average(trainer, pl_module)

    def on_validation_end(self, trainer, pl_module):
        # Fitting checkpoints can run at validation end or train epoch end.
        # Keep the evaluated weights until all checkpoint hooks have run.
        if trainer.sanity_checking or trainer.state.fn != "fit":
            self._restore_weights()

    def on_fit_end(self, trainer, pl_module):
        self._restore_weights()

    def _use_in_memory_average(self, trainer, pl_module):
        if self._model_ref is None or self._model_ref() is not pl_module.model:
            return
        if trainer.ckpt_path is None:
            self._use_average()
        else:
            # Lightning replaced the fitted parameters with checkpoint weights.
            self._model_ref = None
            self.ema = None

    def on_test_start(self, trainer, pl_module):
        self._use_in_memory_average(trainer, pl_module)

    def on_test_end(self, trainer, pl_module):
        self._restore_weights()

    def on_predict_start(self, trainer, pl_module):
        self._use_in_memory_average(trainer, pl_module)

    def on_predict_end(self, trainer, pl_module):
        self._restore_weights()

    def on_exception(self, trainer, pl_module, exception):
        self._restore_weights()

    def load_state_dict(self, state_dict):
        self._to_load = state_dict.get("ema")

    def state_dict(self):
        state = self.ema.state_dict() if self.ema is not None else self._to_load
        return {"ema": state}


class FreezeSchedule(Callback):
    def __init__(self, stages=None):
        self.stages = sorted(
            [dict(stage) for stage in (stages or [])],
            key=lambda stage: int(stage.get("start_epoch", 0)),
        )
        self._applied_stage_indices = set()

    def on_fit_start(self, trainer: "pl.Trainer", pl_module: "pl.LightningModule"):
        self._apply_due_stages(trainer, pl_module, include_past=True)

    def on_train_epoch_start(self, trainer: "pl.Trainer", pl_module: "pl.LightningModule") -> None:
        self._apply_due_stages(trainer, pl_module, include_past=False)

    def _apply_due_stages(
        self,
        trainer: "pl.Trainer",
        pl_module: "pl.LightningModule",
        *,
        include_past: bool,
    ) -> None:
        current_epoch = int(getattr(trainer, "current_epoch", 0))
        for index, stage in enumerate(self.stages):
            if index in self._applied_stage_indices:
                continue
            start_epoch = int(stage.get("start_epoch", 0))
            if start_epoch > current_epoch:
                continue
            if not include_past and start_epoch != current_epoch:
                continue
            self._apply_stage(trainer, pl_module, stage)
            self._applied_stage_indices.add(index)

    def _apply_stage(self, trainer: "pl.Trainer", pl_module: "pl.LightningModule", stage) -> None:
        module_groups = getattr(pl_module.model, "module_groups")()
        freeze_summary = self._set_trainable(module_groups, stage.get("freeze"), trainable=False)
        unfreeze_summary = self._set_trainable(module_groups, stage.get("unfreeze"), trainable=True)
        lr_summary = self._set_group_lrs(trainer, stage.get("lr"))
        self._log_stage(stage, freeze_summary, unfreeze_summary, lr_summary)

    def _set_trainable(self, module_groups, names, *, trainable: bool):
        requested = self._normalize_group_names(names)
        if not requested:
            return []
        selected = self._select_groups(module_groups, requested, kind="module")
        summaries = []
        for group_name in requested:
            modules = selected.get(group_name)
            if not modules:
                continue
            summaries.append(self._set_group_trainable(group_name, modules, trainable=trainable))
        return summaries

    def _set_group_trainable(self, group_name, modules, *, trainable: bool):
        modules = list(modules)
        seen = set()
        total_tensors = 0
        changed_tensors = 0
        total_elements = 0
        changed_elements = 0
        for module in modules:
            for parameter in module.parameters():
                param_id = id(parameter)
                if param_id in seen:
                    continue
                seen.add(param_id)
                total_tensors += 1
                total_elements += parameter.numel()
                if bool(parameter.requires_grad) != bool(trainable):
                    changed_tensors += 1
                    changed_elements += parameter.numel()
                parameter.requires_grad_(trainable)
        return {
            "group": str(group_name),
            "trainable": bool(trainable),
            "modules": len(modules),
            "params": total_tensors,
            "updated_params": changed_tensors,
            "scalars": total_elements,
            "updated_scalars": changed_elements,
        }

    def _set_group_lrs(self, trainer: "pl.Trainer", lr_overrides):
        if not lr_overrides:
            return []
        optimizer_groups = {}
        for optimizer in getattr(trainer, "optimizers", []):
            for group in optimizer.param_groups:
                name = group.get("name")
                if name is None:
                    continue
                optimizer_groups.setdefault(str(name), []).append(group)
        selected = self._select_groups(optimizer_groups, lr_overrides.keys(), kind="optimizer")
        summaries = []
        for group_name, lr in dict(lr_overrides).items():
            groups = selected.get(str(group_name))
            if not groups:
                continue
            old_lrs = sorted({float(group.get("lr", 0.0)) for group in groups})
            new_lr = float(lr)
            for group in groups:
                group["lr"] = new_lr
            summaries.append(
                {
                    "group": str(group_name),
                    "old_lrs": old_lrs,
                    "new_lr": new_lr,
                    "optimizer_groups": len(groups),
                }
            )
        return summaries

    def _normalize_group_names(self, names):
        if names is None:
            return []
        if isinstance(names, str):
            return [names]
        return [str(name) for name in names]

    def _select_groups(self, available_groups, requested_names, *, kind: str):
        available = {str(name): value for name, value in dict(available_groups).items()}
        requested = [str(name) for name in requested_names]
        missing = sorted(name for name in requested if name not in available)
        if missing:
            raise KeyError(
                f"Unknown {kind} group names: {missing}. "
                f"Available groups: {sorted(available)}"
            )
        return {name: available[name] for name in requested if name in available}

    def _log_stage(self, stage, freeze_summary, unfreeze_summary, lr_summary) -> None:
        epoch = int(stage.get("start_epoch", 0))
        logger.info("")
        logger.info("Applying freeze schedule stage at epoch %s", epoch)

        trainability_rows = [("freeze", summary) for summary in freeze_summary]
        trainability_rows.extend(("unfreeze", summary) for summary in unfreeze_summary)
        if trainability_rows:
            logger.info("  Trainability updates:")
            logger.info(
                "    %-10s %-20s %8s %8s %16s %10s %16s",
                "action",
                "group",
                "modules",
                "params",
                "updated_params",
                "scalars",
                "updated_scalars",
            )
            for action, summary in trainability_rows:
                logger.info(
                    "    %-10s %-20s %8d %8d %16d %10d %16d",
                    action,
                    summary["group"],
                    summary["modules"],
                    summary["params"],
                    summary["updated_params"],
                    summary["scalars"],
                    summary["updated_scalars"],
                )

        if lr_summary:
            logger.info("  Learning-rate updates:")
            logger.info(
                "    %-20s %14s %14s %12s",
                "group",
                "old_lr",
                "new_lr",
                "opt_groups",
            )
            for summary in lr_summary:
                old = ", ".join(f"{lr:.6g}" for lr in summary["old_lrs"])
                logger.info(
                    "    %-20s %14s %14.6g %12d",
                    summary["group"],
                    old,
                    summary["new_lr"],
                    summary["optimizer_groups"],
                )

        if not trainability_rows and not lr_summary:
            logger.info("  no freeze, unfreeze, or lr updates in this stage")
