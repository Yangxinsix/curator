"""Fine-tuning policies for flat JAX parameter trees. No Torch model is loaded."""

from dataclasses import dataclass
import math

import jax
import jax.numpy as jnp
import numpy as np


def parameter_groups(model):
    """Map every parameter name to an optimizer group, including frozen weights."""
    if hasattr(model, "parameter_groups"):
        groups = model.parameter_groups()
        if set(groups) != set(model.shapes()):
            raise ValueError("parameter_groups must cover the complete parameter tree")
        return groups
    return {
        name: "readout" if name.startswith("readout.") else "representation"
        for name in model.shapes()
    }


def trainable_mask(model):
    """A static boolean per flat parameter, also used to exclude AdamW decay."""
    if hasattr(model, "trainable_mask"):
        return model.trainable_mask()
    return dict.fromkeys(model.shapes(), True)


def linear_targets(model):
    """Only opt in actual linear maps, never arbitrary rank-two tensors."""
    from .painn import PaiNN

    shapes = model.shapes()
    if hasattr(model, "lora_targets"):
        targets = model.lora_targets()
    elif isinstance(model, PaiNN):
        targets = {
            name: name.split(".", 1)[0] for name in shapes
            if name.startswith(("message_layers.", "update_layers.", "readout."))
            and name.endswith(".weight")
        }
    else:
        targets = {}
    for name, group in targets.items():
        if not group or name not in shapes or len(shapes[name]) != 2 or min(shapes[name]) < 1:
            raise ValueError(f"LoRA requires a named two-dimensional linear map, got {name!r}")
    return targets


def _select_targets(model, requested):
    available = linear_targets(model)
    if not available:
        raise ValueError(f"{type(model).__name__} has no declared LoRA linear maps")
    if not requested:
        return tuple(sorted(available))
    if isinstance(requested, str):
        requested = [requested]
    selected = set()
    groups = parameter_groups(model)
    for group in requested:
        matched = {
            name for name, target in available.items()
            if group in (target, groups[name])
        }
        if not matched:
            raise ValueError(f"No linear maps match wrapper.lora_target_groups entry {group!r}")
        selected.update(matched)
    return tuple(sorted(selected))


def _module(weight):
    return weight.removesuffix(".weight")


def _factors(weight):
    module = _module(weight)
    return module + ".lora_A", module + ".lora_B"


@dataclass(frozen=True)
class FineTune:
    """Wrap a model without changing its readout, derivatives or batch layout."""

    base: object
    mode: str
    targets: tuple[str, ...] = ()
    rank: int = 16
    alpha: float = 16.0
    freeze_base: bool = True

    @property
    def cutoff(self):
        return self.base.cutoff

    def shapes(self):
        shapes = dict(self.base.shapes())
        for name in self.targets:
            a, b = _factors(name)
            if a in shapes or b in shapes:
                raise ValueError(f"Duplicate LoRA parameters for {name}")
            rows, cols = shapes[name]
            rank = min(self.rank, rows, cols)
            shapes[a], shapes[b] = (rows, rank), (rank, cols)
        return shapes

    def parameter_groups(self):
        groups = dict(parameter_groups(self.base))
        for name in self.targets:
            groups.update(dict.fromkeys(_factors(name), "adapter"))
        return groups

    def trainable_mask(self):
        mask = dict(trainable_mask(self.base))
        if self.mode == "head_only":
            return {name: mask[name] and group == "readout"
                    for name, group in self.parameter_groups().items()}
        for name in self.targets:
            if self.freeze_base:
                mask[name] = False
                bias = _module(name) + ".bias"
                if bias in mask:
                    mask[bias] = False
            mask.update(dict.fromkeys(_factors(name), True))
        return mask

    def _with_adapters(self, base_params, seed, dtype):
        params = dict(base_params)
        shapes = self.shapes()
        rng = np.random.default_rng(np.random.SeedSequence(seed).spawn(1)[0])
        for name in self.targets:
            a, b = _factors(name)
            # Match Curator's scalar wrapper. The initial low-rank update is zero.
            params[a] = jnp.asarray(rng.standard_normal(shapes[a]) / shapes[a][0], dtype=dtype)
            params[b] = jnp.zeros(shapes[b], dtype=dtype)
        return params

    def initialize(self, seed, dtype):
        return self._with_adapters(self.base.initialize(seed, dtype), seed, dtype)

    def effective_params(self, params):
        mask = self.trainable_mask()
        effective = {
            name: params[name] if mask[name] else jax.lax.stop_gradient(params[name])
            for name in self.base.shapes()
        }
        for name in self.targets:
            a, b = _factors(name)
            rank = params[a].shape[1]
            effective[name] = effective[name] + (params[a] @ params[b]) * (self.alpha / rank)
        return effective

    def atomic_charge(self, params, batch, positions):
        return self.base.atomic_charge(self.effective_params(params), batch, positions)

    def residual_forces(self, params, batch):
        return self.base.residual_forces(self.effective_params(params), batch)

    def atomic_energy(self, params, batch, positions):
        return self.base.atomic_energy(self.effective_params(params), batch, positions)

    def energy(self, params, batch, positions):
        return self.base.energy(self.effective_params(params), batch, positions)

    def predict(self, params, batch):
        return self.base.predict(self.effective_params(params), batch)


def prepare_model(model, cfg):
    """Apply the resolved top-level finetune and wrapper configuration once."""
    if isinstance(model, FineTune):
        raise ValueError("Use merge_lora before applying another fine-tuning policy")
    mode = cfg.get("finetune") or "full"
    wrapper = cfg.get("wrapper") or {}
    if wrapper.get("backend") is not None:
        raise ValueError("wrapper.backend selects Torch layers and is unsupported by JAX")
    if mode not in ("full", "head_only", "lora"):
        raise ValueError(f"Unsupported JAX finetune mode {mode!r}")
    adapter = wrapper.get("adapter")
    if mode != "lora":
        if adapter not in (None, "none") or any(
            key.startswith("lora_") and value is not None for key, value in wrapper.items()
        ):
            raise ValueError("LoRA options require finetune=lora")
        if mode == "full":
            return model
        tuned = FineTune(model, mode)
        if not any(tuned.trainable_mask().values()):
            raise ValueError("finetune=head_only requires trainable readout parameters")
        return tuned
    if adapter not in (None, "lora"):
        raise ValueError("finetune=lora requires wrapper.adapter=lora")
    rank = wrapper.get("lora_rank")
    alpha = wrapper.get("lora_alpha")
    freeze = wrapper.get("lora_freeze_base")
    rank = 16 if rank is None else rank
    alpha = 16.0 if alpha is None else alpha
    freeze = True if freeze is None else freeze
    if type(rank) is not int or rank < 1:
        raise ValueError("wrapper.lora_rank must be a positive integer")
    if type(alpha) not in (float, int) or not math.isfinite(alpha) or alpha <= 0:
        raise ValueError("wrapper.lora_alpha must be finite and positive")
    if type(freeze) is not bool:
        raise ValueError("wrapper.lora_freeze_base must be a boolean")
    targets = _select_targets(model, wrapper.get("lora_target_groups"))
    return FineTune(model, mode, targets, rank, float(alpha), freeze)


def merge_lora(model, params):
    """Return a plain model and its effective weights without changing the input."""
    if isinstance(model, FineTune):
        return model.base, model.effective_params(params)
    return model, dict(params)


def initialize_from(target_model, source_model, source_params, *, seed, dtype):
    """Copy all effective weights and start fresh target adapters and optimizer."""
    if set(source_params) != set(source_model.shapes()):
        raise ValueError("Checkpoint keys do not match the source model")
    for name, shape in source_model.shapes().items():
        if tuple(source_params[name].shape) != tuple(shape):
            raise ValueError(f"Incompatible source shape for {name}, expected {shape}")
    source, effective = merge_lora(source_model, source_params)
    target = target_model.base if isinstance(target_model, FineTune) else target_model
    if (type(source) is not type(target) or source.shapes() != target.shapes()
            or getattr(source, "cutoff", None) != getattr(target, "cutoff", None)):
        raise ValueError("Weight transfer requires matching model types, parameter shapes and cutoffs")
    params = {name: jnp.array(value, dtype=dtype, copy=True) for name, value in effective.items()}
    if isinstance(target_model, FineTune):
        return target_model._with_adapters(params, seed, dtype)
    return params
