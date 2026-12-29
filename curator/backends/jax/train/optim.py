"""AdamW directions, parameter groups and a single commit per logical batch."""

import math
from typing import NamedTuple
import warnings

import jax
import jax.numpy as jnp
import optax


class _AMSGradState(NamedTuple):
    count: object
    mu: object
    nu: object
    nu_max: object


def _amsgrad(b1, b2, eps):
    """Torch tracks the maximum before bias correction, unlike Optax AMSGrad."""
    def init(params):
        zeros = jax.tree.map(jnp.zeros_like, params)
        return _AMSGradState(jnp.zeros((), jnp.int32), zeros, zeros, zeros)

    def update(grads, state, params=None):
        count = optax.safe_int32_increment(state.count)
        mu = jax.tree.map(lambda m, g: b1 * m + (1 - b1) * g, state.mu, grads)
        nu = jax.tree.map(lambda v, g: b2 * v + (1 - b2) * g * g, state.nu, grads)
        nu_max = jax.tree.map(jnp.maximum, state.nu_max, nu)

        def normalize(m, v):
            mean = m / (1 - jnp.asarray(b1, m.dtype) ** count)
            second = v / (1 - jnp.asarray(b2, v.dtype) ** count)
            return mean / (jnp.sqrt(second) + eps)

        return jax.tree.map(normalize, mu, nu_max), _AMSGradState(count, mu, nu, nu_max)

    return optax.GradientTransformation(init, update)


def _direction(*, betas, eps, weight_decay, amsgrad):
    if len(betas) != 2 or not all(0 <= b < 1 for b in betas):
        raise ValueError("AdamW betas must both be in [0, 1)")
    if not math.isfinite(eps) or eps <= 0:
        raise ValueError("AdamW eps must be finite and positive")
    if not math.isfinite(weight_decay) or weight_decay < 0:
        raise ValueError("AdamW weight_decay must be finite and nonnegative")
    b1, b2 = betas
    adam = _amsgrad(b1, b2, eps) if amsgrad else optax.scale_by_adam(b1=b1, b2=b2, eps=eps)
    return optax.chain(adam, optax.add_decayed_weights(weight_decay))


def schedule_lr(lr, optimizer_groups=None):
    """Reference rate for scheduler multipliers, including head-only training."""
    rates = [lr]
    for name, group in (optimizer_groups or {}).items():
        if name != "_delete_" and group:
            rates.append(group.get("lr", lr))
    if not all(math.isfinite(rate) and rate >= 0 for rate in rates):
        raise ValueError("AdamW lr must be finite and nonnegative")
    return lr or max(rates)


class _Grouped(NamedTuple):
    init: object
    update: object
    trainable: dict


def optimizer(*, betas=(0.9, 0.999), eps=1.0e-8, weight_decay=0.0, amsgrad=False,
              lr=5e-4, optimizer_groups=None, parameter_groups=None, trainable=None):
    """Return unscaled descent directions. The caller supplies the current rate.

    Frozen parameters have neither optimizer slots nor a gradient contribution
    to global clipping. Each group's rate follows the same scheduler multiplier.
    """
    defaults = dict(betas=betas, eps=eps, weight_decay=weight_decay, amsgrad=amsgrad)
    base = _direction(**defaults)
    reference = schedule_lr(lr, optimizer_groups)
    overrides = dict(optimizer_groups or {})
    overrides.pop("_delete_", None)
    if not overrides and (trainable is None or all(trainable.values())):
        # Keep the original two-part Optax state for v1 checkpoints.
        return base

    groups = dict(parameter_groups or {})
    if overrides and not groups:
        raise ValueError("optimizer_groups requires parameter_groups")
    if not groups:
        groups = dict.fromkeys(trainable, "default")
    if trainable is not None and set(trainable) != set(groups):
        raise ValueError("trainable must cover every parameter")
    mask = dict.fromkeys(groups, True) if trainable is None else dict(trainable)
    available = set(groups.values())
    for source, aliases in (("readout", ("readout_domains", "readout_shared")),
                            ("output_modules", ("output_domains", "output_shared"))):
        if source in overrides:
            for alias in aliases:
                if alias in available:
                    overrides.setdefault(alias, overrides[source])
    unknown = sorted(set(overrides) - available)
    if unknown:
        warnings.warn(f"Ignoring optimizer groups with no matching parameters: {unknown}", stacklevel=2)

    transforms = {}
    for name in sorted(available):
        options = dict(overrides.get(name) or {})
        rate = options.pop("lr", lr)
        unsupported = sorted(set(options) - set(defaults))
        if unsupported:
            raise ValueError(f"Unsupported optimizer_groups.{name} options: {unsupported}")
        if reference and not rate:
            for key in groups:
                if groups[key] == name:
                    mask[key] = False
        elif any(mask[key] for key in groups if groups[key] == name):
            direction = _direction(**{**defaults, **options})
            transforms[name] = optax.chain(direction, optax.scale(rate / reference if reference else 1.))
    if not any(mask.values()):
        raise ValueError("No trainable parameters in optimizer groups")
    if not all(mask.values()):
        transforms["__frozen__"] = optax.set_to_zero()
    labels = {key: name if mask[key] else "__frozen__" for key, name in groups.items()}
    tx = optax.multi_transform(transforms, labels)
    return _Grouped(tx.init, tx.update, mask)


def trainable_gradients(tx, grads):
    if isinstance(tx, _Grouped):
        return jax.tree.map(lambda g, enabled: g if enabled else jnp.zeros_like(g), grads, tx.trainable)
    return grads


def gradient_norm(grads):
    return jnp.sqrt(sum(jnp.sum(g * g) for g in jax.tree.leaves(grads)))


def advance(tx, params, ema, state, grads, lr, step, active, *, clip, decay, use_num_updates, norm=None):
    """Apply the globally reduced gradient exactly once or preserve all state."""
    def commit():
        gradients = trainable_gradients(tx, grads)
        if clip:
            magnitude = gradient_norm(gradients) if norm is None else norm
            ratio = jnp.minimum(1., clip / (magnitude + 1.e-6))
            gradients = jax.tree.map(lambda g: ratio * g, gradients)
        updates, new_state = tx.update(gradients, state, params)
        new_params = jax.tree.map(lambda p, u: p - lr * u, params, updates)
        if not decay:
            return new_params, new_params, new_state
        alpha = decay
        if use_num_updates:
            # torch_ema increments the update count before evaluating decay.
            alpha = jnp.minimum(alpha, (step + 2.) / (step + 11.))
        new_ema = jax.tree.map(lambda old, new: old - (1 - alpha) * (old - new), ema, new_params)
        return new_params, new_ema, new_state

    # A zero gradient alone would still apply AdamW decay and momentum.
    return jax.lax.cond(active, commit, lambda: (params, ema, state))
