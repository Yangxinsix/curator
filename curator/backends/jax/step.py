"""Pure joint energy/force objective and shape-specialized optimizer steps."""

from dataclasses import dataclass

import jax
import jax.numpy as jnp
import optax


@dataclass(frozen=True)
class Calibration:
    shift: float = 0.0  # per atom, eV
    scale: float = 1.0  # same multiplier for energy and its derivatives
    version: int = 1

    @classmethod
    def from_torch(cls, state, *, prefix="output_modules.1."):
        """Convert a v1 single global rescaling layer with per-atom offset."""
        for field in ("atomic_scales", "atomic_shifts"):
            if bool(state[prefix + field + ".0.enabled"].item()):
                raise ValueError("JAX does not support per-species rescaling")
        return cls(shift=float(state[prefix + "shifts.0.shift"].item()),
                   scale=float(state[prefix + "scales.0.scale"].item()))

    def physical(self, predictions, batch):
        energy, forces = predictions
        return energy * self.scale + batch["n_atoms"] * self.shift, forces * self.scale


def _valid_targets(batch):
    masks, ref = batch["masks"], batch["targets"]
    valid_e = batch["graph_mask"] & masks["energy"] & jnp.isfinite(ref["energy"])
    valid_nodes = batch["node_mask"] & (
        batch["graph_mask"] & masks["forces"]
    )[batch["_image_index"]]
    return valid_e, valid_nodes[:, None] & jnp.isfinite(ref["forces"])


def errors(predictions, batch, calibration):
    """Weighted sums and unweighted valid counts, for any grouping of frames."""
    energy, forces = predictions
    n = batch["n_atoms"]
    ref = batch["targets"]
    index = batch["_image_index"]
    valid_e, valid_f = _valid_targets(batch)
    weight = batch["weight"]
    true_e = (jnp.where(valid_e, ref["energy"], 0.0) - n * calibration.shift) / calibration.scale
    true_f = jnp.where(valid_f, ref["forces"], 0.0) / calibration.scale
    e = jnp.where(valid_e, energy - true_e, 0.0) / jnp.maximum(n, 1)
    f = jnp.where(valid_f, forces - true_f, 0.0)
    return {
        "energy_sum": jnp.sum(e * e * weight),
        "forces_sum": jnp.sum(f * f * weight[index, None]),
        "energy_count": jnp.sum(valid_e),
        "forces_count": jnp.sum(valid_f),
    }


def reduce_loss(totals, weights):
    return sum(
        w * totals[key + "_sum"] / jnp.maximum(totals[key + "_count"], 1)
        for key, w in zip(("energy", "forces"), weights)
    )


def objective(model, params, batch, calibration, weights):
    totals = errors(model.predict(params, batch), batch, calibration)
    return reduce_loss(totals, weights), totals


def optimizer(*, betas=(0.9, 0.999), eps=1.0e-8, weight_decay=0.0):
    # Apply the scheduler's current learning rate after Adam normalization.
    return optax.chain(
        optax.scale_by_adam(b1=betas[0], b2=betas[1], eps=eps),
        optax.add_decayed_weights(weight_decay),
    )


def make_step(model, calibration, weights, tx, *, clip=10.0, decay=0.995, use_num_updates=True):
    """Compile the loss, force mixed derivative, AdamW and EMA as one step."""
    def loss(params, batch):
        return objective(model, params, batch, calibration, weights)

    def advance(params, ema, state, grads, lr, step):
        if clip:
            norm = jnp.sqrt(sum(jnp.sum(g * g) for g in jax.tree.leaves(grads)))
            ratio = jnp.minimum(1.0, clip / (norm + 1.0e-6))
            grads = jax.tree.map(lambda x: ratio * x, grads)
        updates, state = tx.update(grads, state, params)
        params = jax.tree.map(lambda p, u: p - lr * u, params, updates)
        if not decay:
            return params, params, state
        alpha = decay
        if use_num_updates:
            # torch_ema increments the update count before evaluating decay.
            alpha = jnp.minimum(alpha, (step + 2.0) / (step + 11.0))
        ema = jax.tree.map(lambda old, new: old - (1 - alpha) * (old - new), ema, params)
        return params, ema, state

    @jax.jit
    def update(params, ema, state, batch, lr, step):
        (value, totals), grads = jax.value_and_grad(loss, has_aux=True)(params, batch)
        # Zero loss alone would still decay weights and apply Adam momentum.
        valid_e, valid_f = _valid_targets(batch)
        weighted = batch["weight"] > 0
        active_e = (weights[0] > 0) & jnp.any(weighted & valid_e)
        active_f = (weights[1] > 0) & jnp.any(weighted[batch["_image_index"], None] & valid_f)
        updated = jax.lax.cond(
            active_e | active_f,
            lambda: advance(params, ema, state, grads, lr, step),
            lambda: (params, ema, state),
        )
        return (*updated, value, totals)

    return update
