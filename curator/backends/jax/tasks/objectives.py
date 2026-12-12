"""Curator targets and additive JAX reductions. Configuration requires no framework."""

import math
from collections.abc import Mapping
from dataclasses import dataclass


OUTPUTS = ("energy", "atomic_energy", "atomic_charge", "forces", "residual_forces", "stress", "virial",
           "energy_hessian", "energy_hessian_sampled", "energy_hessian_projected")
_LOSSES = {"MSELoss": "mse", "L1Loss": "mae", "HuberLoss": "huber", "SmoothL1Loss": "smooth_l1",
           "VectorL2MAELoss": "vector_mae", "VectorHuberLoss": "vector_huber"}


@dataclass(frozen=True)
class Target:
    name: str
    prediction: str | None = None
    label: str | None = None
    per_atom: bool = False
    loss: str = "mse"
    reduction: str = "mean"
    delta: float = 1.0
    only_train: bool = False
    is_penalty: bool = False
    domain_loss: str | None = None
    per_atom_metrics: bool = False
    per_species_metrics: bool = False

    def __post_init__(self):
        object.__setattr__(self, "prediction", self.prediction or self.name)
        label = self.label or self.prediction
        if self.prediction == "energy_hessian_sampled" and label in (
            "energy_hessian_sampled", "teacher_energy_hessian_sampled",
        ):
            # Frames store the whole matrix. Rows are chosen once for each batch.
            label = label.removesuffix("_sampled")
        object.__setattr__(self, "label", label)
        if self.prediction == "residual_forces":
            object.__setattr__(self, "is_penalty", True)
        if self.domain_loss not in (None, "auto", "physical", "relative"):
            raise ValueError("task.normalize_domain_loss must be boolean, physical or relative")
        if self.prediction not in OUTPUTS:
            raise ValueError(f"Unsupported JAX task.outputs prediction {self.prediction!r}")
        if self.loss not in _LOSSES.values() or self.delta <= 0 or not math.isfinite(self.delta):
            raise ValueError(f"Invalid task.outputs.loss_fn for {self.name!r}: {self.loss}, delta={self.delta}")
        if self.reduction not in ("mean", "per_structure", "per_species"):
            raise ValueError(f"Unsupported task.outputs reduction {self.reduction!r}")
        node_property = self.prediction in ("forces", "atomic_energy", "atomic_charge", "residual_forces")
        if (self.reduction == "per_species" or self.per_species_metrics) and not node_property:
            raise ValueError("Per-species losses and metrics require a node property")
        if self.per_atom_metrics and self.prediction not in ("energy", "stress", "virial"):
            raise ValueError("Per-atom metrics require a graph property")
        if self.loss.startswith("vector_") and self.prediction not in (
            "forces", "energy_hessian_sampled", "energy_hessian_projected",
        ):
            raise ValueError("Vector loss requires a trailing Cartesian vector")


_DEFAULT = (Target("energy", per_atom=True), Target("forces"))


def _loss(spec):
    if isinstance(spec, str):
        spec = {"_target_": spec}
    key = spec.get("_target_", "MSELoss").split(".")[-1]
    reduction = "mean"
    if key in ("SpeciesBalancedLoss", "StructureBalancedLoss"):
        reduction = "per_species" if key == "SpeciesBalancedLoss" else "per_structure"
        spec = spec.get("loss_fn") or {"_target_": "VectorL2MAELoss", "reduction": "none"}
        key = spec.get("_target_", "VectorL2MAELoss").split(".")[-1]
    if spec.get("reduction", "mean") not in ("none", "mean"):
        raise ValueError("JAX task.outputs.loss_fn requires a mean over valid observations")
    return _LOSSES.get(key, key), reduction, float(spec.get("delta", spec.get("beta", 1.0)))


def from_config(cfg):
    """Translate resolved Hydra output entries without instantiating Torch modules."""
    task = cfg.get("task", {})
    mode = task.get("normalize_domain_loss")
    if mode is None:
        mode = "auto"
    elif isinstance(mode, bool):
        mode = "physical" if mode else None
    entries = task.get("outputs") or ("energy", "forces")
    if isinstance(entries, Mapping):
        entries = [dict(out, name=out.get("name", key)) for key, out in entries.items() if out is not None]
    overrides = task.get("loss_weights") or {}
    targets, weights = [], {}
    for out in entries:
        if isinstance(out, str):
            out = {"name": out}
        name = out["name"]
        if name in weights:
            raise ValueError(f"Duplicate task.outputs name {name!r}")
        distill = (out.get("_target_", "").endswith("DistillOutput") or "student_property" in out
                   or "teacher_property" in out or name.endswith("_distill"))
        prop = out.get("prediction_property") or out.get("student_property") or name.removesuffix("_distill")
        label = out.get("target_property") or prop
        if distill:
            label = out.get("teacher_property") or f"teacher_{prop}"
            if prop == "energy_hessian_projected":
                label = "teacher_energy_hessian_projected"
        loss, reduction, delta = _loss(out.get("loss_fn") or {})
        per_atom = prop == "energy" and not distill and task.get("energy_per_atom_loss", True)
        metrics = out.get("metrics") or {}
        if isinstance(metrics, Mapping):
            metrics = metrics.values()
        classes = {m.get("_target_", "").split(".")[-1] for m in metrics if isinstance(m, Mapping)}
        target = Target(
            name, prediction=prop, label=label, per_atom=bool(out.get("per_atom_loss", per_atom)),
            loss=loss, reduction=out.get("reduction", reduction), delta=delta,
            only_train=bool(out.get("only_train", distill)), is_penalty=bool(out.get("is_penalty", False)),
            domain_loss=mode, per_atom_metrics=bool(classes & {"PerAtomMAE", "PerAtomRMSE"}),
            per_species_metrics=bool(classes & {"PerSpeciesMAE", "PerSpeciesRMSE"}),
        )
        targets.append(target)
        default = 100. if prop == "forces" else 1.
        weight = float(overrides.get(name, out.get("loss_weight", default)))
        if weight < 0 or not math.isfinite(weight):
            raise ValueError(f"task.loss_weights.{name} must be finite and nonnegative")
        weights[name] = weight
    if set(overrides) - set(weights):
        raise ValueError(f"task.loss_weights has no matching output for {sorted(set(overrides) - set(weights))}")
    if not any(weights.values()):
        raise ValueError("task.loss_weights needs at least one positive value")
    return tuple(targets), weights


def _targets(weights, targets):
    if targets is not None:
        return targets
    if isinstance(weights, Mapping):
        return tuple(Target(k, per_atom=k == "energy") for k in weights)
    return _DEFAULT


def _weights(weights, targets):
    if isinstance(weights, Mapping):
        return weights
    if len(weights) != len(targets):
        raise ValueError("Expected one weight per JAX target")
    return {t.name: w for t, w in zip(targets, weights)}


def reference(batch, target):
    """Physical labels, selecting graph-local Hessian rows when requested."""
    import jax.numpy as jnp
    from .observables import sampled_rows

    key = target.prediction
    values = None if target.is_penalty else batch.get("targets", {}).get(target.label)
    n, g = len(batch["_image_index"]), len(batch["graph_mask"])
    if key == "energy_hessian_sampled" and values is not None and values.ndim == 4:
        row, axis, _ = sampled_rows(batch)
        image = batch["_image_index"]
        return jnp.asarray(values)[row[image].T, axis[image].T, jnp.arange(n)[None, :], :]
    if values is not None:
        return jnp.asarray(values)
    shapes = {"energy": (g,), "atomic_energy": (n,), "atomic_charge": (n,), "forces": (n, 3),
              "residual_forces": (n, 3), "stress": (g, 6), "virial": (g, 6), "energy_hessian": (n, 3, n, 3)}
    if key == "energy_hessian_projected":
        shape = batch["energy_hessian_probe_vectors"].shape
    elif key == "energy_hessian_sampled":
        shape = (batch["energy_hessian_sample_indices"].shape[1], n, 3)
    else:
        shape = shapes[key]
    return jnp.zeros(shape, dtype=batch["positions"].dtype)


def _index(batch, prop):
    """Graph index array broadcastable onto each scalar observation."""
    import jax.numpy as jnp

    image = batch["_image_index"]
    graphs = jnp.arange(len(batch["n_atoms"]))
    if prop == "energy":
        return graphs
    if prop in ("stress", "virial"):
        return graphs[:, None]
    if prop in ("atomic_energy", "atomic_charge"):
        return image
    if prop in ("forces", "residual_forces"):
        return image[:, None]
    if prop == "energy_hessian":
        return image[:, None, None, None]
    return image[None, :, None]


def valid_mask(batch, target, *, truth=None):
    """Effective scalar observations, independently of graph and domain weights."""
    import jax.numpy as jnp
    from .observables import node_mask, sampled_rows, volume

    prop = target.prediction
    if truth is None:
        truth = reference(batch, target)
    if not target.is_penalty and target.label not in batch.get("targets", {}):
        return jnp.zeros_like(truth, dtype=bool)
    image = batch["_image_index"]
    graph = _index(batch, prop)
    graphs = jnp.asarray(batch["graph_mask"])
    available = batch.get("masks", {}).get(target.label)
    valid = jnp.isfinite(truth) & graphs[graph]
    if available is not None and not target.is_penalty:
        valid &= jnp.asarray(available)[graph] if available.shape == graphs.shape else available
    if prop == "stress":
        valid &= (volume(batch["cell"]) > 0)[:, None]
    elif prop in ("atomic_energy", "atomic_charge"):
        valid &= node_mask(batch)
    elif prop in ("forces", "residual_forces"):
        valid &= node_mask(batch)[:, None]
    elif prop == "energy_hessian":
        nodes = node_mask(batch)
        blocks = nodes[:, None] & nodes[None, :] & (image[:, None] == image[None, :])
        valid &= blocks[:, None, :, None]
    elif prop.startswith("energy_hessian_"):
        valid &= node_mask(batch)[None, :, None]
        if prop == "energy_hessian_sampled":
            _, _, present = sampled_rows(batch)
            valid &= present[image].T[:, :, None]
    return valid


def _layout(batch, target, truth=None):
    import jax.numpy as jnp

    graph = _index(batch, target.prediction)
    valid = valid_mask(batch, target, truth=truth)
    if target.loss.startswith("vector_"):
        valid, graph = valid.all(axis=-1), graph.squeeze(axis=-1)
    weight = batch.get("weight", jnp.ones_like(batch["n_atoms"]))
    weight = weight * batch.get("domain_weight", 1.)
    return valid, graph, jnp.asarray(weight)[graph]


def _parts(values, valid, graph, batch, target):
    """Preserve element sums and counts across every microbatch and replica."""
    import jax
    import jax.numpy as jnp

    values = jnp.where(valid, values, 0.)
    if target.reduction == "mean":
        return values.sum(), valid.sum()
    if target.reduction == "per_species":
        groups = batch["atomic_numbers"].reshape((-1,) + (1,) * (valid.ndim - 1))
        size = 119
    else:
        groups, size = graph, len(batch["n_atoms"])
    indices = jnp.broadcast_to(groups, valid.shape).reshape(-1)
    sums = jax.ops.segment_sum(values.reshape(-1), indices, num_segments=size)
    counts = jax.ops.segment_sum(valid.astype(jnp.int32).reshape(-1), indices, num_segments=size)
    if target.reduction == "per_species":
        return sums, counts
    return (sums / jnp.maximum(counts, 1)).sum(), (counts > 0).sum()


def counts(batch, weights, targets=None):
    """Only inspect labels to prepare global denominators before backpropagation."""
    import jax.numpy as jnp

    result = {}
    for target in _targets(weights, targets):
        valid, graph, _ = _layout(batch, target)
        result[target.name + "_count"] = _parts(jnp.zeros_like(valid, dtype=float), valid, graph, batch, target)[1]
    return result


def active(batch, weights, targets=None):
    import jax.numpy as jnp

    targets = _targets(weights, targets)
    weights = _weights(weights, targets)
    used = jnp.array(False)
    for target in targets:
        valid, _, weight = _layout(batch, target)
        used |= (weights[target.name] > 0) & jnp.any(valid & (weight > 0))
    return used


def _penalty(error, target):
    import jax.numpy as jnp

    if target.loss.startswith("vector_"):
        squared = jnp.square(error).sum(axis=-1)
        # The derivative of norm at zero is defined as zero, including padding.
        error = jnp.where(squared > 0, jnp.sqrt(jnp.where(squared > 0, squared, 1.)), 0.)
    if target.loss == "mse":
        return jnp.square(error)
    absolute = jnp.where(error == 0, 0., jnp.abs(error))
    if target.loss.endswith("mae"):
        return absolute
    low = jnp.minimum(absolute, target.delta)
    huber = 0.5 * low * low + target.delta * (absolute - low)
    return huber / target.delta if target.loss == "smooth_l1" else huber


def errors(predictions, batch, calibration, targets=None):
    """Standardized weighted error sums with unweighted observation counts."""
    import jax.numpy as jnp
    from .observables import graph_value, standardized

    if not isinstance(predictions, Mapping):
        predictions = dict(zip(("energy", "forces"), predictions))
    totals = {}
    for target in (_DEFAULT if targets is None else targets):
        prop = target.prediction
        value = predictions[prop]
        truth = reference(batch, target)
        if value.shape != truth.shape:
            raise ValueError(f"{target.name}: expected label shape {value.shape}, got {truth.shape}")
        valid, graph, weight = _layout(batch, target, truth)
        components = valid[..., None] if target.loss.startswith("vector_") else valid
        if target.is_penalty:
            residual = jnp.where(components, value, 0.)
        else:
            labels = standardized({prop: jnp.where(components, truth, 0.)}, batch, calibration)
            residual = jnp.where(components, value - labels[prop], 0.)
        if target.per_atom:
            divisor = jnp.maximum(jnp.asarray(batch["n_atoms"])[_index(batch, prop)], 1)
            residual = residual / divisor
        mode = target.domain_loss
        if mode == "auto":
            mode = "physical" if jnp.asarray(calibration.scale).ndim else None
        if mode and not target.is_penalty and prop != "atomic_charge":
            # Match Torch LitNNP's weighting after computing the standardized loss.
            scale = graph_value(calibration.scale, batch)[graph]
            power = 1 if target.loss == "mae" else 2
            weight = weight * scale ** (power if mode == "physical" else -power)
        values = weight * _penalty(residual, target)
        numerator, count = _parts(values, valid, graph, batch, target)
        totals[target.name + "_sum"] = numerator
        totals[target.name + "_count"] = count
    return totals


def loss_terms(totals, weights, xp):
    """Use the same weighted means in the JIT objective and host-side logs."""
    result = {}
    for key, weight in _weights(weights, _DEFAULT).items():
        count = xp.asarray(totals[key + "_count"])
        value = xp.asarray(totals[key + "_sum"]) / xp.maximum(count, 1)
        if count.ndim:
            value = xp.where(count > 0, value, 0.).sum() / xp.maximum((count > 0).sum(), 1)
        result[key] = weight * value
    return result


def reduce_loss(totals, weights):
    """Normalize once per objective after summing every logical batch part."""
    import jax.numpy as jnp

    return sum(loss_terms(totals, weights, jnp).values())


def objective(model, params, batch, calibration, weights, targets=None):
    from .observables import predict

    targets = _targets(weights, targets)
    names = tuple(dict.fromkeys(t.prediction for t in targets))
    predictions = predict(model, params, batch, names)
    totals = errors(predictions, batch, calibration, targets)
    return reduce_loss(totals, _weights(weights, targets)), totals
