"""Accumulate the standardized objective and report physical errors in ASE units."""

from collections.abc import Mapping
from dataclasses import dataclass, field
from functools import partial

import jax
import numpy as np

from curator.core.validation import UNITS
from . import objectives, observables, torchmetrics as cpu_metrics
from ..data import collate


_DEFAULT = (objectives.Target("energy", per_atom=True), objectives.Target("forces"))
_NODE = {"atomic_energy", "atomic_charge", "forces", "residual_forces"}


def evaluator(model, calibration, targets=None):
    """Return physical predictions and additive loss parts for each validation batch."""
    legacy = targets is None
    targets = _DEFAULT if legacy else tuple(t for t in targets if not t.only_train)
    outputs = tuple(dict.fromkeys(t.prediction for t in targets))

    @jax.jit
    def predict(params, batch):
        values = observables.predict(model, params, batch, outputs)
        predictions = observables.physical(values, batch, calibration)
        parts = objectives.errors(values, batch, calibration, targets)
        if legacy:
            return (predictions["energy"], predictions["forces"]), parts
        return predictions, parts

    return predict


@partial(jax.jit, static_argnums=(0, 3, 4))
def _evaluate(predict, params, batch, targets, host_labels=()):
    """Use the same graph, label and finite-component masks as the objective."""
    estimates, parts = predict(params, batch)
    if not isinstance(estimates, Mapping):
        estimates = dict(zip(("energy", "forces"), estimates))
    observed = {}
    for target in targets:
        truth = objectives.reference(batch, target)
        mask = objectives.valid_mask(batch, target, truth=truth)
        device_truth = None if target.name in host_labels else truth
        observed[target.name] = estimates[target.prediction], device_truth, mask
    return observed, parts


def _host_labels(batch, targets):
    """Reuse unmodified host observations. Generated or cast labels stay in the JIT output."""
    labels = batch.get("targets", {})
    host = {}
    for target in targets:
        if target.is_penalty or target.prediction == "energy_hessian_sampled":
            continue
        value = labels.get(target.label)
        if isinstance(value, np.ndarray) and value.dtype == jax.dtypes.canonicalize_dtype(value.dtype):
            host[target.name] = value
    return host


def reported_loss(totals, weights):
    """Reduce scalar totals in model precision without sending them back to JAX."""
    dtype = np.float64 if jax.config.x64_enabled else np.float32
    # Keep XLA's reduction order for species vectors and its handling of
    # subnormals if either factor of a weighted mean can underflow.
    limit = float(np.sqrt(np.finfo(dtype).tiny))
    for key, weight in weights.items():
        count, total = totals[key + "_count"], totals[key + "_sum"]
        if np.ndim(count) or 0 < total < limit * max(count, 1) or 0 < weight < limit:
            return float(objectives.reduce_loss(totals, weights))
    parts = {key: dtype(value) for key, value in totals.items()}
    result = sum(objectives.loss_terms(parts, weights, np).values(), dtype(0))
    if result.dtype != dtype:  # NumPy 1.x may promote float32 scalars.
        return float(objectives.reduce_loss(totals, weights))
    return float(result)


@dataclass
class _Errors:
    count: int = 0
    absolute: float = 0.0
    squared: float = 0.0

    def update(self, residual):
        self.count += residual.size
        self.absolute += float(np.abs(residual).sum())
        self.squared += float(np.square(residual).sum())

    def totals(self):
        return self.absolute, self.squared, self.count

    def metrics(self, *, prefix="", suffix=""):
        return {
            prefix + "mae" + suffix: self.absolute / self.count,
            prefix + "rmse" + suffix: float(np.sqrt(self.squared / self.count)),
        }


@dataclass
class _Score:
    """Only keep aggregates unless the caller requests a predictions archive."""
    prop: str
    rows: int = 0
    components: _Errors = field(default_factory=_Errors)
    per_atom: _Errors = field(default_factory=_Errors)
    norms: _Errors = field(default_factory=_Errors)
    elements: dict = field(default_factory=dict)

    def update(self, residual, valid, n_atoms, numbers=None, *, per_atom=False, per_species=False):
        rows = _row_mask(valid)
        self.rows += int(rows.sum())
        self.components.update(residual[valid])
        if per_atom:
            # Normalize each extensive component by its own graph size before
            # masking, without treating missing Voigt components as zeros.
            size = n_atoms.reshape((-1,) + (1,) * (residual.ndim - 1))
            self.per_atom.update((residual / np.maximum(size, 1))[valid])
        forces = self.prop in ("forces", "residual_forces")
        if numbers is None or not (forces or per_species):
            return
        if forces:
            complete = valid.all(axis=1)
            norms = np.linalg.norm(residual[complete], axis=1)
            self.norms.update(norms)
            elements = numbers[complete]
        # Include partially labelled atoms in component scores, but only
        # complete vectors in the force norms (also reported by default).
        for z in np.unique(numbers[rows]):
            if z not in self.elements:
                self.elements[int(z)] = _Score(self.prop)
            score = self.elements[z]
            if forces:
                score.norms.update(norms[elements == z])
            if per_species:
                keep = numbers == z
                score.rows += int(rows[keep].sum())
                score.components.update(residual[keep][valid[keep]])

    def metrics(self, per_species=False):
        result = {"count": self.rows, **self.components.metrics()}
        if self.prop not in ("energy", "atomic_energy", "atomic_charge"):
            result["component_count"] = self.components.count
        if self.per_atom.count:
            result.update(self.per_atom.metrics(suffix="_per_atom"))
        if self.prop in ("forces", "residual_forces"):
            result["vector_count"] = self.norms.count
            if self.norms.count:
                result.update(self.norms.metrics(prefix="norm_"))
                if self.elements:
                    result["norm_mae_by_element"] = {
                        z: s.norms.absolute / s.norms.count for z, s in self.elements.items() if s.norms.count
                    }
        if per_species:
            result["per_species"] = {z: score.metrics() for z, score in self.elements.items()}
        return result


def _row_mask(valid):
    return valid if valid.ndim == 1 else valid.any(axis=tuple(range(1, valid.ndim)))


def _unpad(prop, value, graphs, nodes, image):
    if prop in _NODE:
        return value[nodes]
    if prop == "energy_hessian":
        # Keep one 3x3 block per within-structure atom pair in row-major order.
        blocks = nodes[:, None] & nodes[None, :] & (image[:, None] == image[None, :])
        return value.transpose(0, 2, 1, 3)[blocks]
    if prop in ("energy_hessian_projected", "energy_hessian_sampled"):
        # Atom-major packing supports different probe counts in different batches.
        return value[:, nodes, :].transpose(1, 0, 2).reshape(-1, 3)
    return value[graphs]


def measure_batches(predict, params, batches, targets, weights, *, save_to=None, torchmetrics=None,
                    physical_totals=None):
    """Evaluate already collated batches. Return metrics and mergeable loss totals.

    Per-species numerators and counts stay indexed by atomic number until all
    batches have been combined. Physical MAE and RMSE are always unweighted.
    Supply a fresh physical_totals dict per domain to collect (sum of absolute
    errors, sum of squared errors, valid component count) by output name.
    Per-atom and observed species use (name, "pa") and (name, atomic number).
    """
    if not isinstance(weights, Mapping):
        weights = {target.name: weight for target, weight in zip(targets, weights, strict=True)}
    targets = tuple(t for t in targets if not t.only_train)
    selected = {t.name: weights[t.name] for t in targets}
    scores = {t.name: _Score(t.prediction) for t in targets}
    per_atom = {t.name for t in targets if t.prediction == "energy" or t.per_atom_metrics
                or (t.per_atom and t.prediction in ("stress", "virial"))}
    species = {t.name for t in targets if t.per_species_metrics or t.reduction == "per_species"}
    extra = {
        key: {name: metric.clone() for name, metric in group.items()}
        for key, group in (torchmetrics or {}).items() if key in selected
    }
    totals, records = {}, []
    count = 0
    for batch in batches:
        host = _host_labels(batch, targets)
        observations, parts = jax.device_get(_evaluate(predict, params, batch, targets, tuple(host)))
        for key, value in parts.items():
            # Species-balanced objectives have one sum and count per element.
            value = value.astype(np.float64 if key.endswith("_sum") else np.int64)
            totals[key] = totals.get(key, 0) + (value if value.ndim else value.item())
        graphs = np.asarray(batch["graph_mask"])
        image = np.asarray(batch["_image_index"])
        nodes = np.asarray(batch["node_mask"]) & graphs[image]
        n_atoms = np.asarray(batch["n_atoms"])[graphs]
        numbers = np.asarray(batch["atomic_numbers"])[nodes]
        count += len(n_atoms)
        record = {"n_atoms": n_atoms, "atomic_numbers": numbers}
        for key in ("frame_index", "_domain"):
            if save_to is not None and key in batch:
                record[key] = np.asarray(batch[key])[graphs]
        for target in targets:
            key, prop = target.name, target.prediction
            pred, true, mask = observations[key]
            pred, true, mask = (
                _unpad(prop, array, graphs, nodes, image) for array in (pred, host.get(key, true), mask)
            )
            if key in extra and mask.any():
                cpu_metrics.update(extra[key], key, pred[mask], true[mask])
            residual = np.subtract(pred, true, dtype=np.float64, where=mask, out=np.zeros(pred.shape))
            scores[key].update(
                residual, mask, n_atoms, numbers if prop in _NODE else None,
                per_atom=key in per_atom, per_species=key in species,
            )
            if save_to is not None:
                record[key + "_pred"] = pred
                record[key + "_true"] = np.where(mask, true, 0.)
                record[key + "_mask"] = _row_mask(mask)
                if mask.ndim > 1:
                    record[key + "_component_mask"] = mask
                if prop in ("energy_hessian_projected", "energy_hessian_sampled"):
                    record[key + "_num_probes"] = np.full(len(n_atoms), observations[key][0].shape[0])
        if save_to is not None:
            records.append(record)
    if not count:
        raise ValueError("No evaluation frames")
    if save_to is not None:
        arrays = {key: np.concatenate([row[key] for row in records]) for key in records[0]}
        np.savez(save_to, **arrays)

    result = {"num_structures": count, "units": {t.name: UNITS[t.prediction] for t in targets}}
    for target in targets:
        key = target.name
        score = scores[key]
        per_species = key in species
        if physical_totals is not None:
            physical_totals[key] = score.components.totals()
            if key in per_atom:
                physical_totals[key, "pa"] = score.per_atom.totals()
            if per_species:
                for z, element in score.elements.items():
                    physical_totals[key, z] = element.components.totals()
        if score.rows:
            result[key] = score.metrics(per_species=per_species)
            if key in extra:
                result[key]["torchmetrics"] = cpu_metrics.compute(extra[key], key)
    if any(weight and np.any(totals[key + "_count"]) for key, weight in selected.items()):
        result["total_loss"] = reported_loss(totals, selected)
    return result, totals


def measure(predict, params, frames, batches, buckets, dtype, weights, *, save_to=None):
    """Compatibility entry point for energy and force evaluation."""
    packed = (collate([frames[i] for i in indices], buckets, dtype) for indices in batches)
    metrics, _ = measure_batches(predict, params, packed, _DEFAULT, weights, save_to=save_to)
    return metrics
