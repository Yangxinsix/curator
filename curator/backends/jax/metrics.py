"""Aggregate the validation objective over observations and report ASE units."""

import jax
import numpy as np

from .data import collate
from .step import errors, reduce_loss


def evaluator(model, calibration):
    @jax.jit
    def predict(params, batch):
        estimates = model.predict(params, batch)
        return calibration.physical(estimates, batch), errors(estimates, batch, calibration)

    return predict


def measure(predict, params, frames, batches, buckets, dtype, weights, *, save_to=None):
    totals = {}
    records = []
    for indices in batches:
        batch = collate([frames[i] for i in indices], buckets, dtype)
        (e, f), parts = jax.device_get(predict(params, batch))
        for key, value in parts.items():
            totals[key] = totals.get(key, 0) + value.item()
        nodes = batch["node_mask"]
        graphs = batch["graph_mask"]
        records.append({
            "energy_pred": e[graphs],
            "energy_true": batch["targets"]["energy"][graphs],
            "energy_mask": batch["masks"]["energy"][graphs],
            "forces_pred": f[nodes],
            "forces_true": batch["targets"]["forces"][nodes],
            "forces_mask": batch["masks"]["forces"][batch["_image_index"][nodes]],
            "atomic_numbers": batch["atomic_numbers"][nodes],
            "n_atoms": batch["n_atoms"][graphs],
        })
    if not records:
        raise ValueError("No evaluation frames")
    arrays = {key: np.concatenate([row[key] for row in records]) for key in records[0]}
    if save_to is not None:
        np.savez(save_to, **arrays)

    result = {"num_structures": len(frames)}
    for key in ("energy", "forces"):
        mask = arrays[key + "_mask"]
        if not mask.any():
            continue
        diff = (arrays[key + "_pred"] - arrays[key + "_true"])[mask].astype(np.float64)
        score = result[key] = {
            "count": len(diff),
            "mae": np.abs(diff).mean(),
            "rmse": np.sqrt(np.mean(diff ** 2)),
        }
        if key == "energy":
            pa = diff / arrays["n_atoms"][mask]
            score.update(mae_per_atom=np.abs(pa).mean(), rmse_per_atom=np.sqrt(np.mean(pa ** 2)))
        else:
            norms = np.linalg.norm(diff, axis=1)
            numbers = arrays["atomic_numbers"][mask]
            score.update(
                norm_mae=norms.mean(), norm_rmse=np.sqrt(np.mean(norms ** 2)),
                norm_mae_by_element={int(z): norms[numbers == z].mean() for z in np.unique(numbers)},
            )
    if any(w and totals[key + "_count"] for w, key in zip(weights, ("energy", "forces"))):
        result["total_loss"] = float(reduce_loss(totals, weights))
    return result
