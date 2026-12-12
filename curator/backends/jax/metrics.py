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
    components = arrays["forces_mask"][:, None] & np.isfinite(arrays["forces_true"])
    arrays["forces_component_mask"] = components
    arrays["forces_mask"] = components.any(axis=1)
    arrays["forces_true"] = np.where(components, arrays["forces_true"], 0.)
    if save_to is not None:
        np.savez(save_to, **arrays)

    result = {"num_structures": len(frames), "units": {"energy": "eV", "forces": "eV/Angstrom"}}
    emask = arrays["energy_mask"]
    if emask.any():
        de = (arrays["energy_pred"] - arrays["energy_true"])[emask].astype(np.float64)
        pa = de / arrays["n_atoms"][emask]
        result["energy"] = dict(
            count=len(de), mae=np.abs(de).mean(), rmse=np.sqrt(np.mean(de ** 2)),
            mae_per_atom=np.abs(pa).mean(), rmse_per_atom=np.sqrt(np.mean(pa ** 2)),
        )
    if components.any():
        diff = (arrays["forces_pred"] - arrays["forces_true"]).astype(np.float64)
        complete = components.all(axis=1)
        df = diff[components]
        score = result["forces"] = dict(
            count=int(arrays["forces_mask"].sum()), component_count=df.size,
            vector_count=int(complete.sum()), mae=np.abs(df).mean(), rmse=np.sqrt(np.mean(df ** 2)),
        )
        if complete.any():
            norms = np.linalg.norm(diff[complete], axis=1)
            numbers = arrays["atomic_numbers"][complete]
            score.update(
                norm_mae=norms.mean(), norm_rmse=np.sqrt(np.mean(norms ** 2)),
                norm_mae_by_element={int(z): norms[numbers == z].mean() for z in np.unique(numbers)},
            )
    if any(w and totals[key + "_count"] for w, key in zip(weights, ("energy", "forces"))):
        result["total_loss"] = float(reduce_loss(totals, weights))
    return result
