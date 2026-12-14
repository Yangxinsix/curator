"""Bridge from Curator's ordered structure datasets to atomic KME selection."""
from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import torch
from torch.utils.data import Subset

from curator.data import collate_atoms_data, properties
from curator.layer.feature.atomic_readout import atomic_readout_factors
from curator.layer.feature.q5 import Q5NystromMap
from .kme import _indices, _validate_request, select_kme


Q5_PRESET = "fg-q5-nystrom"


def uses_q5(specs):
    return any(isinstance(spec, Mapping) and spec.get("preset") == Q5_PRESET for spec in specs or ())


def ordered_subset(dataset, filtered):
    """Compose nested filter indices and restore original order before sampling."""
    indices = np.arange(len(filtered))
    while isinstance(filtered, Subset) and filtered is not dataset:
        indices = _indices(filtered.indices, "filter indices")[indices]
        filtered = filtered.dataset
        if np.any(indices < 0) or np.any(indices >= len(filtered)):
            raise ValueError("Filtered indices must refer to the original pool.")
    if filtered is not dataset:
        raise ValueError("A Q5 filter must return an indexed Subset of the pool.")
    if len(np.unique(indices)) != len(indices):
        raise ValueError("The filtered pool must contain unique frame indices.")
    ordered = np.sort(indices).tolist()
    return Subset(dataset, ordered), ordered


def _pool_factors(model, dataset, *, batch_size, device, target_layer, target_domain):
    """Keep only detached factors on the host between model batches."""
    counts = []
    batches = []
    for start in range(0, len(dataset), batch_size):
        stop = min(len(dataset), start + batch_size)
        batch = collate_atoms_data([dataset[i] for i in range(start, stop)])
        sizes = batch[properties.n_atoms].reshape(-1).tolist()
        if len(sizes) != stop - start or min(sizes) <= 0:
            raise ValueError("Each dataset entry must represent one nonempty frame.")
        counts.extend(sizes)
        graph = {
            key: value.to(device) for key, value in batch.items()
            if torch.is_tensor(value) and key not in batch["targets"]
        }
        factors = atomic_readout_factors(
            model, graph, target_layer=target_layer, target_domain=target_domain,
        )
        batches.append([(a.cpu(), b.cpu()) for a, b in factors])

    raw = []
    for layer in zip(*batches, strict=True):
        inputs, adjoints = zip(*layer)
        raw.append((torch.cat(inputs), torch.cat(adjoints)))
    return raw, np.cumsum([0, *counts], dtype=np.int64)


def select_q5_pool(
    model, dataset, *, pool_map, pool_size, method, spec, selection_kwargs,
    select_batch_size, batch_size, device, target_layer, target_domain,
):
    """Map original anchors into the filtered pool before selecting local rows."""
    seed = selection_kwargs.get("seed", 3407)
    anchors = _validate_request(
        method, selection_kwargs.get("anchors", ()), select_batch_size, seed, pool_size,
    )
    options = {"anchors": anchors, "seed": int(seed)}
    if pool_map is not None:
        positions = {original: local for local, original in enumerate(pool_map)}
        if any(i not in positions for i in anchors):
            raise ValueError("An anchor was removed by the structure filter.")
        anchors = [positions[i] for i in anchors]
    if select_batch_size > len(dataset) - len(anchors):
        raise ValueError("The requested batch_size exceeds the remaining filtered pool.")
    if select_batch_size == 0:
        return [], options, {"batch_size": 0}

    raw, offsets = _pool_factors(
        model, dataset, batch_size=batch_size, device=device,
        target_layer=target_layer, target_domain=target_domain,
    )
    mapping = Q5NystromMap.fit(
        raw, dimension=spec.get("num_features", 2048), seed=spec.get("seed", 2026092901),
    )
    psi = mapping.transform(raw)
    del raw
    indices, info = select_kme(
        psi, offsets, method=method, anchors=anchors, batch_size=select_batch_size,
        seed=seed, device=device,
    )
    info["mapping"] = mapping.diagnostics()
    if pool_map is not None:
        for key in ("frame_landmarks", "probe_frames"):
            if key in info:
                info[key] = [pool_map[i] for i in info[key]]
    return indices.tolist(), options, info
