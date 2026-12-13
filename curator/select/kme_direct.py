"""DIRECT on Nyström coordinates of an ordered frame kernel."""
from __future__ import annotations

from typing import Sequence

import numpy as np
import torch

from .kernel import FeatureKernelMatrix, KernelMatrix
from .select import direct_birch


def _probe_gram(kernel, cross, landmarks, probe):
    """Reuse landmark columns and restrict other columns to the probe if possible."""
    positions = {int(i): j for j, i in enumerate(landmarks)}
    get_rows = getattr(kernel, "get_column_rows", None)
    exact = np.empty((len(probe), len(probe)), dtype=np.float64)
    for j, i in enumerate(probe.tolist()):
        if i in positions:
            exact[:, j] = cross[probe, positions[i]]
        elif get_rows is not None:
            exact[:, j] = get_rows(i, probe).cpu().numpy()
        else:
            exact[:, j] = kernel.get_column(i)[probe].cpu().numpy()
    return exact


@torch.no_grad()
def select_direct(
    kernel: KernelMatrix,
    *,
    anchors: Sequence[int],
    batch_size: int,
    seed: int,
    landmark_count: int = 512,
    probe_count: int = 256,
) -> tuple[torch.Tensor, dict]:
    """Project all frames, then run native DIRECT on the remaining candidates.

    Both independent samples include already selected frames in their population.
    The probe measures relative Frobenius error and never affects the selection.
    """
    for name, size in (("landmark_count", landmark_count), ("probe_count", probe_count)):
        if isinstance(size, bool) or not isinstance(size, (int, np.integer)) or size < 1:
            raise ValueError(f"{name} must be a positive integer.")
    if batch_size == 0:
        return torch.empty(0, dtype=torch.long), {}

    try:
        from scipy import linalg
        from threadpoolctl import threadpool_limits
    except ImportError as exc:
        raise ImportError("KME DIRECT requires scipy, threadpoolctl and scikit-learn.") from exc

    n = kernel.get_number_of_columns()
    seed = int(seed)
    streams = np.random.SeedSequence(seed).spawn(2)
    landmarks = np.sort(np.random.default_rng(streams[0]).choice(n, min(n, landmark_count), replace=False))
    probe = np.sort(np.random.default_rng(streams[1]).choice(n, min(n, probe_count), replace=False))

    cross = np.empty((n, len(landmarks)), dtype=np.float64)
    for j, i in enumerate(landmarks.tolist()):
        cross[:, j] = kernel.get_column(i).cpu().numpy()
    gram = cross[landmarks]
    with threadpool_limits(limits=4, user_api="blas"):
        values, vectors = linalg.eigh((gram + gram.T) * 0.5, driver="evd")
        cutoff = len(landmarks) * np.finfo(np.float64).eps * values[-1]
        keep = values > cutoff
        if not keep.any() or values[0] < -cutoff:
            raise ArithmeticError("Invalid DIRECT landmark eigenspectrum.")
        # The symmetric inverse square root preserves the landmark axes. An
        # arbitrary rotation here changes DIRECT's per-coordinate scaling.
        basis = vectors[:, keep]
        inverse_root = (basis / np.sqrt(values[keep])) @ basis.T
        coordinates = cross @ inverse_root
        sampled = coordinates[probe]
        approx = sampled @ sampled.T

    exact = _probe_gram(kernel, cross, landmarks, probe)
    del cross
    norm = np.linalg.norm(exact, ord="fro")
    if norm == 0 or not np.isfinite(norm):
        raise ArithmeticError("Relative error requires a finite, nonzero probe kernel.")
    error = float(np.linalg.norm(approx - exact, ord="fro") / norm)
    if not np.isfinite(error):
        raise ArithmeticError("Nonfinite DIRECT projection error.")

    available = np.ones(n, dtype=bool)
    available[list(anchors)] = False
    candidates = np.flatnonzero(available)
    if len(anchors):
        coordinates = coordinates[candidates]
    matrix = FeatureKernelMatrix(torch.from_numpy(coordinates).unsqueeze(0))
    with threadpool_limits(limits=1):
        local = direct_birch(
            matrix, batch_size=batch_size, random_state=seed, stable_center_ties=True,
        ).cpu()
    if local.numel() != batch_size or local.unique().numel() != batch_size:
        raise RuntimeError(f"DIRECT failed to select {batch_size} distinct candidate frames.")
    return torch.from_numpy(candidates)[local], {
        "algorithm": "Curator direct_birch",
        "frame_landmark_seed": seed,
        "frame_landmarks": landmarks.tolist(),
        "probe_frames": probe.tolist(),
        "numerical_rank": int(keep.sum()),
        "eigenvalue_cutoff": float(cutoff),
        "relative_nystrom_probe_frobenius_error": error,
    }
