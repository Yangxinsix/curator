"""Uniform atomic Nyström projection of a five-bandwidth Gaussian mixture."""
from __future__ import annotations

import hashlib
from dataclasses import dataclass

import numpy as np
import torch

from .nystrom import RawFeatures, _positive_integer, _raw_info, _slice, _squared_distances


_QUANTILES = (0.10, 0.25, 0.50, 0.75, 0.90)


def _validate(raw: RawFeatures) -> tuple[int, torch.device, tuple]:
    info = _raw_info(raw)
    first = raw if isinstance(raw, torch.Tensor) else raw[0][0]
    if first.dtype != torch.float64:
        raise ValueError("Q5 requires FP64 (float64) atomic features.")
    return info


def _take(raw: RawFeatures, indices: torch.Tensor) -> RawFeatures:
    if isinstance(raw, torch.Tensor):
        return raw.index_select(0, indices)
    return [(a.index_select(0, indices), b.index_select(0, indices)) for a, b in raw]


def _explicit(sample: RawFeatures) -> torch.Tensor:
    """Expand only the calibration sample, directly into one contiguous matrix."""
    if isinstance(sample, torch.Tensor):
        return sample
    rows = len(sample[0][0])
    widths = [a.shape[1] * b.shape[1] for a, b in sample]
    dense = sample[0][0].new_empty((rows, sum(widths)))
    for (a, b), block in zip(sample, dense.split(widths, dim=1)):
        torch.mul(a[:, :, None], b[:, None, :], out=block.view(rows, a.shape[1], b.shape[1]))
    return dense


def _calibrate(sample: RawFeatures) -> tuple[tuple[float, ...], int]:
    # Direct subtraction avoids counting cancellation noise on duplicate gradients.
    gradients = _explicit(sample)
    if gradients.is_cuda:
        distances = torch.pdist(gradients).cpu().numpy()
    else:
        from scipy.spatial.distance import pdist

        distances = pdist(gradients.cpu().numpy(), metric="euclidean")
    del gradients
    if not np.isfinite(distances).all():
        raise ValueError("Nonfinite sampled gradient distances.")
    positive = distances[distances > 0]
    if not len(positive):
        raise ValueError("No strictly positive sampled gradient distances.")
    return tuple(np.quantile(positive, _QUANTILES, overwrite_input=True).tolist()), len(positive)


def _mixture(x: RawFeatures, y: RawFeatures, sigmas: tuple[float, ...]) -> torch.Tensor:
    distance = _squared_distances(x, y)
    mixture = torch.zeros_like(distance)
    for sigma in sigmas:
        mixture.add_((distance / sigma).div_(sigma).mul_(-0.5).exp_())
    return mixture.mul_(1.0 / len(sigmas))


def _digest(indices: np.ndarray) -> str:
    return hashlib.sha256(indices.astype("<i8", copy=False).tobytes()).hexdigest()


@dataclass(frozen=True, eq=False, repr=False, kw_only=True)
class Q5NystromMap:
    """A reusable atomic map fitted on the full ordered pool, including anchors.

    Each row of `raw` is a float64 descriptor or a gradient represented by
    pairs of float64 factors. Each pair contributes one flattened outer product.
    Five global scales apply to every atom pair. The projection retains only
    numerically positive directions, so the output width can be below
    `dimension` even when there are enough atoms.
    """

    dimension: int
    seed: int
    block_size: int
    sigmas: tuple[float, ...]
    sample_indices: np.ndarray
    landmark_indices: np.ndarray
    eigenvalue_cutoff: float
    _source_atoms: int
    _positive_pairs: int
    _reconstruction_error: float
    _layout: tuple
    _landmarks: RawFeatures
    _basis: torch.Tensor

    @property
    def rank(self) -> int:
        """Number of retained directions."""
        return self._basis.shape[1]

    @classmethod
    @torch.no_grad()
    def fit(
        cls, raw: RawFeatures, dimension: int = 2048, seed: int = 2026092901, block_size: int = 1024,
    ) -> "Q5NystromMap":
        """Calibrate on up to 4096 sampled atoms and fit uniformly drawn landmarks."""
        from scipy.linalg import eigh

        _positive_integer(dimension, "dimension")
        _positive_integer(block_size, "block_size")
        if not isinstance(seed, int) or isinstance(seed, bool) or seed < 0:
            raise ValueError("seed must be a nonnegative integer.")
        n, device, layout = _validate(raw)
        if n < 2:
            raise ValueError("Global bandwidth calibration requires at least two atoms.")

        # Restart the generator for landmarks so the draw is independent of calibration size.
        sample_ids = np.random.default_rng(seed).choice(n, min(n, 4096), replace=False)
        sigmas, positive_pairs = _calibrate(_take(raw, torch.as_tensor(sample_ids, device=device)))
        m = min(n, dimension)
        landmark_ids = np.random.default_rng(seed).choice(n, m, replace=False)
        landmarks = _take(raw, torch.as_tensor(landmark_ids, device=device))
        gram = torch.empty((m, m), device="cpu", dtype=torch.float64)
        for start in range(0, m, block_size):
            tile = _slice(landmarks, start, start + block_size)
            gram[start:start + block_size].copy_(_mixture(tile, landmarks, sigmas))
        gram = (gram + gram.T) * 0.5
        eigenvalues, vectors = eigh(gram.numpy(), driver="evd")
        cutoff = float(np.finfo(np.float64).eps * dimension * eigenvalues[-1])
        keep = eigenvalues > cutoff
        if eigenvalues[0] < -cutoff or not keep.any():
            raise ArithmeticError(f"Invalid Q5 landmark spectrum, minimum {eigenvalues[0]}, cutoff {cutoff}.")
        basis = torch.from_numpy(vectors[:, keep] / np.sqrt(eigenvalues[keep]))
        mapped = gram @ basis
        error = float((mapped @ mapped.T - gram).abs().max())
        if not error < 1e-7:
            raise ArithmeticError(f"Q5 landmark reconstruction error {error}.")
        return cls(
            dimension=dimension, seed=seed, block_size=block_size, sigmas=sigmas,
            sample_indices=sample_ids, landmark_indices=landmark_ids, eigenvalue_cutoff=cutoff,
            _source_atoms=n, _positive_pairs=positive_pairs, _reconstruction_error=error,
            _layout=layout, _landmarks=landmarks, _basis=basis.to(device),
        )

    @torch.no_grad()
    def transform(self, raw: RawFeatures) -> torch.Tensor:
        """Project compatible atoms in blocks and return a CPU float64 matrix."""
        n, device, layout = _validate(raw)
        if layout != self._layout or device != self._basis.device:
            raise ValueError("Q5 features must match the fitted coordinate layout and device.")
        psi = torch.empty((n, self.rank), device="cpu", dtype=torch.float64)
        for start in range(0, n, self.block_size):
            tile = _slice(raw, start, start + self.block_size)
            mapped = _mixture(tile, self._landmarks, self.sigmas) @ self._basis
            if not torch.isfinite(mapped.square().sum(1)).all():
                raise ArithmeticError("Nonfinite Q5 coordinates or row norms.")
            psi[start:start + self.block_size].copy_(mapped)
        return psi

    def diagnostics(self) -> dict:
        """Return JSON-compatible calibration, sampling and projection details."""
        return {
            "source_atoms": self._source_atoms,
            "sampled_atoms": len(self.sample_indices),
            "sampled_atom_ids_sha256": _digest(self.sample_indices),
            "positive_pairs": self._positive_pairs,
            "quantiles": list(_QUANTILES),
            "sigmas": list(self.sigmas),
            "seed": self.seed,
            "dimension": self.dimension,
            "landmark_count": len(self.landmark_indices),
            "landmark_ids_sha256": _digest(self.landmark_indices),
            "numerical_rank": self.rank,
            "eigenvalue_cutoff": self.eigenvalue_cutoff,
            "max_abs_landmark_reconstruction_error": self._reconstruction_error,
        }
