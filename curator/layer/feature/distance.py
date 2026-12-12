from __future__ import annotations

from typing import Optional, Tuple

import torch

try:
    from torch_scatter import scatter_add, scatter_mean
except ImportError:
    from curator.utils import scatter_add, scatter_mean

from .common import KernelName, Reduction


class DistanceMetrics:
    """Distance metrics over feature tensors."""

    def __init__(self, regularization: float = 1e-6, reduction: Optional[Reduction] = None) -> None:
        self.regularization = regularization
        self.reduction = reduction
        self.mean: Optional[torch.Tensor] = None
        self.std: Optional[torch.Tensor] = None
        self.precision: Optional[torch.Tensor] = None
        self.reference_distances: Optional[torch.Tensor] = None

    def fit(
        self,
        features: torch.Tensor,
        image_idx: Optional[torch.Tensor] = None,
        reduction: Optional[Reduction] = None,
    ) -> None:
        feats = self._prepare_features(features)
        self.mean, self.std, self.precision = self._moments([feats])
        self.reference_distances = self.score(feats, image_idx, reduction)

    def _moments(self, blocks) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Merge centered cross-products and standardize before inversion."""
        count = 0
        for block in blocks:
            if block.numel() == 0:
                continue
            block = block.double()
            n = len(block)
            center = block.mean(dim=0)
            diff = block - center
            if not count:
                mean = center
                cross = diff.T @ diff
            else:
                delta = center - mean
                cross += diff.T @ diff + torch.outer(delta, delta) * (n * count / (count + n))
                mean += delta * (n / (count + n))
            count += n
        if not count:
            raise ValueError("No reference features available.")
        cov = cross / max(1, count - 1)
        std = cov.diagonal().clamp_min(0).sqrt()
        std = torch.where(std > 0, std, torch.ones_like(std))
        cov = cov / torch.outer(std, std)
        cov.diagonal().add_(self.regularization)
        precision = torch.linalg.inv(cov)
        return mean, std, precision

    def fit_from_stats(
        self,
        stats,
        kernel: KernelName,
        image_idx: Optional[torch.Tensor] = None,
        reduction: Optional[Reduction] = None,
        streaming: bool = False,
    ) -> None:
        if streaming:
            self.fit_from_stats_streaming(stats, kernel, image_idx=image_idx, reduction=reduction)
            return
        features = stats.get_features(normalize=False)
        if kernel not in features:
            raise ValueError(f"Kernel '{kernel}' is not available in FeatureStatistics.")
        self.fit(features[kernel], image_idx=image_idx, reduction=reduction)

    def fit_from_stats_streaming(
        self,
        stats,
        kernel: KernelName,
        image_idx: Optional[torch.Tensor] = None,
        reduction: Optional[Reduction] = None,
    ) -> None:
        mean, std, precision = self._streaming_stats(stats, kernel)
        distances = self._streaming_distances(stats, kernel, mean, std, precision)
        self.mean = mean
        self.std = std
        self.precision = precision
        self.reference_distances = self._reduce(distances, image_idx, reduction)

    def _streaming_stats(self, stats, kernel: KernelName) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return self._moments(
            self._prepare_features(feats.detach().cpu()) for feats in stats.iter_kernel_features(kernel)
        )

    def _streaming_distances(
        self,
        stats,
        kernel: KernelName,
        mean: torch.Tensor,
        std: torch.Tensor,
        precision: torch.Tensor,
    ) -> torch.Tensor:
        distances = []
        for feats in stats.iter_kernel_features(kernel):
            feats = self._prepare_features(feats.detach().cpu())
            if feats.numel() == 0:
                continue
            norm = (feats - mean) / std
            dist_sq = torch.einsum("bi,ij,bj->b", norm, precision, norm)
            distances.append(torch.sqrt(torch.clamp(dist_sq, min=0.0)))
        if not distances:
            raise RuntimeError("No features available for streaming distances.")
        return torch.cat(distances, dim=0)

    def score(
        self,
        features: torch.Tensor,
        image_idx: Optional[torch.Tensor] = None,
        reduction: Optional[Reduction] = None,
    ) -> torch.Tensor:
        if self.mean is None or self.std is None or self.precision is None:
            raise RuntimeError("DistanceMetrics must be fit before scoring.")
        feats = self._prepare_features(features)
        norm = (feats - self.mean) / self.std
        dist_sq = torch.einsum("bi,ij,bj->b", norm, self.precision, norm)
        distances = torch.sqrt(torch.clamp(dist_sq, min=0.0))
        return self._reduce(distances, image_idx, reduction)

    def score_euclidean(
        self,
        features: torch.Tensor,
        image_idx: Optional[torch.Tensor] = None,
        reduction: Optional[Reduction] = None,
    ) -> torch.Tensor:
        distances = torch.norm(self._prepare_features(features), dim=1)
        return self._reduce(distances, image_idx, reduction)

    def score_cosine(
        self,
        features: torch.Tensor,
        image_idx: Optional[torch.Tensor] = None,
        reduction: Optional[Reduction] = None,
    ) -> torch.Tensor:
        feats = self._prepare_features(features)
        norms = torch.norm(feats, dim=1)
        distances = 1.0 - torch.sum(feats, dim=1) / torch.clamp(norms, min=1e-12)
        return self._reduce(distances, image_idx, reduction)

    def score_from_stats(
        self,
        stats,
        kernel: KernelName,
        image_idx: Optional[torch.Tensor] = None,
        reduction: Optional[Reduction] = None,
    ) -> torch.Tensor:
        features = stats.get_features(normalize=False)
        if kernel not in features:
            raise ValueError(f"Kernel '{kernel}' is not available in FeatureStatistics.")
        return self.score(features[kernel], image_idx=image_idx, reduction=reduction)

    @staticmethod
    def _prepare_features(features: torch.Tensor) -> torch.Tensor:
        if features.dim() == 3:
            features = features.mean(dim=0)
        if features.dim() == 1:
            features = features.unsqueeze(0)
        if features.dim() != 2:
            raise ValueError("Features must be 2D or 3D.")
        return features

    def _reduce(
        self,
        distances: torch.Tensor,
        image_idx: Optional[torch.Tensor],
        reduction: Optional[Reduction],
    ) -> torch.Tensor:
        reduction = reduction or self.reduction
        if reduction is None:
            return distances
        if image_idx is None:
            raise ValueError("image_idx is required for distance reduction.")
        if reduction == "mean":
            return scatter_mean(distances, image_idx, dim=0)
        if reduction == "sum":
            return scatter_add(distances, image_idx, dim=0)
        raise ValueError(f"Unsupported reduction '{reduction}'.")
