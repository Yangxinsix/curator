"""Fixed scalar calibration for hidden features, independent of physical units."""

import math
from typing import Optional, Union

import torch
from torch import nn


class _Moments:
    """Merge per-batch means and squared deviations without retaining samples."""

    def __init__(self):
        self.count = 0
        self.mean = None
        self.m2 = None

    def update(self, x: torch.Tensor) -> None:
        if x.numel() == 0:
            return
        samples = x.detach().double().reshape(-1, x.shape[-1] if x.ndim > 1 else 1)
        n = samples.shape[0]
        variance, mean = torch.var_mean(samples, dim=0, unbiased=False)
        if not self.count:
            self.mean, self.m2 = mean, variance * n
        else:
            if self.mean.shape != mean.shape:
                raise ValueError("The number of observed feature channels changed.")
            delta = mean - self.mean
            total = self.count + n
            self.mean = self.mean + delta * (n / total)
            self.m2 = self.m2 + variance * n + delta.square() * (self.count * n / total)
        self.count += n

    def variance(self) -> torch.Tensor:
        if not self.count:
            raise RuntimeError("VarianceScale did not observe any samples.")
        variance = self.m2.mean() / self.count
        if not torch.isfinite(variance) or variance <= 0:
            raise ValueError("Observed features must have positive finite variance.")
        return variance


class VarianceScale(nn.Module):
    """Fit one multiplier to the mean channel variance of valid rows.

    An unfitted layer starts at unity. Only the scale and fitted flag enter
    the state dict. During inference no device-to-host reads are required.
    """

    def __init__(self, scale: Optional[float] = None):
        super().__init__()
        if scale is not None and (not math.isfinite(scale) or scale <= 0):
            raise ValueError("VarianceScale scale must be a finite positive scalar.")
        self.register_buffer("scale", torch.tensor(1.0 if scale is None else float(scale)))
        self.register_buffer("fitted", torch.tensor(scale is not None, dtype=torch.bool))
        self.stop_fitting()

    def start_fitting(self) -> None:
        self.reset()
        self._observing = True
        self._moments = _Moments()

    def reset(self) -> None:
        self.scale.fill_(1.0)
        self.fitted.fill_(False)
        self.stop_fitting()

    def stop_fitting(self) -> None:
        self._observing = False
        self._moments = None
        self._reference = None
        self._has_reference = None

    @torch.no_grad()
    def set_scale(self, scale: Union[float, torch.Tensor]) -> None:
        value = torch.as_tensor(scale, device=self.scale.device, dtype=self.scale.dtype)
        if value.numel() != 1 or not torch.isfinite(value) or value <= 0:
            raise ValueError("VarianceScale scale must be a finite positive scalar.")
        self.scale.copy_(value.reshape(()))
        self.fitted.fill_(True)

    @torch.no_grad()
    def _observe(
        self, x: torch.Tensor, ref: Optional[torch.Tensor], mask: Optional[torch.Tensor],
    ) -> None:
        if self._has_reference is not None and self._has_reference != (ref is not None):
            raise ValueError("Pass ref either for every observed batch or for none of them.")
        self._has_reference = ref is not None
        self._moments.update(x if mask is None else x[mask])
        if ref is not None:
            if self._reference is None:
                self._reference = _Moments()
            self._reference.update(ref if mask is None else ref[mask])

    def fit(self) -> float:
        if self._moments is None:
            raise RuntimeError("VarianceScale did not observe any samples.")
        variance = self._moments.variance()
        target = self._reference.variance() if self._reference is not None else 1.0
        self.set_scale(torch.sqrt(target / variance))
        self.stop_fitting()
        return self.scale.item()

    def forward(
        self,
        x: torch.Tensor,
        ref: Optional[torch.Tensor] = None,
        mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if not torch.jit.is_scripting() and self._observing:
            self._observe(x, ref, mask)
        return x * self.scale
