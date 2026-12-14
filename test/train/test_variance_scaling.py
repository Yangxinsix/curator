from collections import OrderedDict

import pytest
import torch
from torch import nn

from curator.layer import VarianceScale
from curator.train import (
    ensure_variance_scales_fitted,
    fit_variance_scales,
)


class _ScaledChain(nn.Module):
    def __init__(self):
        super().__init__()
        self.first = VarianceScale()
        self.second = VarianceScale()

    def forward(self, x):
        return self.second(3.0 * self.first(2.0 * x))


def test_variance_scales_fit_in_forward_order():
    model = _ScaledChain()
    batches = [
        torch.tensor([[-1.0], [1.0]]),
        torch.tensor([[-1.0], [1.0]]),
    ]

    fitted = fit_variance_scales(model, batches)

    assert isinstance(fitted, OrderedDict)
    assert list(fitted) == ["first", "second"]
    assert fitted["first"] == pytest.approx(0.5)
    assert fitted["second"] == pytest.approx(1.0 / 3.0)
    ensure_variance_scales_fitted(model)
    torch.testing.assert_close(model(batches[0]), batches[0])


def test_variance_scale_validation_and_fixed_scale_preservation():
    model = _ScaledChain()
    model.first.set_scale(0.25)

    with pytest.raises(RuntimeError, match="second"):
        ensure_variance_scales_fitted(model)

    fitted = fit_variance_scales(
        model,
        [torch.tensor([[-1.0], [1.0]])],
        reset=False,
    )

    assert fitted["first"] == pytest.approx(0.25)
    assert bool(model.second.fitted.item())


def test_variance_scale_fitter_rejects_unexecuted_modules():
    class Conditional(nn.Module):
        def __init__(self):
            super().__init__()
            self.used = VarianceScale()
            self.unused = VarianceScale()

        def forward(self, x):
            return self.used(x)

    with pytest.raises(RuntimeError, match="unused"):
        fit_variance_scales(
            Conditional(),
            [torch.tensor([[-1.0], [1.0]])],
        )


def test_failed_fit_restores_calibration_and_mixed_training_state():
    model = _ScaledChain()
    model.first.eval()
    model.first.set_scale(7.0)
    with pytest.raises(ValueError, match="positive finite variance"):
        fit_variance_scales(model, [torch.ones((4, 2))])
    assert model.training and not model.first.training and model.second.training
    assert not model.first._observing and not model.second._observing
    assert float(model.first.scale) == 7.0
    assert model.first.fitted and not model.second.fitted
    assert not model.first._forward_hooks


def test_variance_scale_ignores_padding_and_resolves_large_feature_offsets():
    layer = VarianceScale()
    layer.start_fitting()
    valid = torch.tensor([True, False])
    layer(torch.tensor([1.e12 - 2., 0.], dtype=torch.float64), mask=valid)
    layer(torch.tensor([1.e12 + 2., 0.], dtype=torch.float64), mask=valid)
    assert layer.fit() == pytest.approx(.5)
    layer.set_scale(torch.tensor([2.]))
    assert layer.scale.item() == 2.


@pytest.mark.parametrize("scale", [0., -1., float("inf"), float("nan")])
def test_variance_scale_rejects_invalid_values(scale):
    with pytest.raises(ValueError, match="finite positive"):
        VarianceScale(scale)
