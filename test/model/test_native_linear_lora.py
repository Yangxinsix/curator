"""Native provider layers can be tested without downloading external models."""

import pytest
import torch
from torch import nn

from curator.layer.wrappers import WrapperConfig, resolve_wrapper_config
from curator.model.adapter._linear_lora import configure_linear_lora


@pytest.mark.parametrize("groups", [("readout",), ("backbone",), ("backbone", "readout")])
def test_linear_lora_selects_groups_and_preserves_shared_readout(groups):
    model = nn.Module()
    model.representation = nn.Sequential(nn.Linear(2, 3), nn.Linear(3, 1, bias=False)).double()
    model.readout = model.final_layer = model.representation[1]
    model.representation[0].bias.requires_grad_(False)
    x = torch.tensor([[0.1, 0.2]], dtype=torch.float64)
    initial = model.representation(x)
    cfg = resolve_wrapper_config(adapter="lora", lora_target_groups=groups, lora_freeze_base=True)
    configure_linear_lora(model, model.representation, [model.readout], cfg)
    assert model.final_layer is model.readout is model.representation[1]
    torch.testing.assert_close(model.representation(x), initial)
    for name, layer in zip(("backbone", "readout"), model.representation):
        assert hasattr(layer, "adapter") == (name in groups)
        assert not layer.weight.requires_grad
        if name in groups:
            with torch.no_grad():
                layer.adapter.lora_B.fill_(1.0)
    expected = model.representation(x)
    configure_linear_lora(model, model.representation, [model.readout], WrapperConfig())
    torch.testing.assert_close(model.representation(x), expected)
    assert model.readout is model.final_layer is model.representation[1]
    assert all(type(layer) is nn.Linear and layer.weight.requires_grad for layer in model.representation)
    assert not model.representation[0].bias.requires_grad


def test_linear_lora_rejects_unknown_targets_before_freezing():
    model = nn.Sequential(nn.Linear(2, 3))
    cfg = resolve_wrapper_config(adapter="lora", lora_target_groups=["unknown"], lora_freeze_base=True)
    with pytest.raises(ValueError, match="readout"):
        configure_linear_lora(model, model, [model[0]], cfg)
    assert model[0].weight.requires_grad
