"""Apply Curator's LoRA weights to a provider's native PyTorch linear layers."""

from __future__ import annotations

import torch
from torch import nn

from curator.layer.wrappers.config import WrapperConfig
from curator.layer.wrappers.utils import SingleWeightLoRAModuleMixin


class _LoRALinear(SingleWeightLoRAModuleMixin, nn.Linear):
    def __init__(self, linear: nn.Linear, cfg: WrapperConfig) -> None:
        super().__init__(linear.in_features, linear.out_features, linear.bias is not None, device="meta")
        self.weight = linear.weight
        self.bias = linear.bias
        self._init_single_weight_elora(self.weight.shape, rank=cfg.lora_rank, alpha=cfg.lora_alpha)
        self.adapter.to(self.weight)

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        return nn.functional.linear(input, self._apply_single_weight_elora(self.weight), self.bias)

    def merge_elora(self) -> None:
        self._merge_single_weight_elora(self.weight)

    def plain(self) -> nn.Linear:
        self.merge_elora()
        layer = nn.Linear(self.in_features, self.out_features, self.bias is not None, device="meta")
        layer.weight = self.weight
        layer.bias = self.bias
        return layer


def configure_linear_lora(
    model: nn.Module, representation: nn.Module, readouts: list[nn.Module], cfg: WrapperConfig
) -> None:
    """Patch a private copy, including aliases of a readout that is itself a Linear."""
    existing = [m for m in representation.modules() if isinstance(m, _LoRALinear)]
    if existing and cfg.adapter == "lora":
        if cfg != model._wrapper_config:
            raise ValueError("Merge the existing LoRA weights before changing the adapter configuration.")
        return
    if cfg.adapter == "lora":
        groups = set(cfg.lora_target_groups or ("readout",))
        if groups - {"readout", "backbone"}:
            raise ValueError("Native linear LoRA targets must be 'readout' or 'backbone'.")
        readout_layers = {layer for root in readouts for layer in root.modules()}
        layers = [
            layer for layer in representation.modules()
            if type(layer) is nn.Linear and ("readout" if layer in readout_layers else "backbone") in groups
        ]
        if not layers:
            raise ValueError(f"No nn.Linear layers found in the requested LoRA groups {sorted(groups)}.")
        if cfg.lora_freeze_base:
            representation._lora_frozen = {name for name, p in representation.named_parameters() if p.requires_grad}
            representation.requires_grad_(False)
        replacements = {layer: _LoRALinear(layer, cfg) for layer in layers}
    else:
        replacements = {layer: layer.plain() for layer in existing}
        if hasattr(representation, "_lora_frozen"):
            for name, param in representation.named_parameters():
                if name in representation._lora_frozen:
                    param.requires_grad_(True)
            del representation._lora_frozen

    # named_children() drops duplicates, including the public readout aliases.
    for parent in model.modules():
        for name, child in parent._modules.items():
            if child in replacements:
                setattr(parent, name, replacements[child])
