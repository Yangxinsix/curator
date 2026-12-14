import torch
from torch import nn


class _ScriptResidualAdd(nn.Module):
    """Embed a fixed scale as a scalar constant in the exported graph."""

    __constants__ = ["scale"]

    def __init__(self, scale: float):
        super().__init__()
        self.scale = scale

    def forward(self, x: torch.Tensor, update: torch.Tensor) -> torch.Tensor:
        return (x + update) * self.scale


class ResidualAdd(nn.Module):
    """Add a residual update and optionally scale the result."""

    def __init__(self, scale: float = 1.0):
        super().__init__()
        self.register_buffer("scale", torch.tensor(float(scale)), persistent=False)

    def __prepare_scriptable__(self) -> nn.Module:
        # TorchScript includes even non-persistent buffers in state_dict().
        # Preserve the eager checkpoint keys and the exact configured scale.
        return _ScriptResidualAdd(self.scale.item()).train(self.training)

    def forward(self, x: torch.Tensor, update: torch.Tensor) -> torch.Tensor:
        return (x + update) * self.scale
