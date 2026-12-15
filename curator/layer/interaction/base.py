"""Common interface for graph message layers."""

import torch

# Historical import path retained for serialized models.
from curator.graph.torch import HaloExchange as LammpsMessagePassing

__all__ = ["Interaction", "LammpsMessagePassing"]


class Interaction(torch.nn.Module):
    """Base class for message-passing layers."""
