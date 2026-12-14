"""Unscaled, atomwise parameter gradients from a loaded Curator model."""
from __future__ import annotations

import torch
from torch import nn

from curator.data import properties
from ..utils import find_layer_by_name_recursive
from .extractor import FeatureExtractor
from .readout import parameter_gradient_factors


def _scalar_head(
    representation: nn.Module,
    graph: properties.Type,
    target_layer: str,
    target_domain: str | int | None,
) -> nn.Module:
    readout = find_layer_by_name_recursive(representation, "readout")
    domains = getattr(readout, "domain_modules", None)
    if domains is not None:
        if target_domain is None and len(domains) == 1:
            target_domain = next(iter(domains))
        if target_domain is None or str(target_domain) not in domains:
            raise ValueError("Set target_domain to a single existing readout domain.")
        if len(domains) > 1:
            if not str(target_domain).isdigit():
                raise ValueError("Curator multi-domain batches require a numeric target_domain.")
            domain = int(target_domain)
            for key in (properties.domain, properties.domain_atom):
                if key in graph and (graph[key] != domain).any():
                    raise ValueError("All atoms in the batch must belong to target_domain.")
            graph[properties.domain] = graph[properties.n_atoms].new_tensor([domain])
        readout = domains[str(target_domain)]
        representation = readout
    elif target_domain is not None:
        raise ValueError("target_domain is set but the model has no readout domains.")

    if target_layer == "readout":
        layer = readout
        if layer is None and (hasattr(representation, "readouts") or hasattr(representation, "readout_mlp")):
            layer = representation
    else:
        layer = find_layer_by_name_recursive(representation, target_layer)
    if not isinstance(layer, nn.Module):
        raise ValueError(f"Cannot find a hookable readout layer named {target_layer!r}.")
    if target_layer == "edge_readout" or layer is getattr(representation, "edge_readout", None):
        # Some edge models expose the same layer under the readout alias.
        # A graph may have exactly as many edges as atoms.
        raise ValueError("Atomic readout gradients require an atomwise head. Edge readouts are unsupported.")
    if getattr(layer, "separate_heads", False):
        raise ValueError("Separate readout heads require an explicit scalar tensor head.")
    # Match FeatureExtractor's last-readout convention for layerwise heads.
    layer = FeatureExtractor._default_target(layer)
    if isinstance(layer, nn.ModuleList) and len(layer):
        layer = layer[-1]
    return getattr(layer, "readout_mlp", layer)


@torch.inference_mode(False)
def atomic_readout_factors(
    model: nn.Module,
    data: properties.Type,
    *,
    target_layer: str = "readout",
    target_domain: str | int | None = None,
) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """Extract raw readout gradients for one collated FP64 batch in atom order.

    Use an eval-mode FP64 model and graph on the same device. The selected
    tensor head must act independently on atom rows and emit one scalar per
    atom. For each linear layer, the row-wise outer product of the returned
    detached matrices gives the input-major weight gradient followed by the
    real bias gradient, if present. Layer order follows forward execution.

    Only the tensor head is replayed under autograd. The backbone and input
    modules run without a graph, output modules (including rescaling) are
    skipped, and frozen parameters need not be enabled.
    """
    if model.training:
        raise ValueError("Call model.eval() before extracting atomic readout gradients.")
    if any(p.is_floating_point() and p.dtype != torch.float64 for p in model.parameters()):
        raise ValueError("Atomic readout gradients require an FP64 model.")
    representation = getattr(model, "representation", None)
    # External adapters may expose cutoff metadata as ``representation`` and
    # bind the actual readout to the adapter itself.
    if not isinstance(representation, nn.Module):
        representation = model
    # Input modules may enable gradients in place on positions or edge vectors.
    graph = data.copy()
    for key, value in graph.items():
        if torch.is_tensor(value):
            graph[key] = value.clone() if value.is_inference() else value.detach()
    head = _scalar_head(representation, graph, target_layer, target_domain)
    inputs = []

    def capture(_, args):
        if len(args) != 1 or not torch.is_tensor(args[0]) or args[0].ndim != 2:
            raise ValueError("A readout head must accept a single atom-by-channel tensor.")
        inputs.append(args[0].detach().clone())

    with torch.no_grad(), head.register_forward_pre_hook(capture):
        if representation is not model:
            for module in getattr(model, "input_modules", ()):
                graph = module(graph)
        representation(graph)
    if len(inputs) != 1:
        raise ValueError("The selected scalar readout head must execute exactly once per batch.")
    x, = inputs
    if x.dtype != torch.float64:
        raise ValueError("The readout input must have FP64 precision.")
    if properties.n_atoms in data and x.shape[0] != data[properties.n_atoms].sum().item():
        raise ValueError("The readout must cover every atom in the batch.")

    extractor = FeatureExtractor(target_layer=target_layer)
    try:
        extractor.attach_linear_hooks(head)
        if not extractor.hooks:
            raise ValueError("The readout has no supported linear layers.")
        with torch.enable_grad():
            values = head(x.requires_grad_())
            if not torch.is_tensor(values) or values.shape not in ((len(x),), (len(x), 1)):
                raise ValueError("The readout head must return one scalar per atom.")
            if not values.requires_grad:
                raise ValueError("The selected readout does not support autograd.")
            # Independent rows give all atomic adjoints in a single VJP. Stop
            # at the detached input, without accumulating parameter gradients.
            if torch.autograd.grad(values.sum(), x, allow_unused=True)[0] is None:
                raise ValueError("The readout is disconnected from its atomwise input.")
        captured = extractor({})
    finally:
        extractor.unhook()
    pairs = parameter_gradient_factors(
        captured[properties.feature], captured[properties.gradient],
        captured["readout_layouts"], layers=dict(head.named_modules()),
    )
    if sum(a.shape[1] * b.shape[1] for a, b in pairs) != sum(p.numel() for p in head.parameters()):
        raise ValueError("Unsupported readout parameters outside the captured linear layers.")
    if pairs[0][0].shape[0] != len(x) or pairs[0][0].dtype != torch.float64:
        raise ValueError("The readout gradients must have one FP64 row per atom.")
    return pairs
