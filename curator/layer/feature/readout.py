"""Exact parameterization of the selected atomwise readout derivatives.

The returned factors use input-major outer-product coordinates.  For a torch
Linear this is a fixed permutation of ``weight.flatten(), bias``; Euclidean
distances and an iid Gaussian projection are unchanged by that permutation.
No empirical layer normalization is performed here.
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import torch
from torch import nn

from ..wrappers.scalar import ScalarLinearLayer


def readout_parameter_layout(module: nn.Module) -> Dict[str, Any]:
    """Describe supported native parameters without rejecting legacy features.

General equivariant layers need their own parameter Jacobian contraction.  An
unsupported description is intentionally harmless until a parameter-gradient
mapping requests it.
    """
    layout: Dict[str, Any] = {
        "supported": False,
        "kind": "unsupported",
        "module_type": type(module).__name__,
        "reason": "Expected torch Linear, Curator ScalarLinearLayer or single-path scalar e3nn Linear.",
    }
    if isinstance(module, (nn.Linear, ScalarLinearLayer)):
        layout.update(
            supported=True,
            kind="torch_linear",
            input_width=int(module.in_features),
            output_width=int(module.out_features),
            has_bias=module.bias is not None,
            weight_scale=1.0,
            parameter_count=int(module.weight.numel() + (module.bias.numel() if module.bias is not None else 0)),
            coordinate_order="input-major weight outer product, then bias coordinates",
        )
        if isinstance(module, ScalarLinearLayer):
            if module.weight_divisor == 0:
                layout.update(supported=False, reason="ScalarLinearLayer weight_divisor must be nonzero.")
                return layout
            layout.update(
                kind="curator_scalar_linear",
                weight_scale=module.weight_multiplier / module.weight_divisor,
                output_scale=module.output_multiplier,
            )
            # Existing frozen Nyström maps compare the entire layout dictionary.
            if module.activation is not None:
                layout["has_activation"] = True
        layout.pop("reason")
        return layout
    try:
        from e3nn.o3 import Linear
    except ImportError:
        return layout
    if not isinstance(module, Linear):
        return layout
    instructions = module.instructions
    scalar_input = len(module.irreps_in) == 1 and module.irreps_in[0].ir.l == 0
    scalar_output = len(module.irreps_out) == 1 and module.irreps_out[0].ir.l == 0
    if not scalar_input or not scalar_output or len(instructions) != 1:
        layout["reason"] = "e3nn readout requires exactly one dense scalar weight path."
        return layout
    width_in, width_out = int(module.irreps_in.dim), int(module.irreps_out.dim)
    instruction = instructions[0]
    bias = getattr(module, "bias", None)
    if (instruction.i_in != 0 or instruction.i_out != 0
            or tuple(instruction.path_shape) != (width_in, width_out)
            or module.weight.numel() != width_in * width_out
            or (bias is not None and bias.numel() != 0)
            or not getattr(module, "internal_weights", False)
            or not getattr(module, "shared_weights", False)):
        layout["reason"] = "e3nn readout requires internal shared scalar weights with no bias."
        return layout
    layout.update(
        supported=True,
        kind="e3nn_scalar_linear",
        input_width=width_in,
        output_width=width_out,
        has_bias=False,
        weight_scale=float(instruction.path_weight),
        parameter_count=int(module.weight.numel()),
        coordinate_order="input-major weight outer product",
    )
    layout.pop("reason")
    return layout


def parameter_gradient_factors(
    feats: List[torch.Tensor],
    grads: List[torch.Tensor],
    layouts: Optional[List[Dict[str, Any]]],
    *,
    layers: Optional[Dict[str, nn.Module]] = None,
) -> List[Tuple[torch.Tensor, torch.Tensor]]:
    """Convert captured ``[input, 1]`` and energy adjoints to true derivatives.

    Weight multipliers apply only to the input coordinates. An output
    multiplier acts on the adjoint and thus affects the bias as well.
    For a fused activation pass the named layers to evaluate its local VJP.
    """
    if layouts is None:
        raise ValueError("Joint readout-gradient mapping requires readout_layouts from FeatureExtractor.")
    if not feats or len(feats) != len(grads) or len(feats) != len(layouts):
        raise ValueError("Readout feature, gradient, and layout lists must have the same nonzero length.")
    pairs = []
    atom_count, device, dtype = None, None, None
    for index, (feat, grad, layout) in enumerate(zip(feats, grads, layouts)):
        if not layout.get("supported", False):
            raise ValueError(f"Unsupported readout parameter layout at layer {index}: {layout.get('reason', 'missing supported layout')}")
        if feat.ndim != 2 or grad.ndim != 2:
            raise ValueError(f"Readout layer {index} requires atom-by-channel feature and gradient matrices.")
        input_width = int(layout["input_width"])
        output_width = int(layout["output_width"])
        if feat.shape[1] != input_width + 1 or grad.shape[1] != output_width:
            raise ValueError(f"Readout layer {index} widths disagree with its parameter layout.")
        if feat.shape[0] != grad.shape[0] or (atom_count is not None and feat.shape[0] != atom_count):
            raise ValueError(f"Readout layer {index} has a different atom population.")
        if (not feat.is_floating_point() or not grad.is_floating_point()
                or feat.device != grad.device or feat.dtype != grad.dtype
                or (device is not None and (feat.device != device or feat.dtype != dtype))):
            raise ValueError("All readout factors must share a floating-point dtype and device.")
        scale = float(layout["weight_scale"])
        if not math.isfinite(scale):
            raise ValueError(f"Readout layer {index} has a nonfinite weight scale.")
        has_bias = bool(layout["has_bias"])
        expected_size = (input_width + int(has_bias)) * output_width
        if int(layout["parameter_count"]) != expected_size:
            raise ValueError(f"Readout layer {index} parameter count disagrees with its factors.")
        if has_bias and scale != 1.0 and layout.get("kind") != "curator_scalar_linear":
            raise ValueError("Scaled readout weights with bias require an explicit bias parameterization.")
        if not torch.equal(feat[:, -1], torch.ones_like(feat[:, -1])):
            raise ValueError(f"Readout layer {index} is missing the captured constant bias coordinate.")
        output_scale = float(layout.get("output_scale", 1.0))
        if not math.isfinite(output_scale):
            raise ValueError(f"Readout layer {index} has a nonfinite output scale.")
        if output_scale != 1.0:
            grad = grad * output_scale
        if layout.get("has_activation"):
            layer = layers.get(layout.get("module_name")) if layers is not None else None
            if not isinstance(layer, ScalarLinearLayer):
                raise ValueError("Fused scalar activation requires the original named readout layers.")
            # A forward hook sees the result after the fused activation.
            # Replay only its local derivative, leaving parameter grads alone.
            with torch.no_grad():
                affine = feat[:, :-1] @ layer._scaled_weight()
                if has_bias:
                    affine = affine + layer.bias
            with torch.enable_grad():
                affine.requires_grad_()
                grad, = torch.autograd.grad(layer.activation(affine), affine, grad)
        corrected = feat if has_bias else feat[:, :-1]
        if scale != 1.0:
            corrected = feat[:, :-1] * scale
            if has_bias:
                corrected = torch.cat((corrected, feat[:, -1:]), dim=1)
        pairs.append((corrected, grad))
        atom_count, device, dtype = feat.shape[0], feat.device, feat.dtype
    return pairs
