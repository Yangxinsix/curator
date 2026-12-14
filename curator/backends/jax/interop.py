"""Offline conversion of single-domain, scalar-energy Curator PaiNN models.

Run in a separate process with both backends installed. Neither model training
nor checkpoint evaluation needs to import this module or deserialize Torch.
"""

import argparse
from collections.abc import Mapping
from pathlib import Path
import pickle

import numpy as np

from .models.finetune import merge_lora
from .models.painn import PaiNN
from .tasks.calibration import Calibration


def _single_calibration(calibration):
    shift, scale = np.asarray(calibration.shift), np.asarray(calibration.scale)
    if calibration.version != 1 or shift.size != 1 or scale.size != 1:
        raise ValueError("Export requires a single domain with energy calibration version 1")
    if not np.isfinite(shift).all() or not np.isfinite(scale).all() or scale.item() <= 0:
        raise ValueError("Invalid energy calibration")
    references = getattr(calibration, "atomic_energies", None)
    if references is not None:
        references = np.asarray(references)
        if references.shape not in ((119,), (1, 119)) or not np.isfinite(references).all():
            raise ValueError("Expected one finite reference energy per atomic number for a single domain")
        references = references.reshape(119)
    return shift.item(), scale.item(), references


def to_torch(model, params, calibration, *, outputs=("energy", "forces")):
    """Build a CPU potential in physical units, merging any JAX LoRA adapters."""
    import torch

    from curator.layer import GlobalRescaleShift, GradientOutput, PairwiseDistance
    from curator.model import NeuralNetworkPotential, Painn

    if set(params) != set(model.shapes()):
        raise ValueError("Model and parameter keys disagree")
    base, weights = merge_lora(model, params)
    if type(base) is not PaiNN:
        raise ValueError("Torch export supports single-domain PaiNN only")
    if not outputs or not set(outputs) <= {"energy", "forces", "stress", "virial", "edge_forces"}:
        raise ValueError("Unsupported PaiNN output selection")
    shift, scale, references = _single_calibration(calibration)
    state = {}
    for key, shape in base.shapes().items():
        array = np.asarray(weights[key])
        if array.shape != shape or not np.isfinite(array).all():
            raise ValueError(f"Invalid PaiNN array {key}, expected finite values of shape {shape}")
        state[key] = torch.from_numpy(array.copy())
    dtype = state["atom_embedding.weight"].dtype
    if dtype not in (torch.float32, torch.float64) or any(x.dtype != dtype for x in state.values()):
        raise ValueError("PaiNN weights require a common float32 or float64 dtype")
    with torch.random.fork_rng(devices=[]):
        rep = Painn(
            num_features=base.num_features, num_interactions=base.num_interactions,
            num_basis=base.num_basis, cutoff=float(base.cutoff),
        ).to(dtype=dtype)
    rep.load_state_dict(state, strict=True)
    rescale = GlobalRescaleShift().to(dtype=dtype)
    rescale.scales[0].scale.fill_(scale)
    rescale.shifts[0].shift.fill_(shift)
    if references is not None:
        rescale.atomic_shifts[0].values.copy_(torch.tensor(references, dtype=dtype))
        rescale.atomic_shifts[0].enabled.fill_(True)
    gradient = GradientOutput(
        model_outputs=[name for name in outputs if name != "energy"],
        compute_edge_forces="edge_forces" in outputs,
    )
    potential = NeuralNetworkPotential(
        representation=rep, input_modules=[PairwiseDistance()], output_modules=[gradient, rescale],
    )
    potential._initialized = True
    return potential.eval()


def _module_state(module):
    """Check behavior missing from a state dict before flattening a trusted model."""
    import torch

    from curator.layer import AtomwiseNN, CosineCutoff, GlobalRescaleShift, GradientOutput, PairwiseDistance, SineBasis
    from curator.layer.wrappers.scalar import ELoRAScalarLinearLayer, ScalarLinearLayer
    from curator.model import NeuralNetworkPotential, Painn

    rep, prefix = module, ""
    if type(module) is NeuralNetworkPotential:
        rep, prefix = module.representation, "representation."
        if module.energy_derivative_scaling_version != 1:
            raise ValueError("Convert energy calibration to version 1 before JAX import")
        if any(type(x) is not PairwiseDistance for x in module.input_modules):
            raise ValueError("Only PairwiseDistance input modules are supported")
        for layer in module.output_modules:
            if type(layer) is GlobalRescaleShift:
                if len(layer.heads) != 1 or layer.heads[0].key != "energy" or not layer.heads[0].atomwise_normalization:
                    raise ValueError("Expected one global energy scale and a per-atom energy shift")
            elif type(layer) is not GradientOutput:
                raise ValueError(f"Unsupported PaiNN output module {type(layer).__name__}")
    if type(rep) is not Painn or type(rep.readout) is not AtomwiseNN:
        raise ValueError("Expected Curator PaiNN with an AtomwiseNN energy readout")
    heads = rep.readout.heads
    if len(heads) != 1 or heads[0].key != "energy" or heads[0].reduction != "sum":
        raise ValueError("Only a single summed energy readout is supported")
    if (type(rep.atom_embedding) is not torch.nn.Embedding or rep.atomic_number_offset != 0
            or rep.message_residual_scale != 1. or any(type(m) is not torch.nn.Identity for m in rep.layer_scales)):
        raise ValueError("Expected standard PaiNN embedding, residuals and layer scales")
    for msg, update in zip(rep.message_layers, rep.update_layers):
        if (type(msg.scalar_norm) is not torch.nn.Identity or msg.cutoff_before_filter
                or msg.state_vector_scale != 1. or msg.message_vector_scale != 1.
                or not update.resnet or update.inner_product_scale != 1. or update.scalar_update_scale != 1.
                or update.scalar_first or update.eps != 1.e-8):
            raise ValueError("Expected standard PaiNN message and update equations")
        if (not msg.resnet or type(msg.cutoff_fn) is not CosineCutoff
                or type(msg.radial_basis) is not SineBasis
                or msg.cutoff_fn.cutoff != rep.cutoff or msg.radial_basis.cutoff != rep.cutoff
                or type(msg.scalar_message_mlp[1]) is not torch.nn.SiLU
                or type(update.update_mlp[1]) is not torch.nn.SiLU):
            raise ValueError("Expected standard PaiNN cosine cutoff, sine basis and SiLU layers")
    layers = rep.readout.readout_mlp
    if (len(layers) != 2 or type(layers[0].activation) is not torch.nn.SiLU
            or type(layers[1].activation) is not torch.nn.Identity):
        raise ValueError("Expected standard two-layer SiLU readout")
    state = dict(module.state_dict())
    # The multipliers and LoRA scale are not part of a flat state dict.
    with torch.no_grad():
        for name, layer in rep.named_modules():
            if type(layer) not in (ScalarLinearLayer, ELoRAScalarLinearLayer):
                continue
            if layer.activation is not None:
                raise ValueError(f"Unexpected fused activation at {name}")
            stem = prefix + name
            state[stem + ".weight"] = layer._scaled_weight() * layer.output_multiplier
            if layer.bias is not None:
                state[stem + ".bias"] = layer.bias * layer.output_multiplier
            if type(layer) is ELoRAScalarLinearLayer:
                state.pop(stem + ".adapter.lora_A", None)
                state.pop(stem + ".adapter.lora_B", None)
    return state, rep.cutoff


def _read_torch(source, trusted):
    import torch

    if isinstance(source, (str, Path)):
        try:
            source = torch.load(source, map_location="cpu", weights_only=not trusted)
        except pickle.UnpicklingError as exc:
            raise ValueError("Cannot read tensor weights. Use trusted=True only for trusted full models.") from exc
    cutoff = None
    if isinstance(source, Mapping):
        if source.get("energy_derivative_scaling_version", 1) != 1:
            raise ValueError("Convert energy calibration to version 1 before JAX import")
        if isinstance(source.get("model"), torch.nn.Module):
            source = source["model"]
        elif "state_dict" in source:
            cutoff = source.get("cutoff")
            source = source["state_dict"]
    if isinstance(source, torch.nn.Module):
        return _module_state(source)
    if not isinstance(source, Mapping) or not source:
        raise ValueError("Expected a Curator PaiNN module or state dictionary")
    if any(key.startswith("model.") for key in source):
        source = {k.removeprefix("model."): v for k, v in source.items() if k.startswith("model.")}
    return source, cutoff


def from_torch(source, *, trusted=False, cutoff=None, dtype=None):
    """Import a regular PaiNN state dict, or a full model with explicit trust.

    A bare state dict has no geometry convention. Supply its actual cutoff
    and use only standard Curator PaiNN cosine, sine and scalar layers.
    """
    import jax

    state, original_cutoff = _read_torch(source, trusted)
    if cutoff is not None and original_cutoff is not None and cutoff != original_cutoff:
        raise ValueError("Requested cutoff does not match the source model")
    cutoff = original_cutoff if cutoff is None else cutoff
    if cutoff is None or not np.isfinite(cutoff) or cutoff <= 0:
        raise ValueError("Supply the positive PaiNN cutoff for bare weight dictionaries")
    prefix = "representation." if "representation.atom_embedding.weight" in state else ""
    try:
        embedding = state[prefix + "atom_embedding.weight"]
        basis = state[prefix + "message_layers.0.filter_layer.weight"]
        depth = sum(name.startswith(prefix + "message_layers.") and name.endswith(".filter_layer.weight")
                    for name in state)
        model = PaiNN(num_features=embedding.shape[1], num_interactions=depth,
                      num_basis=basis.shape[0], cutoff=float(cutoff))
    except (KeyError, IndexError, AttributeError) as exc:
        raise ValueError("Expected Curator PaiNN embedding and message weights") from exc
    dtype = np.dtype(dtype if dtype is not None else str(embedding.dtype).removeprefix("torch."))
    if dtype not in (np.dtype("float32"), np.dtype("float64")):
        raise ValueError("Expected float32 or float64 weights")
    if dtype == np.dtype("float64") and not jax.config.x64_enabled:
        raise ValueError("Enable JAX x64 before importing float64 weights")
    calibration = Calibration()
    extra = {key for key in state if not key.startswith(prefix)}
    if extra:
        scales = [key for key in extra if key.endswith(".scales.0.scale")]
        if len(scales) != 1:
            raise ValueError("Expected a single standard energy calibration")
        head = scales[0].removesuffix("scales.0.scale")
        expected = {head + key for key in (
            "scales.0.scale", "shifts.0.shift", "atomic_scales.0.enabled", "atomic_scales.0.values",
            "atomic_shifts.0.enabled", "atomic_shifts.0.values",
        )}
        if extra != expected:
            raise ValueError("Unsupported or incomplete output-module weights")
        calibration = Calibration.from_torch(state, prefix=head)
        _single_calibration(calibration)
    try:
        params = model.from_torch(state, prefix=prefix, dtype=dtype)
    except KeyError as exc:
        raise ValueError(f"Missing PaiNN parameter {exc}") from exc
    if any(not np.isfinite(np.asarray(value)).all() for value in params.values()):
        raise ValueError("Nonfinite PaiNN parameters")
    return model, params, calibration


def load_for_torch(source, *, raw=False, require_full_neighbors=False):
    """Check the training graph before removing JAX checkpoint metadata."""
    from .models import load_model

    model, params, calibration, info = load_model(source, raw=raw)
    if require_full_neighbors and info.get("topology", {}).get("max_neighbors") is not None:
        raise ValueError("Cannot deploy a capped JAX neighbor list with the full LAMMPS pair list.")
    return model, params, calibration


def export_torch(model, params, calibration, target, *, format="weights", element_types=None):
    """Write weights, an eager model, energy/forces/virial TorchScript or ML-IAP."""
    import torch

    target = Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    potential = to_torch(model, params, calibration)
    if format == "weights":
        torch.save({
            "state_dict": potential.state_dict(),
            "cutoff": float(potential.representation.cutoff),
            "energy_derivative_scaling_version": 1,
        }, target)
    elif format == "model":
        torch.save(potential, target)
    elif format in {"torchscript", "mliap"}:
        from curator.commands.deploy import deploy

        # Keep the Torch deployer's derivative and calibration policy, passing
        # the converted model directly instead of pickling it to a temporary file.
        deploy([potential], target_path=str(target), device="cpu",
               lammps_mliap=format == "mliap", element_types=element_types)
    else:
        raise ValueError(f"Unknown export format {format!r}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="direction", required=True)
    outward = commands.add_parser("to-torch", help="Export JAX EMA weights or a CPU deployment")
    outward.add_argument("--format", default="weights", choices=("weights", "model", "torchscript", "mliap"))
    outward.add_argument("--raw", action="store_true", help="Use non-EMA weights")
    outward.add_argument("--element-types", nargs="+", help="ML-IAP species in type order")
    inward = commands.add_parser("from-torch", help="Convert standard PaiNN weights to a JAX NPZ file")
    inward.add_argument("--trusted", action="store_true", help="Allow pickle loading of trusted full models only")
    inward.add_argument("--cutoff", type=float, help="Required for a bare state dict")
    inward.add_argument("--dtype", choices=("float32", "float64"))
    for cmd in (outward, inward):
        cmd.add_argument("source", type=Path)
        cmd.add_argument("target", type=Path)
    args = parser.parse_args(argv)
    if args.target.exists():
        parser.error("Choose a new output path to preserve existing artifacts")
    if args.direction == "from-torch" and args.target.suffix != ".npz":
        parser.error("JAX weights must use a .npz target")
    if args.direction == "to-torch" and args.format == "mliap" and not args.element_types:
        parser.error("ML-IAP export requires --element-types in type order")

    import jax
    from .models import enable_x64, save_weights

    with enable_x64(), jax.default_device(jax.devices("cpu")[0]):
        if args.direction == "to-torch":
            model, params, calibration = load_for_torch(
                args.source, raw=args.raw, require_full_neighbors=args.format in {"mliap", "torchscript"},
            )
            export_torch(model, params, calibration, args.target,
                         format=args.format, element_types=args.element_types)
        else:
            model, params, calibration = from_torch(
                args.source, trusted=args.trusted, cutoff=args.cutoff, dtype=args.dtype,
            )
            args.target.parent.mkdir(parents=True, exist_ok=True)
            save_weights(args.target, model, params, calibration, str(params["atom_embedding.weight"].dtype))


if __name__ == "__main__":
    main()
