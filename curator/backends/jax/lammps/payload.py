"""Portable, single-domain JAX weights for LAMMPS full neighbor lists."""

from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

from ase.data import atomic_numbers, chemical_symbols
import numpy as np

from .. import checkpoint
from ..registry import TARGETS
from ..tasks.calibration import Calibration


def _metadata(path):
    try:
        info = checkpoint.metadata(path)
        family, calibration = _check_model(info)
    except (KeyError, AttributeError, TypeError) as exc:
        raise ValueError(f"Invalid Curator JAX checkpoint metadata in {path}.") from exc
    return info, family, calibration


def single_domain(calibration):
    """Calibration can store one domain as a scalar or a length-one table."""
    refs = calibration.atomic_energies
    return (np.size(calibration.scale) == np.size(calibration.shift) == 1
            and (np.ndim(refs) < 2 or len(refs) == 1))


def _check_model(info):
    spec = info["model"]
    family = spec.get("name", "painn")
    if family == "qeq":
        raise ValueError("QEq requires a separate electrostatics bridge for LAMMPS.")
    if family not in TARGETS.values():
        raise ValueError(f"Unsupported JAX LAMMPS model family {family!r}.")
    if info.get("dtype") not in ("float32", "float64"):
        raise ValueError("JAX LAMMPS weights require float32 or float64.")
    for config in (info, spec, spec.get("representation", {})):
        modules = config.get("output_modules", [])
        for module in modules.values() if isinstance(modules, dict) else modules:
            target = module.get("_target_")
            if target == "curator.layer.ChargeEquilibration":
                raise ValueError("QEq is unsupported in JAX LAMMPS payloads.")
            if target not in ("curator.layer.GradientOutput", "curator.layer.GlobalRescaleShift",
                              "curator.layer.EnergyHessianOutput"):
                raise ValueError(f"Unsupported JAX output {target!r}. Direct force heads cannot be deployed.")
        if (config.get("force_output_strategy", "gradient") != "gradient" or config.get("direct_forces")
                or config.get("heads", ["energy"]) != ["energy"]):
            raise ValueError("JAX LAMMPS requires conservative energy gradients. Unsupported direct force head.")
    calibration = Calibration(**info["calibration"])
    if len(spec.get("domains", ["default"])) != 1 or not single_domain(calibration):
        raise ValueError("Multi-domain checkpoints require a single-domain model before JAX LAMMPS export.")
    topology = info.get("topology", {})
    if topology.get("max_neighbors") is not None:
        raise ValueError("Cannot deploy a capped JAX neighbor list with the full LAMMPS pair list.")
    if "cutoff" not in topology or set(topology) - {"cutoff", "max_neighbors"}:
        raise ValueError("JAX LAMMPS requires a full, directed single-domain neighbor topology.")
    return family, calibration


def _cutoffs(radial, angular, graph):
    if any(type(c) not in (float, int) or not 0 < c < math.inf for c in (radial, angular, graph)):
        raise ValueError("JAX LAMMPS cutoffs must be finite and positive.")
    if graph < max(radial, angular):
        raise ValueError("The training topology cutoff does not cover both model cutoffs.")
    return dict(radial=float(radial), angular=float(angular))


def _species(numbers, requested):
    if numbers is not None and (not isinstance(numbers, (list, tuple))
                                or any(type(z) is not int or not 1 <= z <= 118 for z in numbers)):
        raise ValueError("Model species must be atomic numbers in 1..118.")
    trained = [chemical_symbols[z] for z in numbers] if numbers else []
    if requested is None:
        requested = trained
    if not isinstance(requested, (list, tuple)) or not requested:
        raise ValueError("Provide --element-types explicitly when a checkpoint has no species.")
    trained = trained or list(requested)  # Converted PaiNN weights have a full periodic-table embedding.
    if (not all(isinstance(s, str) and atomic_numbers.get(s) for s in requested)
            or len(set(requested)) != len(requested) or len(trained) != len(requested)
            or set(trained) != set(requested)):
        raise ValueError("element_types must list each model species exactly once.")
    return trained, list(requested)


def _fingerprint(params, dtype):
    digest = hashlib.sha256()
    for name in sorted(params):
        value = np.asarray(params[name])
        if value.dtype != dtype or not np.isfinite(value).all():
            raise ValueError(f"Expected finite {dtype} weights for {name}.")
        digest.update(json.dumps((name, str(value.dtype), value.shape)).encode())
        digest.update(np.ascontiguousarray(value))
    return digest.hexdigest()


def read_payload(path) -> dict:
    """Check a deployed NPZ and return its manifest fields without starting JAX."""
    return load_payload(path)[0]


def load_payload(path):
    """Snapshot the validated model and NumPy weights when pair_coeff runs.

    The first force callback selects the device, potentially long after the
    package on disk has been replaced. Never reopen it to initialize JAX.
    """
    with Path(path).open("rb") as stream:
        info, family, calibration = _metadata(stream)
        package = info.get("lammps")
        if (info["format"] != checkpoint.FORMAT or info.get("weights_only") is not True
                or not isinstance(package, dict) or type(package.get("version")) is not int
                or package["version"] != 1):
            raise ValueError("Expected a deployed Curator JAX LAMMPS payload. Convert the training checkpoint first.")
        spec = info["model"]
        if not spec.get("species") or not isinstance(package.get("species"), list):
            raise ValueError("Missing model or LAMMPS species in the JAX payload.")
        trained, species = _species(spec["species"], package["species"])
        rep = spec.get("representation", {})
        radial = rep.get("cutoff")
        cutoffs = _cutoffs(radial, rep.get("angular_cutoff", radial), info["topology"]["cutoff"])
        stream.seek(0)
        with np.load(stream, allow_pickle=False) as archive:
            keys = archive.files
            if (len(keys) < 2 or len(set(keys)) != len(keys)
                    or any(k != "metadata" and not k.startswith("ema.") for k in keys)):
                raise ValueError("JAX LAMMPS payloads must contain only metadata and unique EMA weights.")
            params = {k[4:]: archive[k] for k in keys if k.startswith("ema.")}
    digest = _fingerprint(params, info["dtype"])
    if package.get("parameter_sha256") != digest:
        raise ValueError("JAX LAMMPS parameter checksum mismatch.")
    metadata = dict(family=family, dtype=info["dtype"], species=species, model_species=trained,
                    cutoffs=cutoffs, cutoff=max(cutoffs.values()), parameter_sha256=digest)
    return metadata, spec, params, calibration


def export_payload(source, path, species=None) -> dict:
    """Publish the effective EMA parameters, preserving calibration and LAMMPS type order."""
    import jax

    from ..models import enable_x64, load_model, model_from_spec
    from ..models.finetune import merge_lora

    source = checkpoint.resolve(source)
    path = Path(path).expanduser()
    if path.suffix != ".npz" or path.resolve() == source.resolve():
        raise ValueError("Use a separate .npz path for the JAX LAMMPS payload.")
    info, family, calibration = _metadata(source)
    if "lammps" in info:
        prior = read_payload(source)
        if species is None:
            species = prior["species"]
    dtype = info["dtype"]
    with jax.default_device(jax.devices("cpu")[0]), enable_x64(dtype == "float64"):
        try:
            model = model_from_spec(info["model"])
            expected = set(model.shapes())
        except (KeyError, TypeError) as exc:
            raise ValueError(f"Invalid JAX {family} model specification in {source}.") from exc
        with np.load(source, allow_pickle=False) as archive:
            names = {k[4:] for k in archive.files if k.startswith("ema.")}
            if names != expected or len(archive.files) != len(set(archive.files)):
                raise ValueError("JAX EMA parameters do not match the model. Direct force heads are unsupported.")
        params = checkpoint.restore(source, model, dtype)
        model, params = merge_lora(model, params)
        digest = _fingerprint(params, dtype)

        # Build the deployment spec from the actual model. This removes Hydra
        # options, training paths and adapter settings after folding the LoRA.
        rep = asdict(model)
        if family == "mace":
            # Select the numerical backend on the target, independent of the weights.
            rep.pop("backend", None)
        numbers = (rep.pop("species", None) or info["model"].get("species")
                   or info.get("statistics", {}).get("species"))
        trained, requested = _species(numbers, species)
        angular = getattr(model, "angular_cutoff", model.cutoff)
        cutoffs = _cutoffs(model.cutoff, angular, info["topology"]["cutoff"])
        average = rep.pop("avg_num_neighbors", 1.)
        spec = dict(name=family, representation=rep, species=[atomic_numbers[s] for s in trained],
                    avg_num_neighbors=average, domains=["default"])
        metadata = dict(
            format=checkpoint.FORMAT, model=spec, dtype=dtype, calibration=asdict(calibration),
            topology=dict(cutoff=max(cutoffs.values()), max_neighbors=None), weights_only=True, weights={},
            lammps=dict(version=1, species=requested, parameter_sha256=digest),
        )
        path.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=path.parent) as directory:
            tmp = Path(directory) / path.name
            checkpoint.save(tmp, metadata, {}, params, None)
            result = read_payload(tmp)
            restored, _, restored_calibration, _ = load_model(tmp)
            if restored != model or restored_calibration != calibration:
                raise ValueError("JAX LAMMPS export changed the model or its calibration.")
            tmp.replace(path)
    return result
