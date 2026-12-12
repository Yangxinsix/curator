"""Portable model packages for LAMMPS pair_style curator.

Reading the manifest never imports Torch or deserializes model payloads.
Checksums detect damage, but do not authenticate a package or make Python
models from an untrusted source safe to execute.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
from pathlib import Path, PureWindowsPath
from typing import Iterable

SCHEMA = "curator.lammps.model"
VERSION = 1
_FORMATS = {"native_cuda": "cdesc", "torchscript": "torchscript", "mliap": "python"}


def manifest_path(path: str | Path) -> Path:
    path = Path(path).expanduser()
    return path / "model.json" if path.is_dir() or path.suffix != ".json" else path


def is_lammps_package(path: str | Path) -> bool:
    path = Path(path).expanduser()
    return (path / "model.json").is_file() if path.is_dir() else path.suffix == ".json"


def _sha256(filename: Path) -> str:
    digest = hashlib.sha256()
    with filename.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _validate_sha256(value) -> None:
    if not isinstance(value, str) or not re.fullmatch("[0-9a-f]{64}", value):
        raise ValueError("Expected a lowercase hexadecimal SHA-256 checksum.")


def _read_entry(root: Path, entry: dict, verify: bool) -> None:
    backend = entry.get("backend") if isinstance(entry, dict) else None
    if not isinstance(backend, str) or backend not in _FORMATS:
        raise ValueError("Unknown LAMMPS model backend.")
    runtime = entry.get("runtime")
    if not isinstance(runtime, dict) or type(runtime.get("mpi")) is not bool:
        raise ValueError("LAMMPS runtime must declare MPI support.")
    for key in ("kokkos_required", "mpi_requires_kokkos_halo", "mpi_host_only", "uncertainty_bridge_required"):
        if key in runtime and type(runtime[key]) is not bool:
            raise ValueError(f"LAMMPS runtime flag {key} must be boolean.")
    if runtime.get("newton", "on") != "on":
        raise ValueError("Unified Curator model packages require newton on.")
    payload = entry.get("payload")
    if not isinstance(payload, dict) or payload.get("format") != _FORMATS[backend]:
        raise ValueError("LAMMPS payload format does not match its backend.")
    name = payload.get("path")
    if (not isinstance(name, str) or not name or "\x00" in name or PureWindowsPath(name).anchor
            or "\\" in name or ".." in Path(name).parts):
        raise ValueError("LAMMPS model payload paths must stay inside the package.")
    filename = (root / name).resolve()
    if not filename.is_relative_to(root):
        raise ValueError("LAMMPS model payload symlinks must stay inside the package.")
    if not filename.is_file():
        raise FileNotFoundError(filename)
    _validate_sha256(payload.get("sha256"))
    if verify and _sha256(filename) != payload["sha256"]:
        raise ValueError(f"LAMMPS model payload checksum mismatch: {filename}")


def _unique_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate LAMMPS manifest key: {key!r}")
        result[key] = value
    return result


def _finite_number(text):
    value = float(text)
    if not math.isfinite(value):
        raise ValueError("LAMMPS manifest numbers must be finite.")
    return value


def read_manifest(path: str | Path, *, verify: bool = True) -> dict:
    """Check the v1 model contract, including every optional fallback payload."""
    from ase.data import atomic_numbers

    path = manifest_path(path)
    if path.stat().st_size > 1024 * 1024:
        raise ValueError("LAMMPS model manifest exceeds 1 MiB.")
    metadata = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_unique_keys,
                          parse_float=_finite_number, parse_constant=_finite_number)
    if not isinstance(metadata, dict) or metadata.get("schema") != SCHEMA:
        raise ValueError("Unsupported Curator LAMMPS model manifest schema.")
    version = metadata.get("version")
    if any(type(v) is not int or v != VERSION for v in (version, metadata.get("schema_version", version))):
        raise ValueError("Unsupported Curator LAMMPS model manifest version.")
    species = metadata.get("species")
    if (not isinstance(species, list) or not species
            or not all(isinstance(s, str) and atomic_numbers.get(s) for s in species)
            or len(set(species)) != len(species)):
        raise ValueError("LAMMPS model species must be a nonempty, unique ordered list of element symbols.")
    trained = metadata.get("model_species", species)
    if (not isinstance(trained, list) or len(trained) != len(species)
            or not all(isinstance(s, str) for s in trained) or set(trained) != set(species)):
        raise ValueError("LAMMPS species and model_species must describe the same elements.")
    if "parameter_sha256" in metadata:
        _validate_sha256(metadata["parameter_sha256"])
    scaling_version = metadata.get("energy_derivative_scaling_version", 1)
    if type(scaling_version) is not int or scaling_version != 1:
        raise ValueError("LAMMPS deployment requires energy derivative scaling version 1.")
    if metadata.get("dtype", "float32") not in ("float32", "float64"):
        raise ValueError("LAMMPS model dtype must be float32 or float64.")
    cutoff = metadata.get("cutoff")
    if type(cutoff) not in (int, float) or not 0 < cutoff < math.inf:
        raise ValueError("LAMMPS model cutoff must be finite and positive.")
    if metadata.get("units") != "metal":
        raise ValueError("Curator LAMMPS deployments currently require units metal.")
    capabilities = metadata.get("capabilities")
    outputs = capabilities.get("outputs") if isinstance(capabilities, dict) else None
    if (not isinstance(outputs, list) or not all(isinstance(k, str) and k and "\x00" not in k for k in outputs)
            or not {"energy", "forces"}.issubset(outputs)):
        raise ValueError("LAMMPS model capabilities must declare outputs including energy and forces.")
    if metadata.get("backend") == "torchscript" and "atomic_virial" in outputs:
        raise ValueError("Curator TorchScript does not supply per-atom virials.")
    for key in ("charges", "production_md", "force_closure"):
        if key in capabilities and type(capabilities[key]) is not bool:
            raise ValueError(f"LAMMPS capability {key} must be boolean.")
    for key in ("scalar_uncertainty", "per_atom_uncertainty"):
        keys = capabilities.get(key, [])
        if not isinstance(keys, list) or not all(k in outputs for k in keys):
            raise ValueError(f"LAMMPS capability {key} must list declared outputs.")
    root = path.parent.resolve()
    _read_entry(root, metadata, verify)
    if "fallback" in metadata:
        fallback = metadata["fallback"]
        _read_entry(root, fallback, verify)
        if metadata["backend"] != "native_cuda" or fallback["backend"] != "mliap":
            raise ValueError("Only native CUDA packages can declare an ML-IAP fallback.")
    return metadata


def validate_capabilities(
    metadata: dict, *, species: Iterable[str] | None = None, units: str = "metal",
    mpi_ranks: int = 1, required_outputs: Iterable[str] = (), kokkos: bool | None = None,
    use_fallback: bool = False,
) -> None:
    """Validate a LAMMPS invocation against the selected executor's contract."""
    if units != metadata["units"]:
        raise ValueError(f"Model requires units {metadata['units']}, input requests {units}.")
    if species is not None and list(species) != metadata["species"]:
        raise ValueError("LAMMPS type order must match the manifest species order exactly.")
    capabilities = metadata["capabilities"]
    if capabilities.get("charges") or not capabilities.get("force_closure", True):
        raise ValueError("QEq and models without force closure are unsupported by this LAMMPS bridge.")
    entry = metadata.get("fallback") if use_fallback else metadata
    if not entry:
        raise ValueError("This LAMMPS package has no reference fallback.")
    runtime = entry["runtime"]
    if type(mpi_ranks) is not int or mpi_ranks < 1:
        raise ValueError("mpi_ranks must be a positive integer.")
    if mpi_ranks > 1 and not runtime["mpi"]:
        raise ValueError("This model executor supports one MPI rank.")
    if mpi_ranks > 1 and kokkos and runtime.get("mpi_host_only"):
        raise ValueError("Multi-rank ML-IAP is validated with the host brick communicator only.")
    if kokkos is False and (entry["backend"] == "native_cuda" or runtime.get("kokkos_required")
                            or (mpi_ranks > 1 and runtime.get("mpi_requires_kokkos_halo"))):
        raise ValueError("This model executor requires Kokkos.")
    missing = set(required_outputs) - set(capabilities["outputs"])
    if missing:
        raise ValueError(f"Model does not provide required LAMMPS outputs: {sorted(missing)}")


def _prepare_model(model, species, head, backend, uncertainty_spec):
    import torch
    from ase.data import atomic_numbers
    from curator.data import properties as p
    from curator.commands.deploy import _disable_internal_neighborlists
    from curator.utils import require_full_neighbor_list
    from curator.data._uncertainty import collect_uncertainty_outputs
    from curator.layer import ChargeEquilibration, GradientOutput, Strain
    from curator.model import EnsembleModel, NeuralNetworkPotential

    members = list(model.models) if isinstance(model, EnsembleModel) else [model]
    if not members or not all(isinstance(m, NeuralNetworkPotential) for m in members):
        raise TypeError("Export requires a Curator potential or ensemble, before scripting.")
    if any(isinstance(m, ChargeEquilibration) for m in model.modules()) or any(
        p.atomic_charge in m.model_outputs for m in members
    ):
        raise ValueError("QEq and charged models require a validated electrostatics bridge.")
    reps = [m.representation for m in members]
    trained = list(getattr(reps[0], "species", None) or species or [])
    if not trained:
        raise ValueError("Checkpoint has no trained species metadata. Provide --element-types explicitly.")
    species = list(species) if species is not None else trained
    if (not all(atomic_numbers.get(s) for s in species) or len(species) != len(set(species))
            or set(species) != set(trained)):
        raise ValueError("element_types must list each trained species exactly once.")
    if any(list(getattr(rep, "species", None) or trained) != trained for rep in reps[1:]):
        raise ValueError("Ensemble members must have identical ordered model species.")
    cutoffs = {(float(rep.cutoff), float(getattr(rep, "angular_cutoff", rep.cutoff))) for rep in reps}
    if len(cutoffs) != 1:
        raise ValueError("Ensemble members must share the same cutoffs.")
    radial, angular = cutoffs.pop()
    if not all(math.isfinite(c) and c > 0 for c in (radial, angular)):
        raise ValueError("LAMMPS cutoffs must be finite and positive.")
    dtypes = {param.dtype for param in model.parameters() if param.is_floating_point()}
    if dtypes not in ({torch.float32}, {torch.float64}):
        raise ValueError("LAMMPS model parameters must share float32 or float64 precision.")
    dtype = dtypes.pop()
    domains = [list(m.domain_modules) for m in model.modules() if getattr(m, "domain_modules", None)]
    if head is None and any(len(keys) > 1 for keys in domains):
        raise ValueError("Multi-domain models require --head with the numeric domain ID.")
    if head is not None and (type(head) is not int or not domains or any(str(head) not in keys for keys in domains)):
        raise ValueError(f"Unknown head/domain {head}.")
    method = str((uncertainty_spec or {}).get("method") or "none").lower()
    uncertainty = any(collect_uncertainty_outputs(model)) or method not in ("none", "", "null")
    if backend != "mliap" and (isinstance(model, EnsembleModel) or uncertainty or head is not None):
        raise ValueError(f"{backend} cannot drop ensembles, uncertainty or a selected head. Use ML-IAP.")
    family = type(reps[0]).__name__.lower()
    if backend == "native_cuda" and family not in {"mtp", "nep"}:
        raise ValueError("Native CUDA export is limited to supported MTP and NEP models.")
    for member in members:
        if member.energy_derivative_scaling_version != 1:
            raise ValueError("LAMMPS deployment requires energy derivative scaling version 1.")
        gradients = [m for m in member.output_modules if isinstance(m, GradientOutput)]
        if len(gradients) != 1 or not gradients[0].grad_on_edge_diff:
            raise ValueError("LAMMPS deployment requires conservative edge gradients.")
        # LAMMPS supplies the deformed edge vectors directly.
        for i in reversed(range(len(member.input_modules))):
            if isinstance(member.input_modules[i], Strain):
                del member.input_modules[i]
        if hasattr(member.representation, "set_inference_backend"):
            member.representation.set_inference_backend("reference")
    require_full_neighbor_list(model)
    _disable_internal_neighborlists(model)
    if len(members) > 1:
        if any(any(collect_uncertainty_outputs(m)) for m in members):
            raise ValueError("Ensembles cannot also expose member-specific uncertainty outputs.")
        if len({getattr(rep, "requires_neighbor_species", False) for rep in reps}) > 1:
            raise ValueError("Ensemble members require incompatible ML-IAP ghost layouts.")
        method = "ensemble"
    outputs = [p.energy, p.atomic_energy, p.forces, p.virial]
    if backend in {"mliap", "native_cuda"}:
        outputs.append("atomic_virial")
    return dict(
        schema=SCHEMA, version=VERSION, backend=backend, family=family,
        species=species, model_species=trained, ensemble_size=len(members),
        units="metal", dtype=str(dtype).removeprefix("torch."), cutoff=max(radial, angular),
        cutoffs=dict(radial=radial, angular=angular), head=head,
        energy_derivative_scaling_version=1,
        scaling=dict(applied_in_payload=True, external_scale=1.0, external_shift=0.0),
        capabilities=dict(outputs=outputs,
                          uncertainty=method, scalar_uncertainty=[], per_atom_uncertainty=[],
                          charges=False, force_closure=True, production_md=True),
    )


def _probe_graph(metadata):
    """An asymmetric, directed three-atom graph inside both cutoffs."""
    import torch
    from ase.data import atomic_numbers
    from curator.data import properties as p

    dtype = getattr(torch, metadata["dtype"])
    points = torch.tensor([[0, 0, 0], [.23, .05, -.12], [-.09, .31, .13]], dtype=dtype)
    points *= min(metadata["cutoffs"].values())
    edges = torch.tensor([[0, 1], [0, 2], [1, 0], [1, 2], [2, 0], [2, 1]])
    types = torch.arange(3) % len(metadata["species"])
    z = torch.tensor([atomic_numbers[s] for s in metadata["species"]])[types]
    batch = {
        p.n_atoms: torch.tensor([3]), p.n_pairs: torch.tensor([6]), p.Z: z,
        p.edge_idx: edges, p.edge_diff: points[edges[:, 1]] - points[edges[:, 0]],
        p.image_idx: torch.zeros(3, dtype=torch.long),
    }
    if metadata["head"] is not None:
        batch[p.domain] = torch.tensor([metadata["head"]])
        batch[p.domain_atom] = batch[p.domain].expand(3)
    return batch, types


def _probe_reference(model, graph):
    """Differentiate the original calibrated energy, before any bridge conversion."""
    import torch
    from curator.data import properties as p

    energies, gradients = [], []
    for member in getattr(model, "models", [model]):
        edges = graph[p.edge_diff].clone().requires_grad_()
        energy = member({**graph, p.edge_diff: edges})[p.energy].reshape(())
        gradient, = torch.autograd.grad(energy, edges)
        energies.append(energy.detach())
        gradients.append(gradient)
    return torch.stack(energies).mean(), torch.stack(gradients).mean(dim=0)


def _check(name, actual, expected):
    import torch

    if actual.shape != expected.shape or not torch.isfinite(actual).all() or not torch.allclose(
        actual, expected, rtol=2e-5, atol=2e-6
    ):
        raise ValueError(f"LAMMPS export probe failed for {name}. Check the energy calibration and gradients.")


def _save_mliap(model, metadata, path, spec, graph, types, reference):
    from types import SimpleNamespace

    import torch
    from curator.data import properties as p
    from curator.simulate.lammps_mliap_interface import LAMMPS_MLIAP
    from curator.simulate.uncertainty._deploy import prepare_deploy_uncertainty

    prepare_deploy_uncertainty(model, spec, lammps_mliap=True)
    wrapper = LAMMPS_MLIAP(model, metadata["species"], head=metadata["head"])
    wrapper.rcutfac = 0.5 * metadata["cutoff"]
    scalar = wrapper.scalar_uncertainty_output_keys
    atomic = wrapper.per_atom_uncertainty_output_keys
    wrapper.require_uncertainty_bridge = bool(scalar or atomic)
    torch.save(wrapper, path)
    data = SimpleNamespace(nlocal=3, ntotal=3, npairs=6, elems=types, tags=torch.arange(1, 4),
                           pair_i=graph[p.edge_idx][:, 0], pair_j=graph[p.edge_idx][:, 1],
                           rij=graph[p.edge_diff])
    use_ghost = wrapper._neighbor_species
    batch = wrapper._prepare_batch(data, use_ghost)
    output = wrapper._forward_model(batch, data, 3, 0, use_ghost)
    energy, gradient = reference
    _check(p.atomic_energy, output[p.atomic_energy].reshape(3).sum(), energy)
    _check(p.edge_forces, output[p.edge_forces], gradient)
    for key in (*scalar, *atomic):
        value = output.get(key)
        if value is None or value.numel() != (1 if key in scalar else 3) or not torch.isfinite(value).all():
            raise ValueError(f"LAMMPS export probe failed for uncertainty output {key!r}.")
    capabilities = metadata["capabilities"]
    capabilities.update(scalar_uncertainty=list(scalar), per_atom_uncertainty=list(atomic))
    capabilities["outputs"].extend([*scalar, *atomic])
    if (scalar or atomic) and capabilities["uncertainty"] in ("none", "", "null"):
        capabilities["uncertainty"] = "embedded"


def _save_torchscript(model, metadata, path, graph, reference):
    import torch
    from curator.commands.deploy import prepare_lammps_torchscript
    from curator.data import properties as p

    scripted, _ = prepare_lammps_torchscript(model)
    scripted.save(str(path), _extra_files={"cutoff": str(metadata["cutoff"]).encode("ascii")})
    output = scripted({k: v for k, v in graph.items() if k != p.image_idx})
    energy, gradient = reference
    forces = gradient.new_zeros((3, 3))
    forces.index_add_(0, graph[p.edge_idx][:, 0], gradient)
    forces.index_add_(0, graph[p.edge_idx][:, 1], -gradient)
    strain = graph[p.edge_diff].T @ gradient
    virial = -strain.reshape(1, 9)[:, [0, 4, 8, 5, 2, 1]]
    _check(p.energy, output[p.energy].reshape(()), energy)
    _check(p.atomic_energy, output[p.atomic_energy].reshape(3).sum(), energy)
    _check(p.forces, output[p.forces], forces)
    _check(p.virial, output[p.virial], virial)


def _runtime(backend, metadata):
    import sys
    import torch

    capabilities = metadata["capabilities"]
    python = backend == "mliap"
    uncertainty = bool(capabilities["scalar_uncertainty"] or capabilities["per_atom_uncertainty"])
    mpi_host = (python and metadata["family"] in {"painn", "mtp", "nep"}
                and metadata["ensemble_size"] == 1 and metadata["head"] is None and not uncertainty)
    native = backend == "native_cuda"
    packages = ["CURATOR"]
    if python:
        packages.extend(["ML-IAP", "PYTHON"])
    if native:
        packages.append("KOKKOS")
    return dict(
        mpi=mpi_host, mpi_host_only=mpi_host, newton="on", kokkos_required=native,
        ghost_semantics="local_periodic_fold" if backend == "torchscript" else "owned_energy_ghost_reverse",
        python_required=python, libtorch_required=True, required_lammps_packages=packages,
        uncertainty_bridge_required=uncertainty,
        python=f"{sys.version_info.major}.{sys.version_info.minor}", pytorch=torch.__version__,
        cuda=torch.version.cuda, libtorch_cxx11_abi=bool(torch._C._GLIBCXX_USE_CXX11_ABI),
    )


def _parameter_fingerprint(model):
    digest = hashlib.sha256()
    for name, value in sorted(model.named_parameters()):
        digest.update(json.dumps((name, str(value.dtype), list(value.shape))).encode())
        digest.update(value.detach().contiguous().numpy())
    return digest.hexdigest()


def _payload(path, backend):
    checksum = _sha256(path)
    # Publishing another manifest in the same directory must not invalidate
    # the previous deployment or overwrite an input named model.pt.
    name = f"{path.stem}-{checksum}{path.suffix}"
    path.rename(path.with_name(name))
    return dict(format=_FORMATS[backend], path=name, sha256=checksum)


def export_lammps_package(
    model, target: str | Path, *, species=None, backend: str = "auto",
    uncertainty_spec=None, head: int | None = None, reference_fallback: bool = True,
    total_charge: float = 0., diagnostic_only: bool = False,
) -> Path:
    """Publish a calibrated LAMMPS model, keeping the source unchanged.

    Auto uses ML-IAP. Native CUDA is opt-in and can include a CPU ML-IAP
    reference from the same weights. TorchScript is an explicit single-model
    alternative for conservative, scriptable potentials.
    """
    import copy
    from tempfile import TemporaryDirectory

    import torch

    backend = {"auto": "mliap", "python": "mliap", "native": "native_cuda"}.get(backend, backend)
    if backend not in _FORMATS:
        raise ValueError(f"Unknown LAMMPS deployment backend: {backend!r}")
    if total_charge or diagnostic_only:
        raise ValueError("Charged and diagnostic-only LAMMPS packages are not supported.")
    source = copy.deepcopy(model).cpu().eval()
    metadata = _prepare_model(source, species, head, backend, uncertainty_spec)
    if backend != "native_cuda":
        metadata["parameter_sha256"] = _parameter_fingerprint(source)
    graph, types = _probe_graph(metadata)
    destination = manifest_path(target).absolute()
    destination.parent.mkdir(parents=True, exist_ok=True)
    with torch.enable_grad(), TemporaryDirectory(prefix=".curator-export-", dir=destination.parent) as temp:
        directory = Path(temp)
        reference = _probe_reference(source, graph)
        payload = directory / "model.pt"
        if backend == "torchscript":
            _save_torchscript(source, metadata, payload, graph, reference)
        elif backend == "mliap":
            _save_mliap(source, metadata, payload, uncertainty_spec, graph, types, reference)
        else:
            from curator.model.descriptor.cdesc import export_cdesc

            payload = directory / "model.cdesc"
            metadata["parameter_sha256"] = export_cdesc(source, payload)
            if reference_fallback:
                fallback = directory / "reference.pt"
                _save_mliap(source, metadata, fallback, None, graph, types, reference)
                metadata["fallback"] = dict(backend="mliap", payload=_payload(fallback, "mliap"),
                                            runtime=_runtime("mliap", metadata))
        metadata["payload"] = _payload(payload, backend)
        metadata["runtime"] = _runtime(backend, metadata)
        staged = directory / "model.json"
        staged.write_text(json.dumps(metadata, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        read_manifest(staged)
        # Publish the validated manifest last, after all referenced payloads.
        for entry in (metadata, metadata.get("fallback")):
            if entry:
                name = entry["payload"]["path"]
                (directory / name).replace(destination.parent / name)
        staged.replace(destination)
    return destination
