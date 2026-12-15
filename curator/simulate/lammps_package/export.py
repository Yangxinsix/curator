"""Probe calibrated models and publish their LAMMPS payloads atomically."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

from .manifest import (
    JAX_BACKENDS, JAX_PAYLOAD_SUFFIXES, SCHEMA, VERSION, _FORMATS, _OUTPUTS, _sha256, deployment_capacities,
    manifest_path, read_manifest,
)


def require_conservative_forces(model):
    """Never silently replace an independent force prediction with edge gradients."""
    from curator.layer import ForceOutput, GradientOutput

    if any(isinstance(m, ForceOutput) and not isinstance(m, GradientOutput)
           and m.produces_forces for m in model.modules()):
        raise ValueError(
            "LAMMPS requires conservative edge gradients. A DirectForceOutput "
            "cannot be substituted by the energy derivative."
        )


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
    require_conservative_forces(model)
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
    if backend == "native_cuda":
        from curator.model.descriptor.cdesc import MODEL_KINDS
        if family not in MODEL_KINDS:
            raise ValueError("Native CUDA export requires a supported local descriptor model.")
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
    return _metadata(
        backend, family=family, species=species, model_species=trained, ensemble_size=len(members),
        dtype=str(dtype).removeprefix("torch."), cutoff=max(radial, angular),
        cutoffs=dict(radial=radial, angular=angular), head=head, uncertainty=method,
    )


def _metadata(backend, *, ensemble_size=1, head=None, uncertainty="none", **model):
    outputs = [key for key in _OUTPUTS if key != "atomic_virial" or backend != "torchscript"]
    return dict(
        schema=SCHEMA, version=VERSION, backend=backend, units="metal", **model,
        head=head, ensemble_size=ensemble_size, energy_derivative_scaling_version=1,
        scaling=dict(applied_in_payload=True, external_scale=1.0, external_shift=0.0),
        capabilities=dict(outputs=outputs, uncertainty=uncertainty,
                          scalar_uncertainty=[], per_atom_uncertainty=[],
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
    from curator.graph.torch import freeze_message_passing
    from curator.simulate.lammps_mliap_interface import LAMMPS_MLIAP
    from curator.simulate.uncertainty._deploy import prepare_deploy_uncertainty

    prepare_deploy_uncertainty(model, spec, lammps_mliap=True)
    wrapper = LAMMPS_MLIAP(model, metadata["species"], head=metadata["head"])
    wrapper.rcutfac = 0.5 * metadata["cutoff"]
    scalar = wrapper.scalar_uncertainty_output_keys
    atomic = wrapper.per_atom_uncertainty_output_keys
    wrapper.require_uncertainty_bridge = bool(scalar or atomic)
    # LAMMPS may load the artifact in a process without the caller's registry.
    freeze_message_passing(wrapper.model)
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


def _runtime(backend, metadata, *, message_passing=False, **capacities):
    import sys

    capabilities = metadata["capabilities"]
    jax = backend in JAX_BACKENDS
    python = backend in {"mliap", "jax"}
    native = backend == "native_cuda"
    uncertainty = bool(capabilities["scalar_uncertainty"] or capabilities["per_atom_uncertainty"])
    mpi_host = mpi_halo = False
    if backend == "mliap":
        from curator.model.descriptor.cdesc import MODEL_KINDS

        single = metadata["ensemble_size"] == 1 and metadata["head"] is None and not uncertainty
        mpi_host = single and metadata["family"] in MODEL_KINDS
        mpi_halo = single and message_passing
    packages = ["CURATOR"]
    if python:
        packages.extend(["ML-IAP", "PYTHON"])
    if native:
        packages.append("KOKKOS")
    runtime = dict(
        mpi=mpi_host or mpi_halo or native or jax, mpi_host_only=mpi_host or backend == "jax",
        mpi_single_node=native,
        newton="on", kokkos_required=native,
        ghost_semantics=("local_periodic_fold" if jax or backend == "torchscript"
                         else "owned_energy_ghost_reverse"),
        python_required=python, libtorch_required=not jax, required_lammps_packages=packages,
        uncertainty_bridge_required=uncertainty,
        python=f"{sys.version_info.major}.{sys.version_info.minor}",
    )
    if jax:
        from importlib.metadata import version

        runtime.update(jax=version("jax"), jaxlib=version("jaxlib"),
                       mpi_ghost_semantics="owned_energy_ghost_reverse")
        if backend == "pjrt":
            runtime.update(pjrt_abi=1, platform="cuda", **capacities)
    else:
        import torch

        runtime.update(pytorch=torch.__version__, cuda=torch.version.cuda,
                       libtorch_cxx11_abi=bool(torch._C._GLIBCXX_USE_CXX11_ABI))
    return runtime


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


def _save_torch(model, directory, backend, species, head, uncertainty_spec, reference_fallback):
    import copy
    import torch

    source = copy.deepcopy(model).cpu().eval()
    metadata = _prepare_model(source, species, head, backend, uncertainty_spec)
    if backend != "native_cuda":
        metadata["parameter_sha256"] = _parameter_fingerprint(source)
    graph, types = _probe_graph(metadata)
    with torch.enable_grad():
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
    return metadata, payload


def _save_jax(source, directory, backend, species, head, uncertainty_spec, **capacities):
    if not isinstance(source, (str, Path)):
        raise ValueError("JAX deployment requires a single JAX run directory or .npz checkpoint.")
    if head is not None or (uncertainty_spec or {}).get("method", "none") not in (None, "none"):
        raise ValueError("JAX deployment does not support head selection or uncertainty.")
    payload = directory / ("model" + JAX_PAYLOAD_SUFFIXES[backend])
    try:
        if backend == "pjrt":
            from curator.backends.jax.lammps.pjrt import export_stablehlo

            info = export_stablehlo(source, payload, species=species, platform="cuda",
                                    halo_path=directory / "halo.mlirbc", **capacities)
        else:
            from curator.backends.jax.lammps.payload import export_payload

            info = export_payload(source, payload, species=species)
    except ModuleNotFoundError as exc:
        if exc.name not in ("jax", "jaxlib", "optax", "e3nn_jax"):
            raise
        raise ImportError("Install curator-torch[jax] to deploy a JAX model for LAMMPS.") from exc
    keys = ("family", "dtype", "species", "model_species", "cutoff", "cutoffs", "parameter_sha256")
    metadata = _metadata(backend, **{key: info[key] for key in keys})
    if backend == "pjrt":
        metadata["halo_payload"] = dict(_payload(directory / "halo.mlirbc", backend),
                                        max_width=info["max_halo_width"])
    return metadata, payload


def export_lammps_package(
    model, target: str | Path, *, species=None, backend: str = "auto",
    uncertainty_spec=None, head: int | None = None, reference_fallback: bool = True,
    total_charge: float = 0., diagnostic_only: bool = False, replace_manifest: bool = True,
    max_atoms: int | None = None, max_edges: int | None = None,
) -> Path:
    """Publish a calibrated LAMMPS model, keeping the source unchanged.

    Auto uses ML-IAP. Native CUDA is opt-in and can include a CPU ML-IAP
    reference from the same weights. TorchScript is an explicit single-model
    alternative for conservative, scriptable potentials. For "jax" and "pjrt",
    pass a JAX run directory or NPZ checkpoint as the model. "pjrt" also
    needs fixed per-rank capacities for atoms (including MPI ghosts) and directed edges.
    """
    from tempfile import TemporaryDirectory

    backend = {"auto": "mliap", "python": "mliap", "native": "native_cuda"}.get(backend, backend)
    if backend not in _FORMATS:
        raise ValueError(f"Unknown LAMMPS deployment backend: {backend!r}")
    capacities = deployment_capacities(backend, max_atoms, max_edges)
    if total_charge or diagnostic_only:
        raise ValueError("Charged and diagnostic-only LAMMPS packages are not supported.")
    destination = manifest_path(target).absolute()
    if not replace_manifest and destination.exists():
        raise FileExistsError(f"Output already exists at {destination}. Choose a new manifest.")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".curator-export-", dir=destination.parent) as temp:
        directory = Path(temp)
        if backend in JAX_BACKENDS:
            metadata, payload = _save_jax(model, directory, backend, species, head, uncertainty_spec, **capacities)
        else:
            metadata, payload = _save_torch(
                model, directory, backend, species, head, uncertainty_spec, reference_fallback,
            )
        metadata["payload"] = _payload(payload, backend)
        message_passing = False
        if backend == "mliap" and metadata["ensemble_size"] == 1:
            from curator.graph.torch import has_message_passing

            representation = getattr(model, "representation", None)
            message_passing = representation is not None and has_message_passing(representation)
        metadata["runtime"] = _runtime(backend, metadata, message_passing=message_passing, **capacities)
        staged = directory / "model.json"
        staged.write_text(json.dumps(metadata, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        read_manifest(staged)
        # Publish the validated manifest last, after all referenced payloads.
        for entry in (metadata["payload"], metadata.get("halo_payload"), metadata.get("fallback", {}).get("payload")):
            if entry:
                name = entry["path"]
                (directory / name).replace(destination.parent / name)
        if replace_manifest:
            staged.replace(destination)
        else:
            destination.hardlink_to(staged)
    return destination
