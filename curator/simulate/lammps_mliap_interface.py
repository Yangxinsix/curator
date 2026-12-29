# The code is copied from https://github.com/ACEsuit/mace/blob/mace-mliap/mace/calculators/lammps_mliap_mace.py with modifications

import json
import logging
import os
import sys
import time
from contextlib import contextmanager, nullcontext
from typing import Dict, Optional, List
import numpy as np
from curator.data import properties
from curator.data._uncertainty import collect_uncertainty_outputs
from curator.graph.torch import has_message_passing
from curator.layer import GradientOutput, GlobalRescaleShift, PairwiseDistance
from curator.model.base import NeuralNetworkPotential
from curator.model.ensemble import EnsembleModel
from curator.model.painn import Painn

import torch
from ase.data import atomic_numbers

try:
    from lammps.mliap.mliap_unified_abc import MLIAPUnified
except ImportError:

    class MLIAPUnified:
        def __init__(self):
            pass

class CURATORLammpsConfig:
    """Configuration settings for CURATOR-LAMMPS integration."""

    def __init__(self):
        self.debug_time = self._get_env_bool("CURATOR_TIME", False)
        self.debug_profile = self._get_env_bool("CURATOR_PROFILE", False)
        self.debug_dump_dir = os.environ.get("CURATOR_MLIAP_DUMP_DIR", "").strip()
        self.profile_start_step = int(os.environ.get("CURATOR_PROFILE_START", "5"))
        self.profile_end_step = int(os.environ.get("CURATOR_PROFILE_END", "10"))
        self.allow_cpu = self._get_env_bool("CURATOR_ALLOW_CPU", False)
        self.force_cpu = self._get_env_bool("CURATOR_FORCE_CPU", False)

    @staticmethod
    def _get_env_bool(var_name: str, default: bool) -> bool:
        return os.environ.get(var_name, str(default)).lower() in (
            "true",
            "1",
            "t",
            "yes",
        )

@contextmanager
def timer(name: str, enabled: bool = True):
    """Context manager for timing code blocks."""
    if not enabled:
        yield
        return

    start = time.perf_counter()
    try:
        yield
    finally:
        elapsed = time.perf_counter() - start
        logging.info(f"Timer - {name}: {elapsed*1000:.3f} ms")

class _SynchronousExchange:
    """Fence halo callbacks on older device bridges with no stream metadata."""

    def __init__(self, data, device):
        self.data = data
        self.device = device

    def __getattr__(self, name):
        return getattr(self.data, name)

    def _exchange(self, method, *args):
        torch.cuda.synchronize(self.device)
        try:
            method(*args)
        finally:
            torch.cuda.synchronize(self.device)

    def forward_exchange(self, *args):
        self._exchange(self.data.forward_exchange, *args)

    def reverse_exchange(self, *args):
        self._exchange(self.data.reverse_exchange, *args)


class LAMMPS_MLIAP(MLIAPUnified):
    """CURATOR integration for LAMMPS using the MLIAP interface."""
    _runtime_flags = ("_fold_painn", "_fold_local", "_compile_painn", "_message_passing")

    def __init__(
            self,
            model: torch.nn.Module,
            element_types: Optional[List[str]] = None,
            head: Optional[int] = None,
            **kwargs,
        ):
        super().__init__()
        base_model = model
        if not isinstance(model, (NeuralNetworkPotential, EnsembleModel)):
            from curator.model.lit_module import LitNNP

            if isinstance(model, LitNNP):
                base_model = model.model
        from .lammps_package.export import require_conservative_forces

        require_conservative_forces(base_model)
        reference_model = base_model.models[0] if isinstance(base_model, EnsembleModel) else base_model
        self.config = CURATORLammpsConfig()
        self.element_types = element_types or reference_model.representation.species
        self.num_species = len(self.element_types)
        self.rcutfac = 0.5 * float(reference_model.representation.cutoff)
        self.ndescriptors = 1
        self.nparams = 1
        self.head = head
        self.require_uncertainty_bridge = False
        self.dtype = next(
            (param.dtype for param in reference_model.parameters() if param.is_floating_point()),
            torch.float64,
        )
        self.device = torch.device("cpu")
        self.initialized = False
        self.step = 0
        models_to_convert = list(base_model.models) if isinstance(base_model, EnsembleModel) else [base_model]
        for submodel in models_to_convert:
            self._convert_model(submodel)
        if isinstance(base_model, EnsembleModel):
            base_model.refresh_model_outputs()
        self.model = base_model
        self._resolve_ghost_layout()
        (
            self.scalar_uncertainty_output_keys,
            self.per_atom_uncertainty_output_keys,
        ) = collect_uncertainty_outputs(base_model)
        # LAMMPS MLIAP provides integer element types (0..N-1 or 1..N) rather than atomic numbers.
        # Keep a type -> atomic-number table from pair_coeff element order.
        self._elem_type_to_z = torch.tensor(
            [atomic_numbers[s] for s in self.element_types], dtype=torch.int64
        )

    def _resolve_ghost_layout(self):
        """Resolve old checkpoints and frozen external registrations in this process."""
        members = self.model.models if isinstance(self.model, EnsembleModel) else [self.model]
        reps = [member.representation for member in members]
        modes = {getattr(rep, "requires_neighbor_species", False) for rep in reps}
        self._neighbor_species = all(modes)
        self._mixed_species_modes = len(modes) > 1
        self._message_passing = not any(modes) and all(has_message_passing(rep) for rep in reps)

    def __getstate__(self):
        # Device choice, timing and local debug directories belong to the
        # LAMMPS process. They must not travel with an exported checkpoint.
        state = self.__dict__.copy()
        for key in ("config", "initialized", "step", "device", *self._runtime_flags):
            state.pop(key, None)
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        # Also discard stale settings embedded by older exporters.
        for key in self._runtime_flags:
            self.__dict__.pop(key, None)
        self.config = CURATORLammpsConfig()
        self.device = torch.device("cpu")
        self.initialized = False
        self.step = 0
        self._resolve_ghost_layout()

    @staticmethod
    def _local_rank() -> int:
        for name in (
            "OMPI_COMM_WORLD_LOCAL_RANK",
            "MV2_COMM_WORLD_LOCAL_RANK",
            "SLURM_LOCALID",
            "LOCAL_RANK",
            "PMI_LOCAL_RANK",
        ):
            value = os.environ.get(name)
            if value is not None:
                try:
                    return int(value)
                except ValueError:
                    continue
        return 0

    @staticmethod
    def _is_cuda_array(value) -> bool:
        if isinstance(value, torch.Tensor):
            return value.is_cuda
        return hasattr(value, "__cuda_array_interface__")

    @staticmethod
    def _to_torch(value, dtype=None, device=None):
        if isinstance(value, torch.Tensor):
            tensor = value
        elif hasattr(value, "__dlpack__"):
            tensor = torch.utils.dlpack.from_dlpack(value)
        else:
            tensor = torch.as_tensor(value)

        if dtype is not None and tensor.dtype != dtype:
            tensor = tensor.to(dtype=dtype)
        if device is not None and tensor.device != device:
            tensor = tensor.to(device=device)
        return tensor

    @staticmethod
    def _supports_ghost_exchange(data) -> bool:
        return all(callable(getattr(data, name, None)) for name in ("forward_exchange", "reverse_exchange"))

    def _maybe_dump_debug(self, name: str, payload: Dict, arrays: Optional[Dict[str, np.ndarray]] = None):
        dump_root = getattr(self.config, "debug_dump_dir", "")
        if not dump_root:
            return

        dump_dir = os.path.join(dump_root, f"rank{self._local_rank()}")
        os.makedirs(dump_dir, exist_ok=True)
        stem = os.path.join(dump_dir, f"step{self.step:03d}_{name}")
        with open(stem + ".json", "w") as f:
            json.dump(payload, f, indent=2)
        if arrays:
            np.savez_compressed(stem + ".npz", **arrays)

    def _map_element_types(self, elems) -> torch.Tensor:
        elems = self._to_torch(elems, dtype=torch.int64)
        if elems.numel() == 0:
            return elems

        emin = int(elems.min().item())
        emax = int(elems.max().item())
        mapping = self._elem_type_to_z.to(elems.device)
        if emin >= 0 and emax < self.num_species:
            return mapping[elems]
        if emin >= 1 and emax <= self.num_species:
            return mapping[elems - 1]
        return elems

    @staticmethod
    def _move_kernel_projectors_to_device(model: torch.nn.Module, device: torch.device) -> None:
        for module in model.modules():
            kernels = getattr(module, "kernels", None)
            if not kernels:
                continue
            for kernel in kernels:
                projector = getattr(kernel, "projector", None)
                if isinstance(projector, torch.nn.Module):
                    projector.to(device)
        
    @staticmethod
    def _retarget_rescale_module(module: GlobalRescaleShift):
        for i, head in enumerate(module.heads):
            transforms = (module.scales[i], module.shifts[i], module.atomic_scales[i], module.atomic_shifts[i])
            if head.key == properties.forces:
                head.key = properties.edge_forces
                head.atomwise_key = properties.edge_forces
                for transform in transforms:
                    transform.key = properties.edge_forces
                    transform.data_key = properties.edge_forces
                continue
            if head.key != properties.energy:
                continue
            head.atomwise_key = properties.atomic_energy
            for transform in transforms:
                transform.data_key = properties.atomic_energy
            if hasattr(module.shifts[i], "atomwise_data_key"):
                module.shifts[i].atomwise_data_key = True
            module.atomic_shifts[i].atomwise_data_key = True

    @staticmethod
    def _convert_model(model):
        keep_outputs = [
            key
            for key in getattr(model, "model_outputs", [])
            if key not in {
                properties.energy,
                properties.forces,
                properties.atomic_energy,
                properties.edge_forces,
                properties.stress,
                properties.virial,
            }
        ]
        model.model_outputs = [properties.atomic_energy, properties.edge_forces] + keep_outputs

        # Linear and descriptor potentials already return atomic energies.
        readout = getattr(model.representation, "readout", None)
        readout_modules = []
        if hasattr(readout, "model_outputs") and hasattr(readout, "per_atom_flags"):
            readout_modules = [readout]
        elif hasattr(readout, "domain_modules"):
            readout_modules = [
                module
                for module in readout.domain_modules.values()
                if hasattr(module, "model_outputs") and hasattr(module, "per_atom_flags")
            ]

        for module in readout_modules:
            for i, key in enumerate(module.model_outputs):
                if key == properties.energy:
                    module.per_atom_flags[i] = True
                    module.per_atom_keys[i] = properties.atomic_energy

        # output edge forces
        for m in model.output_modules:
            if isinstance(m, GradientOutput):
                m.compute_edge_forces = True
                m.compute_edge_forces_only = True
                m.model_outputs = [properties.forces, properties.edge_forces]

        for module in model.output_modules.modules():
            if isinstance(module, GlobalRescaleShift):
                LAMMPS_MLIAP._retarget_rescale_module(module)

        model.bind_energy_derivatives()

        # LAMMPS unified interface already provides edge index and edge vectors.
        for m in model.input_modules:
            if isinstance(m, PairwiseDistance):
                m.compute_neighbor_list = False
                m.batch_nl = None
                m.compute_distance_from_R = False
                m.compute_forces = True
        
        model.eval()

    @staticmethod
    def _configure_cuda_memory_fraction(device):
        value = os.environ.get("CURATOR_CUDA_MEMORY_FRACTION")
        if value is None:
            return
        fraction = float(value)
        if not 0 < fraction <= 1:
            raise ValueError("CURATOR_CUDA_MEMORY_FRACTION must be in (0, 1]")
        torch.cuda.set_per_process_memory_fraction(fraction, device=device)

    def _initialize_device(self, data):
        try:
            # A rank without atoms can have a NULL element pointer.
            is_cuda = getattr(data, "is_cuda", None)
            if is_cuda is None:
                is_cuda = bool(data.nlocal) and self._is_cuda_array(data.elems)
        except Exception as exc:
            raise RuntimeError(
                "Failed to inspect MLIAP data backend. "
                "If you are using KOKKOS GPU mode, make sure the Python side can access the returned arrays "
                "(for example by installing cupy or another DLPack-capable bridge)."
            ) from exc

        if is_cuda:
            if self.config.force_cpu or not torch.cuda.is_available():
                raise ValueError(
                    "GPU-backed ML-IAP buffers require CUDA Torch. "
                    "Use a host LAMMPS backend for CPU execution."
                )
            # Kokkos has already selected a device. The MPI local rank may be
            # unrelated to the CUDA ordinal after visibility remapping.
            device_id = torch.cuda.current_device()
            if data.nlocal:
                elems = data.elems
                device_id = elems.device.index if torch.is_tensor(elems) else elems.device.id
            torch.cuda.set_device(device_id)
            device = torch.device("cuda", device_id)
            self._configure_cuda_memory_fraction(device)
        else:
            device = torch.device("cpu")

        self.device = device
        self.model = self.model.to(device)
        self._move_kernel_projectors_to_device(self.model, device)
        self._elem_type_to_z = self._elem_type_to_z.to(device)
        if device.type == "cuda":
            # Model copies must finish before the first Kokkos-stream forward.
            torch.cuda.current_stream(device).synchronize()
        # Preserve the PaiNN opt-out for benchmarking the native self exchange.
        backbone = getattr(self.model, "representation", None)
        self._fold_local = self._message_passing and (
            not isinstance(backbone, Painn)
            or self.config._get_env_bool("CURATOR_PAINN_SINGLE_RANK", True)
        )
        self._compile_painn = self.config._get_env_bool("CURATOR_PAINN_COMPILE", False)
        if self._compile_painn and (
            type(self) is not LAMMPS_MLIAP or type(backbone) is not Painn
            or self.scalar_uncertainty_output_keys or self.per_atom_uncertainty_output_keys
            or any(getattr(module, "kernels", None) for module in self.model.modules())
            or any(isinstance(module, GradientOutput) and getattr(module, "requires_higher_order", True)
                   for module in self.model.modules())
        ):
            raise RuntimeError("PaiNN compilation requires a standalone PaiNN without uncertainty or Hessians.")
        logging.info(f"CURATOR model initialized on device: {device}")
        self.initialized = True

    @contextmanager
    def _execution_stream(self, data):
        """Keep all borrowed reads and writes on the stream that owns the buffers."""
        if self.device.type != "cuda":
            yield False
            return
        pointer = getattr(data, "kokkos_cuda_stream", None)
        if pointer is None:
            # Older wrappers need explicit fences at the input, halo and force
            # boundaries while the tensors backing native pointers are alive.
            torch.cuda.synchronize(self.device)
            yield False
            return
        stream = (torch.cuda.ExternalStream(int(pointer), device=self.device)
                  if pointer else torch.cuda.default_stream(self.device))
        with torch.cuda.stream(stream):
            yield True

    def _single_rank_owners(self, data, nlocal, n_ghost):
        if (not nlocal or not n_ghost or getattr(data, "nprocs", None) != 1
                or getattr(data, "natomneigh", nlocal) != nlocal):
            return None
        # The C++ bridge owns and invalidates this array. Reacquire its view
        # every call since sorting can change owners without changing shapes.
        array = getattr(data, "single_rank_owner_map", None)
        if array is None:
            return None
        owners = self._to_torch(array)
        if (owners.shape != (nlocal + n_ghost,) or owners.dtype not in (torch.int32, torch.int64)
                or owners.device != self.device):
            raise ValueError("Invalid ML-IAP single-rank owner map")
        if owners.device.type == "cpu" and (
            not torch.equal(owners[:nlocal], torch.arange(nlocal))
            or torch.any((owners < 0) | (owners >= nlocal))
        ):
            raise ValueError("ML-IAP single-rank owner map must point to owned atoms")
        return owners

    @staticmethod
    def _map_local_tags(data, pair_j, nlocal):
        """Resolve periodic images by tag on hosts without a native owner map."""
        if getattr(data, "nprocs", 1) != 1:
            raise ValueError("Distributed ML-IAP message passing requires ghost exchange")
        tags = getattr(data, "tags", None)
        if tags is None:
            raise ValueError("ML-IAP periodic ghosts require atom tags, a single-rank owner map or halo exchange")
        tags = torch.as_tensor(tags)
        if tags.dtype not in (torch.int32, torch.int64):
            raise ValueError("ML-IAP atom tags must be integers")
        if tags.ndim != 1 or tags.numel() != getattr(data, "ntotal", tags.numel()):
            raise ValueError("ML-IAP requires one atom tag per local and ghost atom")
        ordered, indices = torch.sort(tags[:nlocal])
        if ordered.numel() != nlocal or torch.any(ordered <= 0) or torch.any(ordered[1:] == ordered[:-1]):
            raise ValueError("ML-IAP requires unique positive owned atom tags")
        neighbors = tags.index_select(0, pair_j)
        slots = torch.searchsorted(ordered, neighbors)
        if torch.any(slots >= nlocal) or not torch.equal(ordered[slots], neighbors):
            raise ValueError("MLIAP batch contains ghost neighbors whose tags are not owned locally")
        return indices[slots]

    def _validate_distributed(self, exchange):
        # Check even on ranks without neighbors or owned atoms. A partial
        # fallback would leave the other ranks waiting in a collective.
        if isinstance(self.model, EnsembleModel) and self.model.compute_uncertainty:
            raise ValueError("ML-IAP ensemble uncertainty requires a single MPI rank")
        if (getattr(self, "head", None) is not None
                or self.scalar_uncertainty_output_keys or self.per_atom_uncertainty_output_keys):
            raise ValueError("ML-IAP selected heads and uncertainty require a single MPI rank")
        if self._neighbor_species:
            return
        if not self._message_passing:
            raise ValueError(
                "Distributed ML-IAP requires a local descriptor or registered message layers. "
                "Use curator.graph.torch.register_message_passing or run on one MPI rank."
            )
        if not exchange:
            raise ValueError("Distributed ML-IAP requires forward_exchange and reverse_exchange on every rank")

    def compute_forces(self, data):
        natoms = int(data.nlocal)
        n_ghost = int(getattr(data, "ntotal", natoms)) - natoms
        if min(natoms, n_ghost, data.npairs) < 0:
            raise ValueError("ML-IAP supplied invalid atom or pair counts")
        ranks = getattr(data, "nprocs", None)
        if ranks is not None and ranks < 1:
            raise ValueError("ML-IAP supplied an invalid MPI rank count")
        distributed = ranks is not None and ranks > 1
        descriptor = self._neighbor_species
        exchange = self._supports_ghost_exchange(data)
        if distributed:
            self._validate_distributed(exchange)
        if n_ghost and exchange and self._mixed_species_modes:
            raise ValueError("ML-IAP ensemble members require incompatible ghost layouts")
        if getattr(self, "require_uncertainty_bridge", False):
            self._check_uncertainty_bridge(data)
        self.step += 1
        self._manage_profiling()

        # Empty ranks must still enter all forward AND reverse MPI exchanges.
        # Isolated atoms on a nonempty rank still have finite onsite energies.
        if not natoms:
            data.energy = 0.
            self._write_uncertainties(data, {}, 0)
            if descriptor or not exchange or ranks == 1:
                return

        if not self.initialized:
            self._initialize_device(data)

        with self._execution_stream(data) as ordered, timer("total_step", enabled=self.config.debug_time):
            # Local descriptors consume ghost species but do not exchange features.
            use_ghost_exchange = descriptor or exchange
            with timer("prepare_batch", enabled=self.config.debug_time):
                owners = None
                # Only an explicit single-rank communicator makes every
                # periodic image local. Older bridges may omit nprocs.
                if ranks == 1 and natoms and not descriptor and (
                    self._fold_local or not exchange or getattr(data, "host_exchange", False)
                ):
                    owners = self._single_rank_owners(data, natoms, n_ghost)
                    if (not n_ghost or owners is not None
                            or (self.device.type == "cpu" and getattr(data, "tags", None) is not None)):
                        use_ghost_exchange = False
                        n_ghost = 0
                batch = self._prepare_batch(data, use_ghost_exchange, owners)
                if self._compile_painn:
                    if ranks != 1 or use_ghost_exchange:
                        raise RuntimeError("PaiNN compilation requires a folded single-rank graph.")
                    backbone = self.model.representation
                    if not hasattr(backbone, "_lammps_blocks"):
                        backbone.compile_lammps_blocks()
                        for module in self.model.modules():
                            if isinstance(module, GradientOutput):
                                module._lammps_release_graph = True

            # MPI_Init may grant only the calling thread permission to use
            # the communicator. Keep CUDA autograd's reverse exchanges there.
            with (timer("model_forward", enabled=self.config.debug_time),
                  torch.autograd.set_multithreading_enabled(False) if distributed and not descriptor else nullcontext()):
                model_data = data
                if exchange and use_ghost_exchange and self.device.type == "cuda" and not ordered:
                    model_data = _SynchronousExchange(data, self.device)
                out = self._forward_model(
                    batch=batch,
                    data=model_data,
                    natoms=natoms,
                    n_ghost=n_ghost,
                    use_ghost_exchange=use_ghost_exchange,
                )
                if not natoms:
                    return
                atom_energies, pair_forces = out['atomic_energy'], out['edge_forces']

                if getattr(self.config, "debug_dump_dir", ""):
                    self._maybe_dump_debug(
                        "outputs",
                        {
                            "use_ghost_exchange": bool(use_ghost_exchange),
                            "atomic_energy_shape": list(atom_energies.shape),
                            "edge_forces_shape": list(pair_forces.shape),
                            "local_energy_sum": float(torch.sum(atom_energies[:natoms]).item()),
                            "scalar_uncertainty_keys": list(self.scalar_uncertainty_output_keys),
                            "per_atom_uncertainty_keys": list(self.per_atom_uncertainty_output_keys),
                        },
                        arrays={
                            "atomic_energy": atom_energies.detach().cpu().numpy(),
                            "edge_forces": pair_forces.detach().cpu().numpy(),
                        },
                    )

            with timer("update_lammps", enabled=self.config.debug_time):
                self._write_core_outputs(data, out, natoms, stream_ordered=ordered)
                self._write_uncertainties(data, out, natoms)

    def _call_model(self, model, batch, data, natoms: int, n_ghost: int, use_ghost_exchange: bool):
        if use_ghost_exchange:
            return model.forward_with_lammps(
                batch,
                lammps_data=data,
                n_local=natoms,
                n_ghost=n_ghost,
            )
        return model(batch)

    def _forward_model(self, batch, data, natoms: int, n_ghost: int, use_ghost_exchange: bool):
        if not natoms and isinstance(self.model, EnsembleModel):
            # Every member must still exchange messages. Aggregating a variance
            # on an empty partition has no physical meaning or output slot.
            for member in self.model.models:
                self._call_model(member, batch, data, natoms, n_ghost, use_ghost_exchange)
            return {}
        if (use_ghost_exchange and n_ghost and isinstance(self.model, EnsembleModel)
                and self.model.compute_uncertainty):
            edges = batch[properties.edge_idx]
            # Only the uncertainty reduction needs the owner of each ghost.
            # Keep the native graph for descriptor species, halos and writeback.
            force_edges = self._ensemble_force_edges(data, edges, natoms, n_ghost)
            return self.model.forward_with_lammps(
                batch, lammps_data=data, n_local=natoms, n_ghost=n_ghost,
                force_edge_index=force_edges,
            )
        return self._call_model(self.model, batch, data, natoms, n_ghost, use_ghost_exchange)

    def _ensemble_force_edges(self, data, edges, natoms, n_ghost):
        if not edges.numel():
            return edges
        owners = self._single_rank_owners(data, natoms, n_ghost)
        if owners is not None:
            mapped_j = owners.index_select(0, edges[:, 1]).long()
        elif not bool((edges[:, 1] >= natoms).any()):
            return edges
        elif self.device.type == "cpu" and getattr(data, "tags", None) is not None:
            mapped_j = self._map_local_tags(data, edges[:, 1], natoms)
        else:
            raise ValueError("ML-IAP ensemble force uncertainty requires a valid ghost owner map")
        return torch.stack((edges[:, 0], mapped_j), dim=1)

    @staticmethod
    def _to_scalar_uncertainty(value) -> Optional[float]:
        if torch.is_tensor(value):
            if value.numel() != 1:
                return None
            return float(value.detach().reshape(-1)[0].item())
        if isinstance(value, (float, int)):
            return float(value)
        return None

    def _prepare_batch(self, data, use_ghost_exchange: bool, owners=None):
        """Prepare the input batch for the CURATOR model."""
        nlocal = int(data.nlocal)
        count = nlocal
        if getattr(self, "_neighbor_species", False):
            count = int(getattr(data, "ntotal", nlocal))
            if count < nlocal or (count and (data.elems is None or len(data.elems) < count)):
                raise ValueError("ML-IAP descriptor needs species for local and ghost atoms")
        if count:
            if getattr(data, "zero_based_types", False):
                types = self._to_torch(data.elems[:count], device=self.device)
                elems = self._elem_type_to_z.index_select(0, types)
            else:
                elems = self._map_element_types(data.elems[:count]).to(self.device)
        else:
            elems = torch.empty(0, dtype=torch.long, device=self.device)

        # Native list storage may be NULL or left over from a previous step.
        if data.npairs:
            pair_i = self._to_torch(data.pair_i, dtype=torch.long, device=self.device)
            pair_j = self._to_torch(data.pair_j, dtype=torch.long, device=self.device)
            edge_diff = self._to_torch(data.rij, dtype=self.dtype, device=self.device)
            if (pair_i.shape != (data.npairs,) or pair_j.shape != (data.npairs,)
                    or edge_diff.shape != (data.npairs, 3)):
                raise ValueError("ML-IAP pair arrays disagree with npairs")
            mapped_j = pair_j
            if owners is not None:
                mapped_j = owners.index_select(0, pair_j).long()
            elif not use_ghost_exchange and (
                getattr(data, "ntotal", nlocal) != nlocal
                or (not hasattr(data, "ntotal") and hasattr(data, "tags"))
            ):
                mapped_j = self._map_local_tags(data, pair_j, nlocal)
            edge_index = torch.stack([pair_i, mapped_j], dim=1)
        else:
            edge_index = torch.empty((0, 2), dtype=torch.long, device=self.device)
            pair_i, pair_j = edge_index.unbind(1)
            edge_diff = torch.empty((0, 3), dtype=self.dtype, device=self.device)

        if getattr(self.config, "debug_dump_dir", ""):
            arrays = {
                "raw_pair_i": pair_i.cpu().numpy(),
                "raw_pair_j": pair_j.cpu().numpy(),
                "raw_elems": self._to_torch(data.elems).cpu().numpy() if count else np.empty(0, dtype=int),
                "edge_index": edge_index.detach().cpu().numpy(),
                "edge_diff": edge_diff.detach().cpu().numpy(),
                "atomic_numbers": elems.detach().cpu().numpy(),
            }
            if count and getattr(data, "tags", None) is not None:
                arrays["raw_tags"] = self._to_torch(data.tags, dtype=torch.int64).cpu().numpy()

            self._maybe_dump_debug(
                "batch",
                {
                    "use_ghost_exchange": bool(use_ghost_exchange),
                    "device": str(self.device),
                    "nlocal": int(nlocal),
                    "ntotal": int(getattr(data, "ntotal", nlocal)),
                    "npairs": int(data.npairs),
                    "edge_i_min": int(edge_index[:, 0].min().item()) if edge_index.numel() else 0,
                    "edge_i_max": int(edge_index[:, 0].max().item()) if edge_index.numel() else 0,
                    "edge_j_min": int(edge_index[:, 1].min().item()) if edge_index.numel() else 0,
                    "edge_j_max": int(edge_index[:, 1].max().item()) if edge_index.numel() else 0,
                    "edge_i_ge_nlocal": int((edge_index[:, 0] >= nlocal).sum().item()) if edge_index.numel() else 0,
                    "edge_j_ge_nlocal": int((edge_index[:, 1] >= nlocal).sum().item()) if edge_index.numel() else 0,
                    "has_tags": "raw_tags" in arrays,
                },
                arrays=arrays,
            )

        batch = {
            properties.n_atoms: torch.full((1,), nlocal, dtype=torch.long, device=self.device),
            properties.n_pairs: torch.full((1,), data.npairs, dtype=torch.long, device=self.device),
            properties.edge_idx: edge_index,
            properties.edge_diff: edge_diff,
            properties.Z: elems,
        }
        if getattr(self, "head", None) is not None:
            batch[properties.domain] = torch.tensor([self.head], dtype=torch.long, device=self.device)
            batch[properties.domain_atom] = batch[properties.domain].expand(nlocal)
        return batch

    def _write_core_outputs(self, data, output, natoms, *, stream_ordered=False):
        """Write energies in ilist order and force derivatives in original pair order."""
        energies = output[properties.atomic_energy].detach().flatten()
        forces = output[properties.edge_forces].detach()
        if forces.shape != (data.npairs, 3):
            raise ValueError("ML-IAP needs edge_forces of shape (npairs, 3)")
        if energies.numel() < natoms:
            raise ValueError("ML-IAP needs atomic_energy for every local atom")
        energies = energies[:natoms]
        # LAMMPS force.h uses independent ENERGY_GLOBAL and ENERGY_ATOM bits.
        # Older adapters do not expose eflag and expect both outputs.
        eflag = int(getattr(data, "eflag", 3))
        nlist = int(getattr(data, "nlistatoms", natoms))
        if nlist and (eflag & 2):
            indices = getattr(data, "iatoms", None)
            values = energies
            if indices is not None:
                index = self._to_torch(indices[:nlist], dtype=torch.long, device=energies.device)
                values = energies.index_select(0, index)
            if values.shape != (nlist,):
                raise ValueError("ML-IAP iatoms and nlistatoms disagree")
            target = getattr(data, "eatoms", None)
            if target is None:
                # The host wrapper exposes a write-only setter.
                data.eatoms = values.cpu().double().numpy()
            else:
                # Kokkos returns a borrowed view from a read-only property.
                dest = self._to_torch(target)
                if dest.shape != values.shape:
                    raise ValueError("ML-IAP eatoms and nlistatoms disagree")
                dest.copy_(values)

        if eflag & 1:
            # Avoid an unnecessary device synchronization on force-only steps.
            # Sum in the same precision as LAMMPS' per-atom values.
            data.energy = energies.sum(dtype=torch.float64).item()
        if not data.npairs:
            return  # Pre-existing ML-IAP wrappers may dereference fij[0] unconditionally.
        if not forces.is_cuda:
            data.update_pair_forces(forces.double().contiguous().numpy())
            return
        # New Kokkos bridges widen FP32 inside the force/virial scatter.
        # Keep the double-buffer ABI for older installations and FP64 models.
        update = getattr(data, "update_pair_forces_float32", None) if forces.dtype == torch.float32 else None
        if update is None:
            update = data.update_pair_forces
            forces = forces.double()
        forces = forces.contiguous()
        if stream_ordered:
            update(forces)
        else:
            torch.cuda.synchronize(forces.device)
            try:
                update(forces)
            finally:
                torch.cuda.synchronize(forces.device)

    def _check_uncertainty_bridge(self, data):
        required = []
        if self.scalar_uncertainty_output_keys:
            required.extend(("clear_uncertainties", "set_uncertainty"))
        if self.per_atom_uncertainty_output_keys:
            required.extend(("clear_uncertainty_arrays", "set_uncertainty_array"))
        missing = [name for name in required if not callable(getattr(data, name, None))]
        if missing:
            raise RuntimeError(
                "This model requires ML-IAP uncertainty support. "
                f"Missing runtime methods: {', '.join(missing)}"
            )

    def _write_uncertainties(self, data, output, natoms):
        if hasattr(data, "clear_uncertainties"):
            data.clear_uncertainties()
            for key in self.scalar_uncertainty_output_keys:
                if key not in output:
                    continue
                value = self._to_scalar_uncertainty(output[key])
                if value is not None:
                    data.set_uncertainty(key, value)
        if hasattr(data, "clear_uncertainty_arrays"):
            data.clear_uncertainty_arrays()
            for key in self.per_atom_uncertainty_output_keys:
                if key not in output:
                    continue
                value = output[key]
                if not torch.is_tensor(value):
                    continue
                data.set_uncertainty_array(
                    key,
                    value[:natoms].detach().cpu().double().numpy(),
                )

    def _manage_profiling(self):
        if not self.config.debug_profile:
            return

        if self.step == self.config.profile_start_step:
            logging.info(f"Starting CUDA profiler at step {self.step}")
            torch.cuda.profiler.start()

        if self.step == self.config.profile_end_step:
            logging.info(f"Stopping CUDA profiler at step {self.step}")
            torch.cuda.profiler.stop()
            logging.info("Profiling complete. Exiting.")
            sys.exit()

    def compute_descriptors(self, data):
        pass

    def compute_gradients(self, data):
        pass
