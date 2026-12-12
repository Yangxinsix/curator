"""ML-IAP control for the edge kernels measured in descriptor_runtime.

This adapter intentionally preserves Python graph preparation, validation and
ML-IAP write-back. Use only with a local copy of these scripts on PYTHONPATH.
It is a single-device benchmark, excluded from the production exporter.
"""
from copy import deepcopy

from ase.data import atomic_numbers
import torch

from curator.data import properties as p
from curator.model import MTP
from curator.model.descriptor.cdesc import energy_transform
from curator.model.descriptor.native import build_csr, restore_edge_order
from curator.simulate.lammps_mliap_interface import LAMMPS_MLIAP
from curator.utils import require_full_neighbor_list
from .descriptor_runtime import Frame, bind_edge_kernel


class DescriptorMLIAP(LAMMPS_MLIAP):
    def __init__(self, model, species):
        source = deepcopy(model).cpu().eval()
        require_full_neighbor_list(source)
        self.scale, self.offsets = energy_transform(source)
        rep = source.representation
        if sorted(rep.species) != sorted(species):
            raise ValueError("Species must list each trained element once")
        super().__init__(source, list(species))
        self.rcutfac = .5 * max(rep.cutoff, getattr(rep, "angular_cutoff", rep.cutoff))
        self.z_to_index = torch.zeros(119, dtype=torch.long)
        for i, element in enumerate(rep.species):
            self.z_to_index[atomic_numbers[element]] = i
        self._rows = None

    def _initialize_device(self, data):
        super()._initialize_device(data)
        if self.device.type != "cuda" or data.nprocs != 1:
            raise ValueError("This ML-IAP benchmark requires a single Kokkos CUDA rank")

    @torch.no_grad()
    def _forward_model(self, batch, data, natoms, n_ghost, use_ghost_exchange):
        rep = self.model.representation
        edge, diff = batch[p.edge_idx], batch[p.edge_diff]
        if self._rows is None:
            self.z_to_index = self.z_to_index.to(diff.device)
            self.scale = self.scale.to(diff.device)
            self.offsets = self.offsets.to(diff.device)
        types = self.z_to_index[batch[p.Z]]
        ptr, centers, neighbors, order = build_csr(edge, natoms, len(types))
        if order is not None:
            diff = diff.index_select(0, order)
        if not isinstance(rep, MTP):
            ptr, centers, neighbors = ptr.int(), centers.int(), neighbors.int()
        if self._rows != natoms:
            self._kernel = bind_edge_kernel(rep, natoms, edge, diff, types)
            self._rows = natoms
        frame = Frame(ptr, centers, neighbors, diff.contiguous())
        energy, grad = self._kernel(frame, types)
        return {
            p.atomic_energy: energy * self.scale + self.offsets[types[:natoms]],
            p.edge_forces: restore_edge_order(grad, order) * self.scale,
        }
