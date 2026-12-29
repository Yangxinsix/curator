from abc import abstractmethod
import math
import torch
from torch import nn
import numpy as np
from typing import Dict, Tuple, Union, Literal, Optional
from . import properties
from ._batched_cell_list import CellListOverflow, Search, VerletList, directed_edges
from ._transform import Transform, _directed_edge_masks
import sys, warnings
from ase import Atoms
from ase.cell import Cell
try:
    import asap3
except ModuleNotFoundError:
    warnings.warn("Failed to import asap3 module for fast neighborlist")

try:
    from matscipy.neighbours import neighbour_list
except ModuleNotFoundError:
    warnings.warn("Failed to import matscipy module for fast neighborlist")

try:
    from curator.native import neighbor_pairs as native_neighbor_pairs
except ImportError:
    native_neighbor_pairs = None
    warnings.warn("Failed to import curator native neighborlist module")

class NeighborListTransform(Transform):
    """
    Base classs for calculating neighbor list
    """
    def __init__(
        self,
        cutoff: float,
        requires_grad: bool = False,
        return_distance: bool = False,
        max_neighbors: Optional[int] = None,
        symmetrize_edges: bool = False,
    ) -> None:
        super().__init__()
        self.cutoff = cutoff
        self.requires_grad = requires_grad
        self.return_distance = return_distance
        self.return_cell_displacements = False
        self.max_neighbors = None if max_neighbors is None else int(max_neighbors)
        self.symmetrize_edges = bool(symmetrize_edges)
        if self.max_neighbors is not None and self.max_neighbors <= 0:
            raise ValueError("max_neighbors must be positive when provided.")

    def __setstate__(self, state):
        super().__setstate__(state)
        if not hasattr(self, "max_neighbors"):
            self.max_neighbors = None
        if not hasattr(self, "symmetrize_edges"):
            self.symmetrize_edges = False
        if not hasattr(self, "return_cell_displacements"):
            self.return_cell_displacements = False

    def _limit_neighbors(self, edge_info: properties.Type) -> properties.Type:
        if self.max_neighbors is None:
            return edge_info
        edge_idx = edge_info[properties.edge_idx]
        num_edges = edge_idx.shape[0]
        if num_edges == 0:
            return edge_info

        distance = edge_info.get(properties.edge_dist)
        if distance is None:
            distance = torch.linalg.vector_norm(edge_info[properties.edge_diff], dim=-1)
        by_distance = torch.argsort(distance, stable=True)
        by_center = torch.argsort(edge_idx[by_distance, 0], stable=True)
        order = by_distance[by_center]
        centers = edge_idx[order, 0]
        positions = torch.arange(num_edges, device=edge_idx.device)
        starts = torch.where(
            torch.cat((torch.ones(1, dtype=torch.bool, device=edge_idx.device), centers[1:] != centers[:-1])),
            positions,
            torch.zeros_like(positions),
        )
        starts = torch.cummax(starts, dim=0).values
        keep = order[(positions - starts) < self.max_neighbors]

        return {
            key: value[keep] if value.dim() and value.shape[0] == num_edges else value
            for key, value in edge_info.items()
        }
    
    @staticmethod
    def _symmetrize_edges(
        edge_info: properties.Type, cell: Optional[torch.Tensor] = None,
    ) -> properties.Type:
        """Pair the union of selected neighbors, including periodic self images.

        A neighbor cap applies *before* completion. Keep a lone selected edge
        regardless of atom numbering and regenerate exact reverse geometry.
        Integer shifts also work for singular, partially periodic cells.
        """
        pairs = edge_info[properties.edge_idx]
        images = edge_info.get(properties.cell_shift)
        if images is None:
            images = edge_info.get(properties.cell_displacements, edge_info[properties.edge_diff])
        unique, missing = _directed_edge_masks(pairs, images, torch.zeros_like(pairs[:, 0]))
        x, y, z = images.unbind(1)
        negative = (x < 0) | ((x == 0) & ((y < 0) | ((y == 0) & (z < 0))))
        canonical = (pairs[:, 0] > pairs[:, 1]) | ((pairs[:, 0] == pairs[:, 1]) & negative)
        keep = (unique & canonical) | missing
        output: properties.Type = {}
        for key, value in edge_info.items():
            if not value.dim() or value.shape[0] != pairs.shape[0]:
                output[key] = value
                continue
            half = value[keep]
            if key == properties.edge_idx:
                reverse = half.flip(1)
            elif key in (properties.edge_diff, properties.cell_shift, properties.cell_displacements):
                reverse = -half
            else:
                reverse = half
            output[key] = torch.cat((half, reverse))
        return output

    def forward(self, data: properties.Type) -> properties.Type:
        pbc = data.get(properties.pbc)
        if properties.cell in data and data[properties.positions].numel() and (pbc is None or bool(pbc.any())):
            edge_info = self._build_neighbor_list_with_pbc(data[properties.positions], data[properties.cell], pbc)
        else:
            edge_info = self._simple_neighbor_list(data[properties.positions])
        edge_info = self._limit_neighbors(edge_info)
        if self.symmetrize_edges:
            edge_info = self._symmetrize_edges(edge_info)
        data.update(edge_info)
        edges = data[properties.edge_idx]
        data[properties.n_pairs] = edges.new_full((1,), edges.shape[0])
        
        if self.requires_grad:
            data[properties.edge_diff].requires_grad_()
        if self.return_distance and (self.requires_grad or properties.edge_dist not in edge_info):
            data[properties.edge_dist] = torch.linalg.norm(data[properties.edge_diff], dim=1)
        if self.return_cell_displacements and properties.cell_displacements not in edge_info:
            data[properties.cell_displacements] = torch.zeros_like(edge_info[properties.edge_diff])
        return data
    
    @abstractmethod
    def _build_neighbor_list(self, pos: torch.Tensor, cell: torch.Tensor) -> properties.Type:
        raise NotImplementedError

    def _build_neighbor_list_with_pbc(
        self, pos: torch.Tensor, cell: torch.Tensor, pbc: Optional[torch.Tensor]
    ) -> properties.Type:
        return self._build_neighbor_list(pos, cell)
    
    def _simple_neighbor_list(
        self,
        pos: torch.Tensor,
    ) -> properties.Type:
        dist_mat = torch.cdist(pos, pos)
        mask = dist_mat < self.cutoff
        mask.fill_diagonal_(False)
        pairs = torch.argwhere(mask)
        n_diff = pos[pairs[:, 1]] - pos[pairs[:, 0]]
        outputs = {
            properties.edge_idx: pairs,
            properties.edge_diff: n_diff,
            "_cell_shift": torch.zeros_like(n_diff, dtype=torch.long),
        }
        return outputs


def wrap_positions(positions: torch.Tensor, cell: torch.Tensor, eps: float=1e-7) -> torch.Tensor:
    """Wrap positions into the unit cell."""
    scaled_pos = positions @ torch.linalg.inv(cell) + eps
    scaled_pos %= 1.0
    scaled_pos -= eps
    return scaled_pos @ cell


def _complete_partial_cell(cell: torch.Tensor, pbc: Optional[torch.Tensor]):
    if pbc is None or bool(pbc.all()):
        return cell
    lattice = cell.detach().cpu().numpy().copy()
    lattice[~pbc.reshape(3).detach().cpu().numpy().astype(bool)] = 0.0
    return Cell(lattice).complete()


class TorchNeighborList(NeighborListTransform):
    """Neighbor list implemented via PyTorch. The correctness is verified by comparing results to ASE and asap3.
    This class enables the direct calculation of gradients dE/dR.
    
    The speed of this neighbor list algorithm is faster than ase while being about 2 times slower than asap3 if use a sing CPU.
    If use a GPU, it is usually slightly faster than asap3.
    
    Note that current GNN implementations used a lot `atomicAdd` operations, which can result in non-deterministic behavior in the model.
    Model predictions (forces) will be erroneous if using a neighbor list algorithm that different with model training.
    """
    def __init__(
        self,
        *args,
        wrap_atoms: bool=True,
        return_cell_displacements: bool=False,
        **kwargs,
    ) -> None:
        super().__init__(*args, **kwargs)
        disp_mat = torch.cartesian_prod(
            torch.arange(-1, 2),
            torch.arange(-1, 2),
            torch.arange(-1, 2),
        )
        self.wrap_atoms = wrap_atoms
        self.return_cell_displacements = return_cell_displacements
        self.register_buffer('disp_mat', disp_mat, persistent=False)
    
    def _build_neighbor_list(
        self, positions: torch.Tensor, cell: torch.Tensor, pbc: Optional[torch.Tensor] = None
    ) -> properties.Type:
        if self.requires_grad:
            positions.requires_grad_()
        axes = torch.ones(3, dtype=torch.bool, device=cell.device)
        if pbc is not None:
            axes = pbc.to(device=cell.device, dtype=torch.bool).reshape(3)
        # A partial cell only needs its periodic vectors to span the lattice.
        if bool(axes.all()):
            reciprocal = torch.linalg.inv(cell.detach())
        else:
            periodic_cell = torch.where(axes.unsqueeze(1), cell.detach(), torch.zeros_like(cell))
            reciprocal = torch.linalg.pinv(periodic_cell)
        images = torch.zeros_like(positions)
        if self.wrap_atoms:
            images = torch.floor(positions.detach() @ reciprocal + 1e-7)
            images = torch.where(axes, images, torch.zeros_like(images))
        wrapped_pos = positions - images @ cell
        padding = torch.ceil(self.cutoff * torch.linalg.vector_norm(reciprocal, dim=0)).long()
        padding = torch.where(axes, padding, torch.zeros_like(padding))
        padding_a, padding_b, padding_c = padding.unbind()

        padding_mat = torch.cartesian_prod(
            torch.arange(-padding_a, padding_a+1, device=padding_a.device),
            torch.arange(-padding_b, padding_b+1, device=padding_a.device),
            torch.arange(-padding_c, padding_c+1, device=padding_a.device),
        ).to(cell.dtype)
        padding_size = (2 * padding_a + 1) * (2 * padding_b + 1) * (2 * padding_c + 1)

        # padding, calculating cell numbers and shapes
        padded_pos = (wrapped_pos.unsqueeze(1) + padding_mat @ cell).view(-1, 3)
        padded_cpos = torch.floor(padded_pos / self.cutoff).long()
        corner = torch.min(padded_cpos, dim=0)[0]                 # the cell at the corner
        padded_cpos -= corner
        c_pos_shap = torch.max(padded_cpos, dim=0)[0] + 1         # c_pos starts from 0
        num_cells = int(torch.prod(c_pos_shap).item())
        count_vec = torch.ones_like(c_pos_shap)
        count_vec[0] = c_pos_shap[1] * c_pos_shap[2]
        count_vec[1] = c_pos_shap[2]
    
        padded_cind = torch.sum(padded_cpos * count_vec, dim=1)
        padded_gind = torch.arange(padded_cind.shape[0], device=count_vec.device) + 1                                 # global index of padded atoms, starts from 1
        padded_rind = torch.arange(positions.shape[0], device=count_vec.device).repeat_interleave(padding_size)                  # local index of padded atoms in the unit cell

        # atom cell position and index
        atom_cpos = torch.floor(wrapped_pos / self.cutoff).long() - corner
        atom_cind = torch.sum(atom_cpos * count_vec, dim=1)

        # atom neighbors' cell position and index
        atom_cnpos = atom_cpos.unsqueeze(1) + self.disp_mat
        atom_cnind = torch.sum(atom_cnpos * count_vec, dim=-1)
        valid_cell = ((atom_cnpos >= 0) & (atom_cnpos < c_pos_shap)).all(dim=-1)
        atom_cnind = torch.where(valid_cell, atom_cnind, torch.zeros_like(atom_cnind))
        
        # construct a C x N matrix to store the cell atom list, this is the most expensive part.
        padded_cind_sorted, padded_cind_args = torch.sort(padded_cind, stable=True)
        cell_ind, indices, cell_atom_num = torch.unique_consecutive(padded_cind_sorted, return_inverse=True, return_counts=True)
        max_cell_anum = int(cell_atom_num.max().item())
        global_cell_ind = torch.zeros(
            (num_cells, max_cell_anum, 2),
            dtype=c_pos_shap.dtype, 
            device=c_pos_shap.device,
        )
        cell_aind = torch.nonzero(torch.arange(max_cell_anum, device=count_vec.device).repeat(cell_atom_num.shape[0], 1) < cell_atom_num.unsqueeze(-1))[:, 1]
        global_cell_ind[padded_cind_sorted, cell_aind, 0] = padded_gind[padded_cind_args]
        global_cell_ind[padded_cind_sorted, cell_aind, 1] = padded_rind[padded_cind_args]

        # masking
        atom_nind = global_cell_ind[atom_cnind]
        pair_i, neigh, j = torch.where((atom_nind[:, :, :, 0] != 0) & valid_cell.unsqueeze(-1))
        pair_j = atom_nind[pair_i, neigh, j, 1]
        pair_j_padded = atom_nind[pair_i, neigh, j, 0] - 1          # remember global index of padded atoms starts from 1
        pair_diff = padded_pos[pair_j_padded] - wrapped_pos[pair_i]
        if self.requires_grad:
            pair_diff.requires_grad_()
        pair_dist = torch.norm(pair_diff, dim = 1)
        mask = torch.logical_and(pair_dist < self.cutoff, pair_dist > 0.01)   # 0.01 for numerical stability
        pairs = torch.hstack((pair_i.unsqueeze(-1), pair_j.unsqueeze(-1)))
        
        outputs = {
            properties.edge_idx: pairs[mask],
            properties.edge_diff: pair_diff[mask],
        }
        if self.return_distance:
            outputs[properties.edge_dist] = pair_dist[mask]

        # Translate the search images back to the original positions.
        offsets = padding_mat[pair_j_padded[mask] % padding_size].long()
        offsets = offsets + images[pair_i[mask]].long() - images[pair_j[mask]].long()
        outputs["_cell_shift"] = offsets
        if self.return_cell_displacements:
            outputs[properties.cell_displacements] = offsets.to(cell.dtype) @ cell

        return outputs

    def _build_neighbor_list_with_pbc(
        self, pos: torch.Tensor, cell: torch.Tensor, pbc: Optional[torch.Tensor]
    ) -> properties.Type:
        return self._build_neighbor_list(pos, cell, pbc)

class NativeNeighborList(NeighborListTransform):
    """Neighbor list backed by CURATOR's native C++ cell-list kernel.

    ``num_threads=0`` uses a bounded automatic policy. Positive values set an
    upper bound on worker threads, which may be reduced for small workloads.
    The kernel wraps periodic search coordinates internally and reports shifts
    relative to the original positions. ``wrap_atoms`` is kept for compatibility.
    """
    def __init__(
        self,
        *args,
        wrap_atoms: bool=True,
        return_cell_displacements: bool=False,
        num_threads: int=0,
        **kwargs,
    ) -> None:
        super().__init__(*args, **kwargs)
        if native_neighbor_pairs is None:
            raise ModuleNotFoundError("This neighbor list implementation needs curator.native._neighbors module!")
        self.wrap_atoms = wrap_atoms
        self.return_cell_displacements = return_cell_displacements
        self.num_threads = int(num_threads)
        if self.num_threads < 0:
            raise ValueError("num_threads must be non-negative")

    def _simple_neighbor_list(
        self,
        pos: torch.Tensor,
    ) -> properties.Type:
        return self._build_native_neighbor_list(pos, cell=None)

    def _build_neighbor_list(
        self,
        pos: torch.Tensor,
        cell: torch.Tensor,
        pbc: Optional[torch.Tensor] = None,
    ) -> properties.Type:
        return self._build_native_neighbor_list(pos, cell=cell, pbc=pbc)

    def _build_neighbor_list_with_pbc(
        self, pos: torch.Tensor, cell: torch.Tensor, pbc: Optional[torch.Tensor]
    ) -> properties.Type:
        return self._build_neighbor_list(pos, cell, pbc)

    def _build_native_neighbor_list(
        self,
        pos: torch.Tensor,
        cell: Union[torch.Tensor, None],
        pbc: Optional[torch.Tensor] = None,
    ) -> properties.Type:
        search_pos_np = pos.detach().to(device="cpu", dtype=torch.float64).numpy()
        cell_np = None if cell is None else cell.detach().to(device="cpu", dtype=torch.float64).numpy()
        periodic = pbc.reshape(3).tolist() if pbc is not None else [True, True, True]
        result = native_neighbor_pairs(
            search_pos_np,
            self.cutoff,
            cell=cell_np,
            pbc=None if cell is None else periodic,
            num_threads=self.num_threads,
        )
        return self._native_pairs_to_curator_edges(result, pos, cell)

    def _native_pairs_to_curator_edges(
        self,
        result,
        pos: torch.Tensor,
        cell: Union[torch.Tensor, None],
    ) -> properties.Type:
        device = pos.device
        dtype = pos.dtype
        count = result.count
        if count == 0:
            outputs = {
                properties.edge_idx: torch.empty((0, 2), dtype=torch.long, device=device),
                properties.edge_diff: torch.empty((0, 3), dtype=dtype, device=device),
                "_cell_shift": torch.empty((0, 3), dtype=torch.long, device=device),
            }
            if self.return_distance:
                outputs[properties.edge_dist] = torch.empty((0,), dtype=dtype, device=device)
            if self.return_cell_displacements:
                outputs[properties.cell_displacements] = torch.empty((0, 3), dtype=dtype, device=device)
            return outputs

        pair_i = torch.as_tensor(result.i, dtype=torch.long, device=device)
        pair_j = torch.as_tensor(result.j, dtype=torch.long, device=device)
        edge_idx = torch.cat(
            (
                torch.stack((pair_i, pair_j), dim=1),
                torch.stack((pair_j, pair_i), dim=1),
            ),
            dim=0,
        )

        offsets = torch.as_tensor(result.offsets, dtype=torch.long, device=device)
        if cell is None:
            shifts = torch.zeros((count, 3), dtype=dtype, device=device)
            forward_diff = pos[pair_j] - pos[pair_i]
        else:
            # Large input translations can cancel in the difference. Match
            # the search precision before casting the resulting vectors.
            shifts = offsets.double() @ cell.to(device=device, dtype=torch.float64)
            forward_diff = (
                pos[pair_j].to(torch.float64) - pos[pair_i].to(torch.float64) + shifts
            ).to(dtype)
        edge_diff = torch.cat((forward_diff, -forward_diff), dim=0)
        # CPU row assembly is stable, including ties at a neighbor cap.
        if device.type == "cpu":
            from curator.native.neighbors.csr import csr_layout
            _, edge_order = csr_layout(edge_idx[:, 0], len(pos))
        else:
            edge_order = torch.argsort(edge_idx[:, 0], stable=True)
        edge_idx = edge_idx[edge_order]
        edge_diff = edge_diff[edge_order]
        outputs = {
            properties.edge_idx: edge_idx,
            properties.edge_diff: edge_diff,
            "_cell_shift": torch.cat((offsets, -offsets), dim=0)[edge_order],
        }

        if self.return_distance:
            distance = torch.as_tensor(result.distance, dtype=dtype, device=device)
            outputs[properties.edge_dist] = torch.cat((distance, distance), dim=0)[edge_order]

        if self.return_cell_displacements:
            outputs[properties.cell_displacements] = torch.cat((shifts, -shifts), dim=0)[edge_order].to(dtype)

        return outputs

    def __repr__(self):
        symmetric = ", symmetrize_edges=True" if self.symmetrize_edges else ""
        return f"{self.__class__.__name__}(cutoff={self.cutoff}, max_neighbors={self.max_neighbors}{symmetric}, return_distance={self.return_distance}, return_cell_displacements={self.return_cell_displacements}, num_threads={self.num_threads})"
        
class Asap3NeighborList(NeighborListTransform):
    def __init__(
        self,
        *args,
        return_cell_displacements: bool = False,
        **kwargs,
    ) -> None:
        super().__init__(*args, **kwargs)
        if not ("asap3" in sys.modules):
            raise ModuleNotFoundError("This neighbor list implementation needs ASAP3 module!")
        self.nblist = asap3.FullNeighborList(self.cutoff, atoms=None)
        self.return_cell_displacements = return_cell_displacements
    
    def _build_neighbor_list(
        self, 
        pos: torch.Tensor, 
        cell: torch.Tensor, 
        pbc: Optional[torch.Tensor] = None,
    ) -> properties.Type:
        periodic = pbc.reshape(3).tolist() if pbc is not None else True
        atoms = Atoms(positions=pos, pbc=periodic, cell=_complete_partial_cell(cell, pbc))
        self.nblist.check_and_update(atoms)
        pair_i_idx = []
        pair_j_idx = []
        n_diff = []
        if self.return_cell_displacements:
            atom_positions = atoms.get_positions()
            cell_displacements = []
            
            for i in range(len(atoms)):
                indices, diff, _ = self.nblist.get_neighbors(i)
                pair_i_idx += [i] * len(indices)               # local index of pair i
                pair_j_idx.append(indices)   # local index of pair j
                n_diff.append(diff)
                pos_i = atom_positions[i]
                pos_j = atom_positions[indices]
                displacement = diff + pos_i - pos_j
                cell_displacements.append(displacement)
                
            cell_displacements = np.concatenate(cell_displacements)
            cell_displacements = torch.as_tensor(cell_displacements, dtype=pos.dtype)
            
        else:
            for i in range(len(atoms)):
                indices, diff, _ = self.nblist.get_neighbors(i)
                pair_i_idx += [i] * len(indices)               # local index of pair i
                pair_j_idx.append(indices)   # local index of pair j
                n_diff.append(diff)

        pair_j_idx = np.concatenate(pair_j_idx)
        pairs = np.stack((pair_i_idx, pair_j_idx), axis=1)
        n_diff = np.concatenate(n_diff)
        pairs = torch.as_tensor(pairs)
        n_diff = torch.as_tensor(n_diff, dtype=pos.dtype)
        
        outputs = {
            properties.edge_idx: pairs,
            properties.edge_diff: n_diff,
        }
        if self.return_cell_displacements:
            outputs[properties.cell_displacements] = cell_displacements   
        return outputs

    def _build_neighbor_list_with_pbc(
        self, pos: torch.Tensor, cell: torch.Tensor, pbc: Optional[torch.Tensor]
    ) -> properties.Type:
        return self._build_neighbor_list(pos, cell, pbc)
    
    def __repr__(self):
        return f"{self.__class__.__name__}(cutoff={self.cutoff}, return_distance={self.return_distance}, return_cell_displacements={self.return_cell_displacements})"

class MatScipyNeighborList(NeighborListTransform):
    def __init__(
        self,
        *args,
        return_cell_displacements: bool = False,
        **kwargs,  
    ) -> None:
        super().__init__(*args, **kwargs)
        if not ("matscipy" in sys.modules):
            raise ModuleNotFoundError("This neighbor list implementation needs matscipy module!")
        self.return_cell_displacements = return_cell_displacements

    def _build_neighbor_list(
        self, 
        pos: torch.Tensor, 
        cell: torch.Tensor, 
        pbc: Optional[torch.Tensor] = None,
    ) -> properties.Type:
        periodic = pbc.reshape(3).tolist() if pbc is not None else (True, True, True)
        i, j, D, S = neighbour_list(
            quantities="ijDS",
            cell=_complete_partial_cell(cell, pbc),
            positions=pos,
            cutoff=self.cutoff,
            pbc=periodic,
        )
        
        outputs = {
            properties.edge_idx: torch.as_tensor(np.stack((i, j)).T, dtype=torch.long),
            properties.edge_diff: torch.as_tensor(D, dtype=pos.dtype),
            "_cell_shift": torch.as_tensor(S, dtype=torch.long),
        }

        if self.return_cell_displacements:
            outputs[properties.cell_displacements] = torch.as_tensor(S.dot(cell), dtype=pos.dtype)
        return outputs

    def _build_neighbor_list_with_pbc(
        self, pos: torch.Tensor, cell: torch.Tensor, pbc: Optional[torch.Tensor]
    ) -> properties.Type:
        return self._build_neighbor_list(pos, cell, pbc)
    
    def __repr__(self):
        return f"{self.__class__.__name__}(cutoff={self.cutoff}, return_distance={self.return_distance}, return_cell_displacements={self.return_cell_displacements})"
    
def _add_edge_counts(data: properties.Type) -> None:
    """Index center-sorted edges, including isolated atoms and empty graphs."""
    centers = data[properties.edge_idx][:, 0].contiguous()
    nodes = torch.arange(data[properties.positions].shape[0] + 1, device=centers.device)
    ptr = torch.searchsorted(centers, nodes)
    data["_edge_ptr"] = ptr
    sizes = data[properties.n_atoms].reshape(-1).to(centers)
    ends = sizes.cumsum(0)
    data[properties.n_pairs] = ptr[ends] - ptr[ends - sizes]


class BatchedCellList(NeighborListTransform):
    """Opt-in Torch cell list over multiple frames on the input device.

    `max_candidates` bounds each intermediate expansion. `max_edges` is
    checked on the complete directed list before neighbor limiting. Either
    overflow retries via Native, or raises when `strict=True`. Only
    `max_neighbors` changes the physical graph. With `skin > 0`, retain
    candidates to `cutoff + skin` across MD steps until any atom moves more
    than half the skin, an image changes or the cell changes. This is an
    eager transform. Use one instance per independent trajectory.
    """

    def __init__(
        self,
        cutoff: float,
        *,
        requires_grad: bool = False,
        return_distance: bool = False,
        return_cell_displacements: bool = False,
        max_neighbors: Optional[int] = None,
        symmetrize_edges: bool = False,
        max_candidates: int = 2_000_000,
        max_edges: Optional[int] = None,
        strict: bool = False,
        skin: float = 0.,
    ):
        super().__init__(cutoff, requires_grad, return_distance, max_neighbors, symmetrize_edges)
        if not math.isfinite(cutoff) or cutoff <= 0:
            raise ValueError("cutoff must be a positive finite number")
        if max_candidates <= 0 or (max_edges is not None and max_edges < 0):
            raise ValueError("max_candidates must be positive and max_edges nonnegative")
        self.return_cell_displacements = return_cell_displacements
        self.max_edges = max_edges
        self.max_candidates = max_candidates
        self.strict = strict
        self.last_fallback_reason = None
        self.overflow_count = 0
        if not math.isfinite(skin) or skin < 0:
            raise ValueError("skin must be finite and nonnegative")
        self.skin = skin
        self._cache = None
        self.rebuilds = 0
        self.cache_hits = 0

    def clear_cache(self):
        self._cache = None

    def __getstate__(self):
        # Never pack trajectory positions or stale candidate lists in models.
        state = super().__getstate__()
        state["_cache"] = None
        return state

    def _apply(self, fn, *args, **kwargs):
        self.clear_cache()
        return super()._apply(fn, *args, **kwargs)

    def _build_neighbor_list(self, pos: torch.Tensor, cell: torch.Tensor) -> properties.Type:
        return self.forward({properties.positions: pos, properties.cell: cell})

    def _search(self, data: properties.Type) -> properties.Type:
        pos = data[properties.positions]
        counts = data[properties.n_atoms].to(device=pos.device, dtype=torch.long).reshape(-1)
        cell = data.get(properties.cell)
        axes = data.get(properties.pbc)
        if axes is None:
            axes = torch.full((len(counts), 3), cell is not None, device=pos.device, dtype=torch.bool)
        else:
            axes = axes.to(device=pos.device, dtype=torch.bool).reshape(len(counts), 3)
        # Empty slots do not require an invertible placeholder cell.
        axes = axes & (counts > 0)[:, None]
        if cell is None:
            if bool(axes.any()):
                raise ValueError("periodic positions require a cell")
            cell = pos.new_zeros(len(counts), 3, 3)
        else:
            cell = cell.to(pos.device).reshape(len(counts), 3, 3)
        search = Search(pos, counts, cell, axes)
        radius = self.cutoff + self.skin
        if self.skin and self._cache is not None and self._cache.reusable(
            search, pos, counts, axes, radius, self.skin
        ):
            self.cache_hits += 1
            half = self._cache.edges
        else:
            self.clear_cache()
            self.rebuilds += 1
            half = search.build(radius, self.max_candidates, include_coincident=bool(self.skin))
            if self.max_edges is not None and 2 * len(half.i) > self.max_edges:
                raise CellListOverflow(f"need {2 * len(half.i)} directed edges, max_edges={self.max_edges}")
            if self.skin:
                self._cache = VerletList(search, pos, counts, axes, radius, half)
        if self.skin:
            half = search.active(half, self.cutoff)
        pair, shift, disp, diff, distance = directed_edges(half, search.frames, pos, cell)
        result = {properties.edge_idx: pair, "_cell_shift": shift, properties.edge_diff: diff}
        if self.return_cell_displacements:
            result[properties.cell_displacements] = disp
        if self.return_distance:
            # Match Native's distance tie-break before returning live geometry.
            result[properties.edge_dist] = distance
        result = self._limit_neighbors(result)
        if self.symmetrize_edges:
            result = self._symmetrize_edges(result)
            order = torch.argsort(result[properties.edge_idx][:, 0], stable=True)
            result = {key: value[order] for key, value in result.items()}
        if self.requires_grad:
            result[properties.edge_diff].requires_grad_()
        if self.return_distance:
            result[properties.edge_dist] = torch.linalg.vector_norm(result[properties.edge_diff], dim=1)
        data.update(result)
        _add_edge_counts(data)
        return data

    def forward(self, data: properties.Type) -> properties.Type:
        if properties.n_atoms not in data:
            pos = data[properties.positions]
            data[properties.n_atoms] = torch.tensor([len(pos)], device=pos.device)
        self.last_fallback_reason = None
        try:
            return self._search(data)
        except CellListOverflow as error:
            self.overflow_count += 1
            if self.strict:
                raise
            self.last_fallback_reason = str(error)
        # Outside the handler so the exception traceback no longer keeps the
        # oversized working set alive while the reference path is running.
        warnings.warn(f"Batched neighbor search fell back to Native: {self.last_fallback_reason}",
                      RuntimeWarning, stacklevel=2)
        graph = BatchNeighborList(
            self.cutoff,
            requires_grad=self.requires_grad,
            return_distance=self.return_distance,
            return_cell_displacements=self.return_cell_displacements,
            max_neighbors=self.max_neighbors,
            symmetrize_edges=self.symmetrize_edges,
        )(data)
        if self.return_distance:
            graph[properties.edge_dist] = torch.linalg.vector_norm(graph[properties.edge_diff], dim=1)
        return graph


class BatchNeighborList(nn.Module):
    """Batch neighbor list. Select `Batched` for explicit device-side search."""

    __constants__ = ["is_batched", "_sort_custom"]

    def __init__(
        self, 
        cutoff: float, 
        requires_grad: bool=False, 
        return_distance: bool=False,
        neighbor_list: Union[NeighborListTransform, Literal["MatScipy", "Torch", "Asap3", "Native", "Batched"]] = 'Native',
        return_cell_displacements: bool = False,
        *,
        max_neighbors: Optional[int] = None,
        symmetrize_edges: bool = False,
        max_candidates: int = 2_000_000,
        max_edges: Optional[int] = None,
        strict: bool = False,
        skin: float = 0.,
    ) -> None:
        super().__init__()
        self.requires_grad = requires_grad
        self.return_distance = return_distance
        if neighbor_list != "Batched" and (max_candidates != 2_000_000 or max_edges is not None or strict or skin):
            raise ValueError("capacity, skin and strict options require neighbor_list='Batched'")
        if isinstance(neighbor_list, str):
            options = {
                "requires_grad": requires_grad,
                "return_distance": return_distance,
                "return_cell_displacements": return_cell_displacements,
                "max_neighbors": max_neighbors,
                "symmetrize_edges": symmetrize_edges,
            }
            if neighbor_list == 'Batched':
                self.neighbor_list = BatchedCellList(
                    cutoff, max_candidates=max_candidates, max_edges=max_edges, strict=strict, skin=skin, **options
                )
            elif neighbor_list == 'MatScipy':
                self.neighbor_list = MatScipyNeighborList(cutoff, **options)
            elif neighbor_list == 'Torch':
                self.neighbor_list = TorchNeighborList(cutoff, **options)
            elif neighbor_list == 'Asap3':
                self.neighbor_list = Asap3NeighborList(cutoff, **options)
            elif neighbor_list == 'Native':
                self.neighbor_list = NativeNeighborList(cutoff, **options)
            else:
                raise ValueError(f"Unknown neighbor list method: {neighbor_list}")
        else:
            if max_neighbors is not None or symmetrize_edges:
                raise ValueError("set max_neighbors and symmetrize_edges on the provided transform")
            self.neighbor_list = neighbor_list
        self._configure_layout()

    def _configure_layout(self):
        self.is_batched = isinstance(self.neighbor_list, BatchedCellList)
        self._sort_custom = getattr(self.neighbor_list, "symmetrize_edges", False) or type(self.neighbor_list) not in (
            MatScipyNeighborList, TorchNeighborList, Asap3NeighborList, NativeNeighborList,
        )

    def __setstate__(self, state):
        super().__setstate__(state)
        self._configure_layout()

    def forward(self, data: properties.Type) -> properties.Type:
        if self.is_batched:
            return self.neighbor_list(data)
        counts = data[properties.n_atoms].reshape(-1)
        if bool((counts < 0).any()) or int(counts.sum()) != data[properties.positions].shape[0]:
            raise ValueError("n_atoms must partition all positions")
        num_offset = counts.cumsum(0) - counts
        batch_pairs, batch_pair_diff, batch_pair_dist, batch_shifts, batch_offsets = [], [], [], [], []
        if counts.numel() == 0:
            pos = data[properties.positions]
            batch_pairs.append(torch.empty((0, 2), device=pos.device, dtype=torch.long))
            batch_pair_diff.append(pos)
            batch_offsets.append(torch.empty_like(pos, dtype=torch.long))
            batch_pair_dist.append(pos[:, 0])
            batch_shifts.append(pos)
        for i, num_atoms in enumerate(counts):
            atoms_dict = {
                properties.R: data[properties.positions][num_offset[i]:num_offset[i]+num_atoms],
            }
            if properties.cell in data:
                atoms_dict[properties.cell] = data[properties.cell].reshape(-1, 3, 3)[i]
            if properties.pbc in data:
                atoms_dict[properties.pbc] = data[properties.pbc].reshape(-1, 3)[i]
            atoms_dict = self.neighbor_list(atoms_dict)
            batch_pairs.append(atoms_dict[properties.edge_idx] + num_offset[i])
            batch_pair_diff.append(atoms_dict[properties.edge_diff])
            if "_cell_shift" in atoms_dict:
                batch_offsets.append(atoms_dict["_cell_shift"])
            if self.return_distance:
                batch_pair_dist.append(atoms_dict[properties.edge_dist])
            if self.neighbor_list.return_cell_displacements:
                batch_shifts.append(atoms_dict[properties.cell_displacements])

        data[properties.edge_idx] = torch.cat(batch_pairs)
        data[properties.edge_diff] = torch.cat(batch_pair_diff)
        if len(batch_offsets) == len(batch_pairs):
            data["_cell_shift"] = torch.cat(batch_offsets)
        if self.return_distance:
            data[properties.edge_dist] = torch.cat(batch_pair_dist)
        if self.neighbor_list.return_cell_displacements:
            data[properties.cell_displacements] = torch.cat(batch_shifts)
        if self._sort_custom:
            # Third-party transforms may enumerate edges in arbitrary order.
            order = torch.argsort(data[properties.edge_idx][:, 0], stable=True)
            for key in (properties.edge_idx, properties.edge_diff, properties.edge_dist,
                        "_cell_shift", properties.cell_displacements):
                if key in data:
                    data[key] = data[key][order]
        _add_edge_counts(data)
        return data
