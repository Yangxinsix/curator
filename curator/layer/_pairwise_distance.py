import torch
from curator.data import properties, BatchNeighborList
from curator.data.torch_neighbors import graph_is_current
from typing import Optional


def _image_displacements(data: properties.Type, delta: torch.Tensor) -> torch.Tensor:
    # Older external graphs only carry the shifted edge vector. Recover its
    # translation once at the reference geometry, before any strain is applied.
    # Reusing the graph at new coordinates must still change the distances.
    if properties.cell_displacements not in data:
        if properties.edge_diff in data:
            data[properties.cell_displacements] = data[properties.edge_diff].detach() - delta.detach()
        else:
            data[properties.cell_displacements] = torch.zeros_like(delta)
    return data[properties.cell_displacements]


def get_pair_distance(data: properties.Type, force_process: bool=False) -> properties.Type:
    if properties.edge_dist not in data or force_process:
        pos = data[properties.positions]
        edge = data[properties.edge_idx]
        if properties.cell_shift in data and properties.cell in data:
            # Integer images remain valid when the cell changes. Keep the
            # large cancelling terms in FP64 for far unwrapped positions.
            cells = data[properties.cell].reshape(-1, 3, 3).double()
            offsets = data[properties.cell_shift].double()
            if cells.shape[0] == 1:
                shifts = offsets @ cells[0]
            else:
                if properties.image_idx in data:
                    frames = data[properties.image_idx][edge[:, 0]]
                else:
                    ends = data[properties.n_atoms].to(edge).reshape(-1).cumsum(0)
                    frames = torch.searchsorted(ends, edge[:, 0].contiguous(), right=True)
                shifts = torch.bmm(offsets[:, None, :], cells[frames]).squeeze(1)
            edge_diff = (pos[edge[:, 1]].double() - pos[edge[:, 0]].double() + shifts).to(pos.dtype)
        else:
            delta = pos[edge[:, 1]] - pos[edge[:, 0]]
            edge_diff = delta + _image_displacements(data, delta)
        if "edge_mask" in data:
            # Padded self-loops have zero physical image. Retain the finite
            # placeholder direction supplied by micro_pad before taking norms.
            edge_diff = torch.where(data["edge_mask"][:, None], edge_diff, data[properties.edge_diff])
        data[properties.edge_diff] = edge_diff
        data[properties.edge_dist] = torch.linalg.norm(edge_diff, dim=1)
    
    return data

class PairwiseDistance(torch.nn.Module):
    """This class is used to process neighbor list computed from asap3 or compute neighbor list using the internal neighbor list algorithm.
    It has three functions:
    1). obtain edge offset to process batched indices in the neighbor list.
    2). compute neighbor list if it is not provided in inputs.
    3). compute distance from edge difference or coordinates.
    """
    def __init__(
        self,
        compute_neighbor_list: bool = False,
        compute_distance_from_R: bool = False,
        compute_forces: Optional[bool] = None,
        cutoff: Optional[float] = None,
        batch_neighbor_list: Optional[BatchNeighborList] = None,
    ) -> None:
        super().__init__()
        self.compute_neighbor_list = compute_neighbor_list
        self.compute_distance_from_R = compute_distance_from_R
        # A standalone transform retains the historical differentiable default.
        # The owning potential can opt out when it knows no derivative is needed.
        self.infer_derivatives = compute_forces is None
        self.compute_forces = True if compute_forces is None else compute_forces
        self.batch_nl = None
        self._default_neighbor_list = batch_neighbor_list is None
        if self.compute_neighbor_list:
            assert isinstance(cutoff, float), "Valid cutoff value must be provided for computing neighbor list!"
            self.batch_nl = (
                BatchNeighborList(cutoff, return_cell_displacements=compute_distance_from_R)
                if batch_neighbor_list is None
                else batch_neighbor_list
            )
    
    def forward(self, data: properties.Type) -> properties.Type:
        if self.batch_nl is not None:
            default_search = getattr(self, "_default_neighbor_list", False)
            has_graph = properties.edge_idx in data and properties.edge_diff in data
            prepared = "targets" in data and "masks" in data
            if not torch.jit.is_scripting():
                if default_search and has_graph and not prepared:
                    prepared = graph_is_current(data)
            if "edge_mask" in data:
                if not default_search:
                    raise ValueError(
                        "Cannot rebuild padded edges with a custom neighbor list. "
                        "Apply it before padding and set compute_neighbor_list=False."
                    )
                if not has_graph:
                    raise ValueError("Padded batches require precomputed edge_idx and edge_diff")
            elif not (default_search and has_graph and prepared):
                # A collated batch or live calculator owns its fresh topology.
                # Raw MD dictionaries may retain stale edges after atoms move.
                data = self.batch_nl(data)
            elif (self.compute_distance_from_R and properties.cell in data
                  and properties.cell_shift not in data and properties.cell_displacements not in data):
                # Some readers only store image-corrected edge vectors. Recover
                # fixed Cartesian offsets exactly as prepare_padded_edges does.
                edge = data[properties.edge_idx]
                pos = data[properties.positions]
                delta = pos[edge[:, 1]] - pos[edge[:, 0]]
                data[properties.cell_displacements] = (data[properties.edge_diff] - delta).detach()
            
        if self.compute_distance_from_R:
            if self.compute_forces:
                data[properties.positions].requires_grad_()
            data = get_pair_distance(data, force_process=True)
        else:
            if self.compute_forces:
                data[properties.edge_diff].requires_grad_()
            data[properties.edge_dist] = torch.linalg.norm(data[properties.edge_diff], dim=1)
        
        return data
    
    def __repr__(self):
        return f"{self.__class__.__name__}(compute_neighbor_list={self.compute_neighbor_list}, compute_distance_from_R={self.compute_distance_from_R}, compute_forces={self.compute_forces})"
