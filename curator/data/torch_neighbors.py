"""One fresh native graph per live frame, with differentiable Torch geometry."""

from contextlib import contextmanager
from contextvars import ContextVar

import torch

from curator.native.neighbors import NeighborRequest, neighbor_list

from . import properties as p


_LIVE_EDGES = ContextVar("curator_live_edges", default=None)


@contextmanager
def prepared_graph(data):
    """Trust the calculator's edge tensor only for this call, including shallow copies."""
    token = _LIVE_EDGES.set(data.get(p.edge_idx))
    try:
        yield
    finally:
        _LIVE_EDGES.reset(token)


def graph_is_current(data):
    edges = _LIVE_EDGES.get()
    return edges is not None and edges is data.get(p.edge_idx)


class TorchNeighborGraphs:
    """Construct center-grouped edges for contiguous frames on CPU or CUDA.

    Cache only a CUDA capacity hint. Recompute topology for every geometry and
    reconstruct vectors on the original coordinates' gradient tape.
    """

    def __init__(self, cutoff, *, return_cell_displacements=False):
        self.request = NeighborRequest(float(cutoff), directed=True, csr=True)
        self.return_cell_displacements = return_cell_displacements
        self._capacity = None

    def _search(self, xyz, cell, axes, host_cell):
        requests = (self.request,)
        if not xyz.is_cuda:
            graph, = neighbor_list(xyz, requests, cell=cell, pbc=axes)
            return graph.edges, graph.shifts, graph.row_ptr

        from curator.native.neighbors.gpu import checked_graphs, initial_capacities

        previous = self._capacity
        capacities = previous[1] if previous and previous[0] == len(xyz) else None
        if capacities is None and host_cell is not None:
            capacities = initial_capacities(len(xyz), requests, host_cell=host_cell.double(), pbc=axes)
        (graph,), counts = checked_graphs(xyz, requests, cell=cell, pbc=axes, capacities=capacities)
        self._capacity = (len(xyz), (len(graph.edges),))
        valid = int(counts[0, 0])
        return graph.edges[:valid], graph.shifts[:valid], graph.row_ptr

    def __call__(self, data, *, cpu=False, host=None):
        if "edge_mask" in data or "node_mask" in data:
            raise ValueError("Build neighbors before padding")
        pos = data[p.positions]
        # A host copy already exists when an ASE frame was just transferred.
        metadata = data if host is None else host
        sizes = metadata[p.n_atoms].reshape(-1)
        if sizes.dtype not in (torch.int32, torch.int64):
            raise ValueError("n_atoms must contain integers")
        counts = sizes.tolist()
        n = len(counts)
        if not n or sum(counts) != len(pos) or min(counts) < 0:
            raise ValueError("n_atoms must partition the positions")
        if n > 1 and p.image_idx in metadata:
            expected = torch.arange(n, device=sizes.device).repeat_interleave(sizes, output_size=len(pos))
            if not torch.equal(metadata[p.image_idx].to(sizes.device), expected):
                raise ValueError("The neighbor search requires contiguous frames")

        cells = data.get(p.cell)
        host_cells = metadata.get(p.cell)
        if cells is not None:
            cells = cells.to(pos.device).reshape(-1, 3, 3).expand(n, 3, 3)
            if host_cells.device.type == "cpu":
                host_cells = host_cells.detach().reshape(-1, 3, 3).expand(n, 3, 3)
            else:
                host_cells = None
        flags = metadata.get(p.pbc)
        if flags is None:
            axes = [(cells is not None,) * 3] * n
        else:
            axes = torch.as_tensor(flags).reshape(-1, 3).expand(n, 3).tolist()
            if any(value not in (0, 1) for row in axes for value in row):
                raise ValueError("pbc must contain three boolean flags per frame")

        search_pos = metadata[p.positions].detach().cpu() if cpu else pos.detach()
        search_cells = cells.detach() if cells is not None else None
        if cpu and search_cells is not None:
            search_cells = host_cells if host_cells is not None else search_cells.cpu()
        # Native searches accept FP32 or FP64. Promote lower precision inputs
        # without changing the dtype of the vectors seen by the potential.
        if search_pos.dtype not in (torch.float32, torch.float64):
            search_pos = search_pos.float()
        if search_cells is not None and search_cells.dtype not in (torch.float32, torch.float64):
            search_cells = search_cells.float()

        start, edge_start = 0, 0
        frames = []
        for k, count in enumerate(counts):
            segment = slice(start, start + count)
            periodic = tuple(axes[k]) if count else (False, False, False)
            has_images = any(periodic)
            if has_images and cells is None:
                raise ValueError("Periodic positions require a cell")
            lattice = search_cells[k] if has_images else None
            hint = None if host_cells is None else host_cells[k]
            edges, shifts, ptr = self._search(search_pos[segment], lattice, periodic, hint)
            edges = edges.to(device=pos.device, dtype=torch.long)
            shifts = shifts.to(device=pos.device, dtype=torch.long)
            ptr = ptr.to(device=pos.device, dtype=torch.long)
            xyz = pos[segment]
            if has_images:
                # Large unwrapped positions can cancel their image translation.
                xyz = xyz.double()
            i, j = edges.unbind(1)
            diff = xyz.index_select(0, j).sub_(xyz.index_select(0, i))
            displacement = None
            if has_images:
                if self.return_cell_displacements:
                    displacement = shifts.double() @ cells[k].double()
                    diff.add_(displacement)
                else:
                    diff.addmm_(shifts.double(), cells[k].double())
                diff = diff.to(pos.dtype)
            frame = {
                p.edge_idx: edges + start if start else edges,
                p.edge_ptr: ptr[1:] + edge_start if k else ptr,
                p.n_pairs: edges.new_full((1,), len(edges)),
                p.cell_shift: shifts,
                p.edge_diff: diff,
            }
            if self.return_cell_displacements:
                frame[p.cell_displacements] = torch.zeros_like(diff) if displacement is None else displacement.to(pos.dtype)
            frames.append(frame)
            start += count
            edge_start += len(edges)

        result = data.copy()
        for key in (p.edge_dist, p.cell_displacements):
            result.pop(key, None)
        result.update(frames[0] if n == 1 else {k: torch.cat([f[k] for f in frames]) for k in frames[0]})
        return result
