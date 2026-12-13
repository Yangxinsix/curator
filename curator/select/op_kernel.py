"""Second-moment frame kernels and adapters for Curator's greedy selectors."""
from __future__ import annotations

import math
import operator
from typing import Sequence

import numpy as np
import torch

from .kernel import KernelMatrix
from .select import lcmd_greedy, max_det_greedy, max_dist_greedy


_GRAM_TILE = 2**20


def _squared_distances(kernel, i):
    diag = kernel.get_diag()
    scale = diag + diag[i]
    distances = scale - 2 * kernel.get_column(i)
    if not torch.isfinite(distances).all() or (distances < -64 * torch.finfo(diag.dtype).eps * scale).any():
        raise ArithmeticError("Nonfinite or materially negative squared frame distance.")
    distances[i] = 0
    return distances.clamp_min_(0)


class OpCountKernel(KernelMatrix):
    """FP64 kernel of the atomic second moments, without frame normalization.

    Given contiguous atom features X for each frame, the inner product of two
    operators X.T @ X and Y.T @ Y is the sum of squares of X @ Y.T. Compute
    these sums in tiles, caching only the diagonal. Inputs must stay unchanged
    during selection. Only working tiles move to the requested compute device.
    Returned vectors reside on the CPU.
    """

    @torch.no_grad()
    def __init__(self, psi, offsets, *, device=None, atom_tile=8192):
        self.psi = (psi if isinstance(psi, torch.Tensor) else torch.as_tensor(psi, device="cpu")).detach()
        if self.psi.ndim != 2 or not self.psi.shape[1] or self.psi.dtype != torch.float64:
            raise ValueError("psi must be a two-dimensional FP64 matrix of atom features.")
        if isinstance(offsets, torch.Tensor):
            offsets = offsets.cpu().numpy()
        offsets = np.asarray(offsets)
        if (offsets.ndim != 1 or offsets.dtype.kind not in "iu" or len(offsets) < 2
                or offsets[0] != 0 or offsets[-1] != len(self.psi)
                or np.any(offsets[1:] <= offsets[:-1])):
            raise ValueError("Integer offsets must increase strictly from zero to the atom count.")
        if isinstance(atom_tile, bool) or not isinstance(atom_tile, (int, np.integer)) or atom_tile < 1:
            raise ValueError("atom_tile must be a positive integer.")
        self.offsets = offsets.astype(np.int64)
        self.sizes = np.diff(self.offsets)
        super().__init__(len(self.sizes))
        self.atom_tile = int(atom_tile)
        self.device = torch.device(device) if device is not None else self.psi.device
        self._tiles = list(self._frame_tiles(self.offsets))
        self._lengths = torch.as_tensor(self.sizes, device=self.device)
        self._diag = self._diagonal()
        if not torch.isfinite(self._diag).all():
            raise ValueError("Nonfinite frame kernel diagonal.")

    def _frame_tiles(self, offsets):
        begin = 0
        while begin < len(offsets) - 1:
            end = np.searchsorted(offsets, offsets[begin] + self.atom_tile, side="right") - 1
            end = max(begin + 1, int(end))
            yield begin, end
            begin = end

    def _atoms(self, rows):
        if len(rows) == 1 or np.all(np.diff(rows) == 1):
            return self.psi[self.offsets[rows[0]]:self.offsets[rows[-1] + 1]]
        spans = [self.psi[self.offsets[i]:self.offsets[i + 1]] for i in rows]
        return torch.cat(spans)

    def _atom_sums(self, atoms, reference):
        """Sum over the reference axis, including when a frame exceeds a tile."""
        result = torch.zeros(len(atoms), device=self.device, dtype=self.psi.dtype)
        step = min(self.atom_tile, _GRAM_TILE)
        for start in range(0, len(atoms), step):
            block = atoms[start:start + step].to(self.device)
            width = min(self.atom_tile, _GRAM_TILE // len(block))
            for ref in reference.split(width):
                gram = block @ ref.to(self.device).T
                result[start:start + step].add_(gram.square_().sum(1))
        return result

    def _diagonal(self):
        diag = torch.empty(self.num_columns, device=self.device, dtype=self.psi.dtype)
        # Batch frames of equal length without padding or computing cross terms.
        order = np.argsort(self.sizes, kind="stable")
        for group in np.split(order, np.flatnonzero(np.diff(self.sizes[order])) + 1):
            size = int(self.sizes[group[0]])
            cap = min(self.atom_tile // size, _GRAM_TILE // size**2)
            if cap == 0:
                for i in group:
                    frame = self.psi[self.offsets[i]:self.offsets[i + 1]]
                    diag[i] = self._atom_sums(frame, frame).sum()
                continue
            for start in range(0, len(group), cap):
                rows = group[start:start + cap]
                frames = self._atoms(rows).to(self.device).reshape(len(rows), size, -1)
                gram = torch.bmm(frames, frames.transpose(1, 2))
                diag[torch.as_tensor(rows, device=self.device)] = gram.square_().sum((1, 2))
        return diag.cpu()

    def get_diag(self) -> torch.Tensor:
        return self._diag

    def get_sq_dists(self, i: int) -> torch.Tensor:
        return _squared_distances(self, i)

    def get_column(self, i: int) -> torch.Tensor:
        return self._column(i)

    def get_column_rows(self, i: int, rows) -> torch.Tensor:
        """Compute just the requested rows, e.g. for a DIRECT projection probe."""
        rows = np.asarray(rows)
        if rows.ndim != 1 or rows.dtype.kind not in "iu" or np.any((rows < 0) | (rows >= self.num_columns)):
            raise ValueError("rows must be a vector of valid frame indices.")
        return self._column(i, rows.astype(np.int64))

    @torch.no_grad()
    def _column(self, i, rows=None):
        i = operator.index(i)
        if not 0 <= i < self.num_columns:
            raise IndexError(i)
        reference = self.psi[self.offsets[i]:self.offsets[i + 1]]
        if len(reference) <= self.atom_tile:
            reference = reference.to(self.device)
        tiles, lengths = self._tiles, self._lengths
        if rows is not None:
            sizes = self.sizes[rows]
            tiles = self._frame_tiles(np.r_[0, sizes.cumsum()])
            lengths = torch.as_tensor(sizes, device=self.device)
        column = torch.empty(len(lengths), device=self.device, dtype=self.psi.dtype)
        for begin, end in tiles:
            if rows is None:
                atoms = self.psi[self.offsets[begin]:self.offsets[end]]
            else:
                atoms = self._atoms(rows[begin:end])
            values = self._atom_sums(atoms, reference)
            counts = lengths[begin:end]
            if hasattr(torch, "segment_reduce"):
                sums = torch.segment_reduce(values, "sum", lengths=counts)
            else:  # Torch 1.9
                sums = torch.stack([v.sum() for v in values.split(counts.tolist())])
            column[begin:end] = sums
        column = column.cpu()
        if not torch.isfinite(column).all():
            raise ValueError(f"Nonfinite frame kernel column {i}.")
        return column


class _OrderedKernel(KernelMatrix):
    """Expose remaining candidates followed by the ordered anchor prefix."""

    def __init__(self, kernel, anchors):
        super().__init__(kernel.get_number_of_columns())
        self.kernel = kernel
        available = torch.ones(self.num_columns, dtype=torch.bool, device="cpu")
        anchors = torch.tensor(anchors, dtype=torch.long, device="cpu")
        available[anchors] = False
        self.order = torch.cat((torch.where(available)[0], anchors))
        self.diag = kernel.get_diag().detach().cpu().double()[self.order]
        if not torch.isfinite(self.diag).all() or (self.diag < 0).any():
            raise ValueError("Expected a finite, nonnegative frame kernel diagonal.")

    def get_diag(self):
        return self.diag

    def get_column(self, i):
        return self.kernel.get_column(int(self.order[i])).detach().cpu().double()[self.order]

    def get_sq_dists(self, i):
        return _squared_distances(self, i)


@torch.no_grad()
def select_frame_kernel(
    kernel: KernelMatrix, *, method: str, anchors: Sequence[int], batch_size: int
) -> tuple[torch.Tensor, dict]:
    """Condition on original frame indices and return only new indices and scores."""
    if method not in ("fps", "lcmd", "kernel_maxdet"):
        raise ValueError(f"Unknown frame kernel selector: {method}")
    n = kernel.get_number_of_columns()
    anchors = list(anchors)
    if (any(isinstance(i, bool) or not isinstance(i, (int, np.integer)) or not 0 <= i < n for i in anchors)
            or len(set(anchors)) != len(anchors)):
        raise ValueError("anchors must be unique valid frame indices.")
    if (isinstance(batch_size, bool) or not isinstance(batch_size, (int, np.integer))
            or not 0 <= batch_size <= n - len(anchors)):
        raise ValueError("batch_size must be between zero and the remaining frame count.")
    scores = []
    info = {"method": method, "selected_scores": scores}
    if batch_size == 0:
        return torch.empty(0, dtype=torch.long, device="cpu"), info

    view = _OrderedKernel(kernel, anchors)
    if method == "kernel_maxdet":
        # Include anchors. Halve before adding to avoid overflowing the
        # sum of two individually finite middle entries in even pools.
        lower, upper = (n - 1) // 2, n // 2
        partition = np.partition(view.get_diag().numpy(), [lower, upper])
        median = float(0.5 * partition[lower] + 0.5 * partition[upper])
        ridge = 0.01 * median
        if not math.isfinite(ridge) or ridge <= 0:
            raise ValueError("Kernel-MaxDet requires a positive finite median pool diagonal.")
        info.update(ridge=ridge, lambda_K=ridge, median_pool_diagonal=median)
        indices = max_det_greedy(view, batch_size, len(anchors), absolute_ridge=ridge, scores=scores)
    elif method == "lcmd":
        indices = lcmd_greedy(view, batch_size, len(anchors), scores=scores)
    else:
        indices = max_dist_greedy(view, batch_size, len(anchors), scores=scores)
    return view.order[indices], info
