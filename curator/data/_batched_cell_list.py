"""Sparse, device-resident cell search over a batch of flat atom arrays.

The half-list and its ordering follow native/neighbors/neighbors.cpp. A frame ID forms
part of every occupied bin key. Images and candidate pairs use ragged prefix
sums; no dense table scales with the box volume or the largest frame size.
"""
from __future__ import annotations

import math
from typing import NamedTuple

import numpy as np
import torch
from torch import Tensor


class CellListOverflow(RuntimeError):
    """The search cannot stay within the configured working storage."""


class HalfEdges(NamedTuple):
    i: Tensor
    j: Tensor
    shift: Tensor  # integer row vector relative to original, unwrapped atoms
    distance: Tensor


def _expand(counts: Tensor, capacity: int, kind: str) -> tuple[Tensor, Tensor]:
    """Return row IDs and within-row ranks for variable-length rows."""
    ends = counts.cumsum(0)
    size = int(ends[-1]) if counts.numel() else 0
    if size > capacity:
        raise CellListOverflow(f"{kind} need {size} entries, max_candidates={capacity}")
    rows = torch.repeat_interleave(counts, output_size=size)
    rank = torch.arange(size, device=counts.device) - (ends - counts)[rows]
    return rows, rank


def _coordinates(rank: Tensor, shape: Tensor) -> Tensor:
    """Unravel row-major indices in grids with possibly different sizes."""
    y, z = shape[..., 1], shape[..., 2]
    return torch.stack((rank // (y * z), rank // z % y, rank % z), -1)


def _keys(frames: Tensor, bins: Tensor, shape: Tensor) -> Tensor:
    x, y, z = bins.unbind(-1)
    return ((frames * shape[0] + x) * shape[1] + y) * shape[2] + z


def _multiply(v: Tensor, matrices: Tensor) -> Tensor:
    # Keep Native's operation order. Rounding a fractional coordinate just
    # below 0 or 1 changes the selected half-list and stable distance ties.
    x, y, z = v.to(matrices.dtype).unsqueeze(-1).unbind(1)
    a, b, c = matrices.unbind(1)
    return x * a + y * b + z * c


def _inverse(matrix: Tensor) -> Tensor:
    a, b, c, d, e, f, g, h, i = matrix.flatten(1).unbind(1)
    det = a * (e*i - f*h) - b * (d*i - f*g) + c * (d*h - e*g)
    if bool((det.abs() <= 1e-14).any()):
        raise ValueError("periodic cell vectors must be linearly independent")
    cofactors = torch.stack((
        e*i - f*h, c*h - b*i, b*f - c*e,
        f*g - d*i, a*i - c*g, c*d - a*f,
        d*h - e*g, b*g - a*h, a*e - b*d,
    ), dim=1)
    return (cofactors / det[:, None]).reshape_as(matrix)


def _reciprocal(cell: Tensor, pbc: Tensor) -> Tensor:
    # Project a partial lattice onto the span of its periodic vectors.
    # Completing the open rows by orthogonal axes gives the same projection.
    full = pbc.all(-1)
    active = torch.where(pbc[..., None], cell, 0.)
    gram = active @ active.transpose(1, 2) + torch.diag_embed((~pbc).double())
    matrix = torch.where(full[:, None, None], cell, gram)
    inverse = _inverse(matrix)
    return torch.where(full[:, None, None], inverse, active.transpose(1, 2) @ inverse)


def _distance(squared: Tensor) -> Tensor:
    # Some CPU Torch kernels approximate FP64 sqrt by one ulp, enough
    # to change which equal-distance edge survives a neighbor cap.
    if squared.device.type == "cpu":
        return torch.from_numpy(np.sqrt(squared.numpy()))
    return squared.sqrt()


class Search:
    """One geometry snapshot. Only discrete neighbor selection is detached."""

    def __init__(self, positions: Tensor, counts: Tensor, cell: Tensor, pbc: Tensor):
        if positions.ndim != 2 or positions.shape[1] != 3:
            raise ValueError("positions must have shape (N, 3)")
        if bool((counts < 0).any()) or int(counts.sum()) != len(positions):
            raise ValueError("n_atoms must partition all positions")
        self.frames = torch.repeat_interleave(counts, output_size=len(positions))
        self.cell = cell.detach().double()
        self.inverse = _reciprocal(self.cell, pbc)
        xyz = positions.detach().double()
        images = _multiply(xyz, self.inverse[self.frames]).floor()
        if not bool((images.abs() <= 2**52).all()):
            raise ValueError("periodic image index is outside the exact floating-point range")
        self.images = images.long()
        self.wrapped = xyz - _multiply(images, self.cell[self.frames])
        index = self.frames[:, None].expand_as(xyz)
        bounds = xyz.new_empty(len(counts), 3)
        self.lower = bounds.fill_(torch.inf).scatter_reduce_(0, index, self.wrapped, "amin")
        self.upper = bounds.new_full(bounds.shape, -torch.inf).scatter_reduce_(0, index, self.wrapped, "amax")

    def _images(self, radius: float, capacity: int) -> tuple[Tensor, Tensor, Tensor]:
        # Enumerate zero and lexicographically positive lattice translations.
        extent = (radius * torch.linalg.vector_norm(self.inverse, dim=1)).ceil().long()
        if bool((extent > 127).any()):
            raise CellListOverflow("periodic search exceeds 127 images along one axis")
        shape = extent * 2 + 1
        half = shape.prod(-1) // 2
        j, rank = _expand(half[self.frames] + 1, capacity, "image sites")
        frames = self.frames[j]
        shift = _coordinates(rank + half[frames], shape[frames]) - extent[frames]
        shifted = self.wrapped[j] + _multiply(shift, self.cell[frames])
        keep = ((shifted >= self.lower[frames] - radius) &
                (shifted <= self.upper[frames] + radius)).all(-1)
        return j[keep], shift[keep], shifted[keep]

    def _candidates(self, frames: Tensor, shifted: Tensor, radius: float, capacity: int):
        # As in Native, a bin is one cutoff wide. Reserve two halo bins on
        # either side, so out-of-domain lookups cannot alias another frame.
        origin = self.lower - radius
        bins = ((self.wrapped - origin[self.frames]) / radius).floor().long() + 2
        shape = bins.amax(0) + 3
        if math.prod(shape.tolist()) * len(origin) > torch.iinfo(torch.int64).max:
            raise CellListOverflow("sparse frame/bin key exceeds int64")
        keys, order = torch.sort(_keys(self.frames, bins, shape))
        low = ((shifted - radius - origin[frames]) / radius).floor().long() + 2
        high = ((shifted + radius - origin[frames]) / radius).floor().long() + 2
        span = high - low + 1
        row, rank = _expand(span.prod(1), capacity, "bin lookups")
        targets = low[row] + _coordinates(rank, span[row])
        lookup = _keys(frames[row], targets, shape)
        start = torch.searchsorted(keys, lookup)
        end = torch.searchsorted(keys, lookup, right=True)
        query, slot = _expand(end - start, capacity, "candidate pairs")
        return order[start[query] + slot], row[query]

    def build(self, radius: float, capacity: int, *, include_coincident: bool = False) -> HalfEdges:
        if not self.frames.numel():
            return HalfEdges(self.frames, self.frames, self.images, self.wrapped[:, 0])
        j, shift, shifted = self._images(radius, capacity)
        i, row = self._candidates(self.frames[j], shifted, radius, capacity)
        j, shift = j[row], shift[row]
        delta = shifted[row] - self.wrapped[i]
        dx, dy, dz = delta.square().unbind(-1)
        d2 = dx + dy + dz
        valid = d2 <= radius**2 + 1e-12
        if not include_coincident:
            valid &= d2 > 1e-24
        valid &= (i < j) | (shift != 0).any(-1)
        i, j = i[valid], j[valid]
        # Within each (i,j) the enumeration already has increasing shifts.
        order = torch.argsort(i * len(self.frames) + j, stable=True)
        offset = shift[valid] + self.images[i] - self.images[j]
        return HalfEdges(i[order], j[order], offset[order], _distance(d2[valid][order]))

    def active(self, candidates: HalfEdges, radius: float) -> HalfEdges:
        """Refilter *all* Verlet candidates, before any max_neighbors cap."""
        i, j, offset, _ = candidates
        frame = self.frames[j]
        shift = offset + self.images[j] - self.images[i]
        shifted = self.wrapped[j] + _multiply(shift, self.cell[frame])
        dx, dy, dz = (shifted - self.wrapped[i]).square().unbind(-1)
        d2 = dx + dy + dz
        keep = (d2 <= radius**2 + 1e-12) & (d2 > 1e-24)
        # Native checks the image box before the squared distance tolerance.
        keep &= ((shifted >= self.lower[frame] - radius) &
                 (shifted <= self.upper[frame] + radius)).all(-1)
        extent = (radius * torch.linalg.vector_norm(self.inverse, dim=1)).ceil().long()
        keep &= (shift.abs() <= extent[frame]).all(-1)
        return HalfEdges(i[keep], j[keep], offset[keep], _distance(d2[keep]))


class VerletList:
    """Detached candidate snapshot. Geometry and neighbor ranks are never cached."""

    def __init__(self, search: Search, pos: Tensor, counts: Tensor, axes: Tensor,
                 radius: float, edges: HalfEdges):
        self.edges = edges
        self.radius = radius
        self.pos = pos.detach().clone()
        self.cell = search.cell.clone()
        self.axes = axes.clone()
        self.counts = counts.clone()
        self.images = search.images

    def reusable(self, search: Search, pos: Tensor, counts: Tensor, axes: Tensor,
                 radius: float, skin: float) -> bool:
        if (self.radius != radius or self.pos.shape != pos.shape or self.pos.device != pos.device
                or self.pos.dtype != pos.dtype or self.counts.shape != counts.shape):
            return False
        # Rebuild when an atom crosses an image boundary even if the raw step
        # was small: Native may reverse its half-edge and change stable ties.
        moved = pos.detach().double() - self.pos.double()
        return bool(
            (self.cell == search.cell).all()
            & (self.axes == axes).all()
            & (self.counts == counts).all()
            & (self.images == search.images).all()
            & (moved.square().sum(-1) <= (skin * 0.5) ** 2).all()
        )


def directed_edges(edges: HalfEdges, frames: Tensor, positions: Tensor, cell: Tensor):
    """Restore Native center order and rebuild geometry from live tensors."""
    i, j, offsets, distance = edges
    center = torch.cat((i, j))
    order = torch.argsort(center, stable=True)
    indices = torch.stack((center, torch.cat((j, i))), dim=1)[order]
    shifts = _multiply(offsets, cell.double()[frames[i]])
    diff = (positions[j].double() - positions[i].double() + shifts).to(positions.dtype)
    return (
        indices,
        torch.cat((offsets, -offsets))[order],
        torch.cat((shifts, -shifts))[order].to(positions.dtype),
        torch.cat((diff, -diff))[order],
        torch.cat((distance, distance))[order].to(positions.dtype),
    )
