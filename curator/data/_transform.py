import abc
import math
from typing import Dict, Iterable, Optional, Tuple

import torch

from . import properties


class Transform(torch.nn.Module, metaclass=abc.ABCMeta):
    @abc.abstractmethod
    def forward(self, data: properties.Type) -> properties.Type:
        raise NotImplementedError


class UnitTransform(Transform):
    """Multiply observed fields by source-to-model unit factors before graph construction.

    Position and lattice units are shared. Supply an explicit factor for
    each independent label that needs conversion.
    """

    def __init__(self, unit_dict: Dict[str, float]) -> None:
        super().__init__()
        factors = {key: float(value) for key, value in unit_dict.items()}
        if not all(math.isfinite(value) for value in factors.values()):
            raise ValueError("Unit factors must be finite")
        length = factors.get(properties.positions, factors.get(properties.cell, 1.0))
        if length <= 0 or factors.get(properties.cell, length) != length:
            raise ValueError("positions and cell must share a positive length factor")
        if length != 1.0:
            factors[properties.positions] = factors[properties.cell] = length
        self.unit_dict = dict(sorted(factors.items()))

    def extra_repr(self) -> str:
        return repr(self.unit_dict)

    def forward(self, data: properties.Type) -> properties.Type:
        if self.unit_dict.get(properties.positions, 1.0) != 1.0 and properties.edge_idx in data:
            raise ValueError("Convert lengths before building the neighbor list")
        for key, factor in self.unit_dict.items():
            if key in data:
                if not data[key].is_floating_point():
                    raise ValueError(f"Cannot rescale a discrete field '{key}'")
                data[key] = data[key] * factor
        return data


@torch.jit.unused
def _native_masks(pairs, images, frames):
    try:
        from curator.native._neighbors import reverse_masks
    except ImportError:
        return None
    import numpy as np
    floating = images.is_floating_point()
    keep, missing = reverse_masks(
        pairs.long().contiguous().numpy(),
        images.detach().to(torch.float64 if floating else torch.long).contiguous().numpy(),
        frames.long().contiguous().numpy(), floating,
    )
    return torch.from_numpy(np.frombuffer(keep, np.bool_)), torch.from_numpy(np.frombuffer(missing, np.bool_))


def _directed_edge_masks(
    pairs: torch.Tensor, images: torch.Tensor, frames: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Look up first occurrences and reverses using exact, per-frame keys.

    Only external or explicitly reverse-completed graphs need this table.
    Hashes choose slots, never identity. Both orientations probe together
    and the smallest supplied row wins when a key appears repeatedly.
    """
    if not torch.jit.is_scripting() and pairs.device.type == "cpu":
        masks = _native_masks(pairs, images, frames)
        if masks is not None:
            return masks
    count = pairs.shape[0]
    rows = torch.arange(count, device=pairs.device)
    endpoints = torch.cat((pairs, pairs.flip(1))).long()
    signed = torch.cat((images, -images)).detach()
    if signed.is_floating_point():
        # Assign displacement ids before combining with integer keys. Casting
        # atom indices to low precision could silently merge distinct pairs.
        _, ids = torch.unique(signed, dim=0, return_inverse=True)
        signed = ids[:, None]
    keys = torch.cat((frames.repeat(2)[:, None], endpoints, signed.long()), dim=1)
    _, groups = torch.unique(keys, dim=0, return_inverse=True)
    first = rows.new_full((2 * count,), count)
    first.scatter_reduce_(0, groups[:count], rows, reduce="amin")
    keep = first[groups[:count]] == rows
    return keep, keep & (first[groups[count:]] == count)


class EnsureBidirectionalEdges(Transform):
    """Deduplicate an unpadded graph and append any missing reverse edges.

    Existing orientations retain their own registered edge fields. Generated
    reverses negate geometry and any extra antisymmetric fields. Exact integer
    images are preferred over floating point displacement comparisons.
    """

    def __init__(self, antisymmetric_fields: Optional[Iterable[str]] = None):
        super().__init__()
        self.antisymmetric_fields = {
            properties.edge_diff, properties.cell_displacements, properties.cell_shift,
            properties.edge_forces, *(antisymmetric_fields or ()),
        }

    @staticmethod
    def _frames(data, pairs):
        counts = data.get(properties.n_pairs)
        sizes = data.get(properties.n_atoms)
        if sizes is not None:
            if sizes.dtype not in (torch.long, torch.int32) or bool((sizes < 0).any()):
                raise ValueError("n_atoms must contain nonnegative integers")
            ends = sizes.to(pairs.device).long().reshape(-1).cumsum(0)
            frames = torch.bucketize(pairs.long(), ends, right=True)
            if bool((frames >= len(ends)).any()
                    | (frames[:, 0] != frames[:, 1]).any()):
                raise ValueError("Edge endpoints must belong to the same structure")
            frame = frames[:, 0]
            if counts is None:
                return frame, torch.bincount(frame, minlength=len(ends))
        if counts is None:
            counts = pairs.new_full((1,), len(pairs))
        if not torch.is_tensor(counts) or counts.dtype not in (torch.long, torch.int32):
            raise TypeError("n_pairs must be an integer tensor")
        if bool((counts < 0).any()) or int(counts.sum()) != len(pairs):
            raise ValueError("n_pairs must partition the input edges")
        groups = torch.repeat_interleave(counts.to(pairs.device).reshape(-1))
        if sizes is not None and (counts.numel() != sizes.numel() or not torch.equal(frame, groups)):
            raise ValueError("n_pairs is inconsistent with the atom partition")
        return groups.long(), counts

    def forward(self, data: properties.Type) -> properties.Type:
        if "edge_mask" in data:
            raise ValueError("Complete bidirectional edges before padding the batch")
        pairs, diff = data[properties.edge_idx], data[properties.edge_diff]
        if pairs.ndim != 2 or pairs.shape[1] != 2 or pairs.dtype not in (torch.long, torch.int32):
            raise ValueError("edge_idx must have shape [num_edges, 2] and integer indices")
        if bool((pairs < 0).any()):
            raise ValueError("Edge indices must be nonnegative")
        if diff.shape != (len(pairs), 3):
            raise ValueError("edge_diff must have shape [num_edges, 3]")
        fields = (properties._EDGE_FIELDS | self.antisymmetric_fields) & data.keys()
        for key in fields:
            value = data[key]
            if not torch.is_tensor(value) or not value.ndim or len(value) != len(pairs):
                raise ValueError(f"Edge field {key!r} must have one row per edge")
        frames, counts = self._frames(data, pairs)
        image = data.get(properties.cell_shift, data.get(properties.cell_displacements, diff))
        if image.shape != diff.shape:
            raise ValueError("Periodic edge offsets must have shape [num_edges, 3]")
        keep, missing = _directed_edge_masks(pairs, image, frames)
        edges = torch.cat((pairs[keep], pairs[missing].flip(1)))
        groups = torch.cat((frames[keep], frames[missing]))
        # Keep existing order within each frame unless a CSR pointer requires
        # contiguous rows per atom. A CSR batch uses global atom indices.
        ptr = data.get(properties.edge_ptr)
        if ptr is not None:
            if ptr.ndim != 1 or len(ptr) < 1 or bool((edges >= len(ptr) - 1).any()):
                raise ValueError("Invalid edge_ptr size for edge endpoints")
            order = torch.argsort(edges[:, 0], stable=True)
            if bool((groups[order][1:] < groups[order][:-1]).any()):
                raise ValueError("CSR batches must use global atom indices")
            centers = edges[order, 0].contiguous()
            nodes = torch.arange(len(ptr), device=centers.device)
            data[properties.edge_ptr] = torch.searchsorted(centers, nodes).to(ptr)
        else:
            order = torch.argsort(groups, stable=True)
        data[properties.edge_idx] = edges[order]
        for key in fields:
            value = data[key]
            other = value[missing]
            if key in self.antisymmetric_fields:
                other = -other
            data[key] = torch.cat((value[keep], other))[order]
        data[properties.n_pairs] = torch.bincount(groups, minlength=counts.numel()).to(counts).reshape_as(counts)
        return data
