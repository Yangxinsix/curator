"""Common geometry and readout handling for strictly local descriptors."""
import torch

from curator.data import properties as p


def descriptor_edges(data: p.Type) -> torch.Tensor:
    # The evaluators treat exact zero as inactive and mask it before the
    # radial division. The original edge tensor stays available to GradientOutput.
    diff = data[p.edge_diff]
    if "edge_mask" in data:
        diff = torch.where(data["edge_mask"][:, None], diff, 0.)
    return diff


def descriptor_outputs(
    data: p.Type, atomic: torch.Tensor, features: torch.Tensor,
    embedding: torch.Tensor | None = None,
) -> p.Type:
    """Sum local centers only. Ghost and dummy atoms must not add an energy bias."""
    count = atomic.shape[0]
    images = data.get(p.image_idx)
    graphs = data[p.n_atoms].numel()
    if images is None:
        if graphs != 1:
            raise ValueError("image_idx is required for batched descriptors")
        images = torch.zeros(count, dtype=torch.long, device=atomic.device)
    else:
        images = images[:count]
    if "node_mask" in data:
        mask = data["node_mask"][:count]
        atomic = torch.where(mask, atomic, 0.)
        features = torch.where(mask[:, None], features, 0.)
        if embedding is not None:
            embedding = torch.where(mask[:, None], embedding, 0.)

    data[p.image_idx] = images
    data[p.atomic_energy] = atomic
    data[p.energy] = atomic.new_zeros((graphs,)).index_add_(0, images, atomic)
    data[p.node_feat] = features
    data[p.node_embedding] = features if embedding is None else embedding
    return data
