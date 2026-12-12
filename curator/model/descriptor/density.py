import torch


@torch.jit.script
def neighbor_density(
    edge_radial: torch.Tensor,
    edge_angular: torch.Tensor,
    center: torch.Tensor,
    num_atoms: int,
) -> torch.Tensor:
    """Sum radial-angular edge products onto their center atoms."""
    values = edge_radial.unsqueeze(-1) * edge_angular.unsqueeze(-2)
    return torch.zeros(
        (num_atoms, edge_radial.shape[1], edge_angular.shape[1]),
        dtype=values.dtype,
        device=values.device,
    ).index_add_(0, center, values)
