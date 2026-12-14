import torch
from curator.data import properties
from ._pairwise_distance import _image_displacements

class Strain(torch.nn.Module):
    """
    copied from schnetpack with a little revision.
    see https://github.com/atomistic-machine-learning/schnetpack/blob/master/src/schnetpack/atomistic/response.py
    """
    def forward(self, data: properties.Type) -> properties.Type:
        cell = data[properties.cell].view(-1, 3, 3)
        strain = torch.zeros_like(cell).requires_grad_()
        data[properties.strain] = strain
        strain = strain.transpose(1, 2)

        # strain cell
        cell = cell + torch.matmul(cell, strain)
        data[properties.cell] = cell.view(-1, 3)

        if (properties.edge_diff in data and properties.cell_shift not in data
                and properties.cell_displacements not in data and properties.edge_idx in data):
            pos, edge = data[properties.positions], data[properties.edge_idx]
            _image_displacements(data, pos[edge[:, 1]] - pos[edge[:, 0]])

        # strain positions
        image_idx = data[properties.image_idx]
        strain_i = strain[image_idx]                                                  # strain on atom
        data[properties.positions] = data[properties.positions] + torch.matmul(
            data[properties.positions][:, None, :], strain_i
        ).squeeze(1)

        # Integer images are unchanged. PairwiseDistance will combine them
        # with the strained cell if no Cartesian translations were stored.
        if properties.cell_displacements in data:
            idx_i = data[properties.edge_idx][:, 0]
            strain_ij = strain_i[idx_i]
            data[properties.cell_displacements] = data[properties.cell_displacements] + torch.matmul(
                data[properties.cell_displacements][:, None, :], strain_ij
            ).squeeze(1)

        return data
