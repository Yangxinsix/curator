from torch import nn
import torch
from curator.data import properties
from typing import List, Optional
import math
try:
    from torch_scatter import scatter_add
except ImportError:
    from curator.utils import scatter_add
from scipy import constants


def _active_nodes(data: properties.Type) -> Optional[torch.Tensor]:
    """A masked replica can contain atoms even when its graph is inactive."""
    mask = data.get("node_mask")
    if "graph_mask" in data:
        active = data["graph_mask"][data[properties.image_idx]]
        mask = active if mask is None else mask & active
    return mask


class EwaldSummation(nn.Module):
    """
    Three-dimensional Ewald energy for fixed point charges, in eV.
    Set ``neutralizing_background=True`` for a charged periodic cell with a
    uniform compensating background. Older Curator models omit this term.
    """
    __constants__ = ["CONV_FACT"]
    CONV_FACT = 1e10 * constants.e / (4 * math.pi * constants.epsilon_0)        # convert units to eV
    def __init__(
        self,
        cutoff=None,
        k_cutoff=None,
        alpha=0.4,
        acc_factor=12.0,
        neutralizing_background: bool = False,
        *args,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.acc_factor = acc_factor
        self.accf = math.sqrt(math.log(10**acc_factor))
        self.alpha = alpha
        self.cutoff = cutoff or self.accf / self.alpha
        self.k_cutoff = float(k_cutoff or 2 * self.alpha * self.accf)
        self.neutralizing_background = neutralizing_background

    def __setstate__(self, state):
        super().__setstate__(state)
        if not hasattr(self, "neutralizing_background"):
            self.neutralizing_background = False

    def forward(self, data: properties.Type, ewald_kernel: Optional[torch.Tensor] = None) -> torch.Tensor:
        if properties.cell not in data:
            raise ValueError("Ewald summation requires a periodic cell for each system")
        edge_dist = data[properties.edge_dist]
        edge_idx = data[properties.edge_idx]
        charges = data[properties.atomic_charge]
        positions = data[properties.positions]
        counts = data[properties.n_atoms]
        mask = edge_dist < self.cutoff
        if "edge_mask" in data:
            mask = mask & data["edge_mask"]
        active = _active_nodes(data)
        if active is not None:
            charges = torch.where(active, charges, 0.0)
            positions = torch.where(active[:, None], positions, 0.0)
            mask = mask & active[edge_idx[:, 0]] & active[edge_idx[:, 1]]

        real = self.real_space_energy(edge_dist, edge_idx, charges, mask)
        reciprocal = self.reciprocal_space_energy(
            data[properties.cell], counts, positions, charges, data.get("graph_mask")
        )
        local = scatter_add(real + self.self_energy(charges), data[properties.image_idx],
                            dim=0, dim_size=counts.numel())
        if self.neutralizing_background:
            valid = counts > 0
            if "graph_mask" in data:
                valid = valid & data["graph_mask"]
            local = local + self.background_energy(data[properties.cell], data[properties.image_idx],
                                                   charges, valid)
        return local + reciprocal

    def background_energy(
        self, cell: torch.Tensor, image_idx: torch.Tensor, atomic_charges: torch.Tensor,
        valid: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Uniform background for each active cell with the zero mode omitted."""
        cell = cell.reshape(-1, 3, 3)
        if not self.neutralizing_background:
            return cell.new_zeros(cell.shape[0])
        if valid is not None:
            eye = torch.eye(3, dtype=cell.dtype, device=cell.device)
            cell = torch.where(valid[:, None, None], cell, eye)
        volume = torch.linalg.det(cell).abs()
        total = scatter_add(atomic_charges, image_idx, dim=0, dim_size=cell.shape[0])
        if valid is not None:
            total = torch.where(valid, total, 0.0)
        return -math.pi * self.CONV_FACT * total.square() / (2.0 * self.alpha**2 * volume)

    def _screened_inverse(self, distances: torch.Tensor, mask: Optional[torch.Tensor]) -> torch.Tensor:
        # Dummy self edges can be exactly zero. Mask before division, since
        # masking an infinite result afterwards still poisons the backward pass.
        if mask is not None:
            distances = torch.where(mask, distances, 1.0)
        screened = torch.erfc(self.alpha * distances) / distances
        return screened if mask is None else torch.where(mask, screened, 0.0)

    def real_space_energy(
        self,
        edge_dist,
        edge_idx,
        atomic_charges,
        mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Compute the real-space (short-range) part of the Ewald sum:

            E_real = (1/2) sum_{i != j} sum_{n in images} 
                       q_i q_j erfc(alpha * r_nij) / r_nij

        Neighbor list is obtained from elsewhere
        """
        dist = self._screened_inverse(edge_dist, mask)
        E_real = atomic_charges[edge_idx[:, 0]] * atomic_charges[edge_idx[:, 1]] * dist
        E_real = 1 / 2 * scatter_add(
            E_real,
            edge_idx[:, 0],
            dim=0,
            out=torch.zeros_like(atomic_charges),
        )     # double counted

        return E_real * self.CONV_FACT

    @staticmethod
    def _prefactor(cell: torch.Tensor) -> torch.Tensor:
        volume = (cell[0] * cell[1].cross(cell[2], dim=-1)).sum().abs()
        if not bool(torch.isfinite(volume) & (volume > 0)):
            raise ValueError("Ewald summation requires a finite, nonsingular periodic cell")
        return 2.0 * math.pi / volume

    def reciprocal_space_energy(
        self, 
        cell,
        num_atoms,
        positions,
        atomic_charges,
        graph_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Perform the reciprocal space summation. The calculation is based on:
        E_recip = 2 * pi / V * sum_{k != 0} exp(-k^2 / (4 alpha^2)) * |rho(k)|^2 / k^2
        where
        rho(k) = sum_{j=1,N} q_j exp(-i k.r_j)

        Returns one reciprocal-space energy per structure in the batch.
        """
        cell = cell.reshape(-1, 3, 3)
        offset = 0
        E_recip_list: List[torch.Tensor] = []
        for i in range(num_atoms.numel()):
            n = int(num_atoms[i].item())
            start = offset
            offset += n
            # Advance over masked replicas but never divide by their volume
            # or invert their cells. Empty bucket slots have no atoms at all.
            if n == 0 or (graph_mask is not None and not bool(graph_mask[i])):
                E_recip_list.append(positions.new_zeros(()))
                continue
            c = cell[i]
            p = self._prefactor(c)
            pos = positions[start:offset]
            q = atomic_charges[start:offset]

            # calculate structure factor: rho(k) = sum_j q_j exp(i k dot r_j)
            k_vec, k_sq = self.get_reciprocal_k_vectors(c, self.k_cutoff)   # (M,3), (M,)
            if k_sq.numel() == 0:
                E_recip_list.append(pos.new_zeros(()))
                continue

            k_dot_r = pos @ k_vec.T
            rho_real = torch.sum(q.unsqueeze(1) * torch.cos(k_dot_r), dim=0)
            rho_imag = torch.sum(q.unsqueeze(1) * torch.sin(k_dot_r), dim=0)
            rho_sq = rho_real.square() + rho_imag.square()

            # Damping factor exp(-k^2/(4 alpha^2))
            damping  = torch.exp(- k_sq / (4.0 * self.alpha ** 2))          # (M,)
            E_recip_list.append(torch.sum(damping * rho_sq / k_sq) * p)

        E_recip = torch.stack(E_recip_list)
        return E_recip * self.CONV_FACT
    
    def self_energy(self, atomic_charges) -> torch.Tensor: 
        """
        Self-energy correction:

            E_self = - (alpha / sqrt(pi)) * sum_i q_i^2

        We subtract this once, because in the splitting approach each charge interacts
        with its own Gaussian screening cloud.
        """
        sum_q_sq = atomic_charges ** 2
        E_self = - self.alpha / math.sqrt(math.pi) * sum_q_sq

        return E_self * self.CONV_FACT

    def get_ewald_kernel(
        self,
        cell,
        num_atoms,
        positions,
        edge_dist,
        edge_idx,
        graph_mask: Optional[torch.Tensor] = None,
        edge_mask: Optional[torch.Tensor] = None,
    ):
        """
        Return one per-structure kernel K in eV such that 0.5 * q^T K q
        reproduces the Ewald energy for that structure.
        """
        # reciprocal part
        cell = cell.reshape(-1, 3, 3)
        offset = 0
        kernel_list = []
        for i in range(num_atoms.numel()):
            n = int(num_atoms[i].item())
            if n == 0 or (graph_mask is not None and not bool(graph_mask[i])):
                kernel_list.append(edge_dist.new_zeros((n, n)))
                offset += n
                continue
            c = cell[i]
            p = self._prefactor(c)
            pos = positions[offset:offset+n]
            local_mask = (edge_idx[:, 0] >= offset) & (edge_idx[:, 0] < offset + n)
            if edge_mask is not None:
                local_mask = local_mask & edge_mask
            local_edges = edge_idx[local_mask] - offset
            distances = edge_dist[local_mask]
            local_dist = self._screened_inverse(distances, distances < self.cutoff)

            # real part
            real_per_image = torch.zeros((n, n), dtype=edge_dist.dtype, device=edge_dist.device)
            if local_edges.numel() > 0:
                real_per_image.index_put_(
                    (local_edges[:, 0], local_edges[:, 1]),
                    local_dist,
                    accumulate=True,
                )
            offset += n

            # calculate structure factor: rho(k) = sum_j q_j exp(i k dot r_j)
            k_vec, k_sq = self.get_reciprocal_k_vectors(c, self.k_cutoff)   # (M,3), (M,)
            if k_sq.numel() == 0:
                recip_per_image = torch.zeros((n, n), dtype=edge_dist.dtype, device=edge_dist.device)
            else:
                k_dot_r = pos @ k_vec.T
                phase_diff = k_dot_r.unsqueeze(1) - k_dot_r.unsqueeze(0)

                # 0.5 * q^T K q uses a pair kernel, so the reciprocal prefactor is doubled here.
                damping = torch.exp(- k_sq / (4.0 * self.alpha ** 2)).view(1, 1, -1)
                recip_per_image = 2.0 * p * torch.sum(
                    damping * torch.cos(phase_diff) / k_sq.view(1, 1, -1),
                    dim=-1,
                )

            # add up self part
            kernel_matrix = real_per_image + recip_per_image + torch.eye(
                n,
                dtype=edge_dist.dtype,
                device=edge_dist.device,
            ) * (-2.0 * self.alpha / math.sqrt(math.pi))
            if self.neutralizing_background:
                # 0.5 q.T @ K_bg @ q = -pi Q^2 / (2 alpha^2 V).
                kernel_matrix = kernel_matrix - p / (2.0 * self.alpha**2)
            kernel_list.append(kernel_matrix * self.CONV_FACT)

        return kernel_list

    @staticmethod
    def get_reciprocal_k_vectors(cell: torch.Tensor, k_cut: float):
        """
        Generate all reciprocal vectors k = n @ B such that |k| <= k_cut.
        
        Parameters
        ----------
        cell : torch.Tensor, shape (3, 3)
            Real space lattice matrix.
        k_cut : float
            Cutoff for |k|.

        Returns
        -------
        k_vectors : torch.Tensor, shape (M, 3)
            Valid reciprocal vectors where |k| <= k_cut and k != 0.
        k_sq : torch.Tensor, shape (M,)
            Squared magnitudes of the returned k_vectors.
        """

        # With lattice vectors as rows, n_i = a_i dot k / (2 pi).
        # This bound keeps all modes even for strongly skew cells.
        recip_cell = 2.0 * math.pi * torch.linalg.inv(cell).T
        n_range_list = torch.ceil(k_cut * torch.linalg.vector_norm(cell, dim=1) / (2.0 * math.pi)).long()
        n_range = [torch.arange(-n, n + 1, device=cell.device, dtype=cell.dtype) for n in n_range_list]

        # 2. Build integer grid: n_x, n_y, n_z in [-n_max, ..., n_max]
        nx, ny, nz = torch.meshgrid(n_range, indexing='ij')
        nx_flat = nx.flatten()  # shape (N^3,)
        ny_flat = ny.flatten()
        nz_flat = nz.flatten()

        # 3. Convert (n_x, n_y, n_z) -> k = n @ B
        n_xyz = torch.stack([nx_flat, ny_flat, nz_flat], dim=1)  # (N^3, 3)
        k_matrix = n_xyz @ recip_cell

        # 4. Compute squared magnitude and filter by k_cut and exclude k=0
        k_sq_full = (k_matrix**2).sum(dim=1)
        mask = (k_sq_full <= k_cut**2) & (k_sq_full > 0)  # exclude zero
        k_vectors = k_matrix[mask]
        k_sq = k_sq_full[mask]

        return k_vectors, k_sq
