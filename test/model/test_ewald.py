from __future__ import annotations

import math

import torch

from curator.data import properties
from curator.layer._ewald import EwaldSummation


def _sample_system():
    cell = torch.eye(3, dtype=torch.float64) * 4.0
    num_atoms = torch.tensor([2], dtype=torch.long)
    charges = torch.tensor([1.0, -1.0], dtype=torch.float64)
    return cell.reshape(1, 3, 3), num_atoms, charges


def test_reciprocal_space_energy_vanishes_for_coincident_neutral_pair():
    module = EwaldSummation(alpha=0.4)
    cell, num_atoms, charges = _sample_system()
    positions = torch.tensor(
        [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
        dtype=torch.float64,
    )

    energy = module.reciprocal_space_energy(cell, num_atoms, positions, charges)

    assert torch.allclose(energy, torch.zeros(1, dtype=torch.float64), atol=1e-12)


def test_reciprocal_space_energy_matches_structure_factor_sum():
    module = EwaldSummation(alpha=0.4)
    cell, num_atoms, charges = _sample_system()
    positions = torch.tensor(
        [[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]],
        dtype=torch.float64,
    )

    k_vec, k_sq = module.get_reciprocal_k_vectors(cell[0], module.k_cutoff)
    k_dot_r = positions @ k_vec.T
    rho_real = torch.sum(charges.unsqueeze(1) * torch.cos(k_dot_r), dim=0)
    rho_imag = torch.sum(charges.unsqueeze(1) * torch.sin(k_dot_r), dim=0)
    rho_sq = rho_real.square() + rho_imag.square()
    damping = torch.exp(-k_sq / (4.0 * module.alpha**2))
    volume = torch.abs(torch.sum(cell[0, 0] * cell[0, 1].cross(cell[0, 2], dim=-1)))
    expected = (
        EwaldSummation.CONV_FACT
        * (2.0 * math.pi / volume)
        * torch.sum(damping * rho_sq / k_sq)
    ).reshape(1)

    energy = module.reciprocal_space_energy(cell, num_atoms, positions, charges)

    assert torch.allclose(energy, expected, atol=1e-12)


def test_ewald_kernel_reproduces_forward_energy():
    module = EwaldSummation(alpha=0.4, cutoff=3.0)
    cell, num_atoms, charges = _sample_system()
    positions = torch.tensor(
        [[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]],
        dtype=torch.float64,
    )
    edge_idx = torch.tensor([[0, 1], [1, 0]], dtype=torch.long)
    edge_dist = torch.tensor([2.0, 2.0], dtype=torch.float64)
    image_idx = torch.tensor([0, 0], dtype=torch.long)

    data = {
        properties.cell: cell,
        properties.n_atoms: num_atoms,
        properties.positions: positions,
        properties.atomic_charge: charges,
        properties.edge_idx: edge_idx,
        properties.edge_dist: edge_dist,
        properties.image_idx: image_idx,
    }

    energy = module(data)
    kernel = module.get_ewald_kernel(
        cell,
        num_atoms,
        positions,
        edge_dist,
        edge_idx,
    )[0]
    kernel_energy = (0.5 * charges @ kernel @ charges).reshape(1)

    assert torch.allclose(energy, kernel_energy, atol=1e-12)


def test_reciprocal_modes_span_skew_triclinic_cell():
    cell = torch.tensor([[2.858, 0., 0.], [2.282, 3.571, 0.],
                         [-2.317, 3.534, 3.415]], dtype=torch.float64)
    k_cutoff = 4.2
    actual, _ = EwaldSummation.get_reciprocal_k_vectors(cell, k_cutoff)
    # Enumerate an independently oversized cube and recover integer indices.
    values = torch.arange(-8, 9, dtype=cell.dtype)
    modes = torch.cartesian_prod(values, values, values)
    expected = torch.linalg.solve(cell, modes.T).T * (2.0 * math.pi)
    norms = torch.linalg.vector_norm(expected, dim=1)
    torch.testing.assert_close(actual, expected[(norms > 0) & (norms <= k_cutoff)])


def test_charged_periodic_ion_with_background_and_masked_replica():
    from curator.data import BatchNeighborList
    length = 10.
    charge = torch.tensor([1., 0.], dtype=torch.float64, requires_grad=True)
    expected = -2.837297479 * EwaldSummation.CONV_FACT / (2.0 * length)
    for alpha in (.2, .4):
        module = EwaldSummation(alpha=alpha, neutralizing_background=True)
        data = BatchNeighborList(module.cutoff, neighbor_list="Torch", return_distance=True)({
            properties.positions: torch.zeros(2, 3, dtype=charge.dtype),
            properties.cell: torch.eye(3, dtype=charge.dtype).repeat(2, 1, 1) * length,
            properties.n_atoms: torch.tensor([1, 1]),
            properties.image_idx: torch.tensor([0, 1]),
            properties.atomic_charge: charge,
            "graph_mask": torch.tensor([True, False]),
        })
        data[properties.cell][1].zero_()
        data[properties.cell].requires_grad_()
        energy = module(data)
        torch.testing.assert_close(energy, charge.new_tensor([expected, 0.]), atol=8e-9, rtol=0)
        kernels = module.get_ewald_kernel(
            data[properties.cell], data[properties.n_atoms], data[properties.positions],
            data[properties.edge_dist], data[properties.edge_idx], data["graph_mask"],
        )
        torch.testing.assert_close(torch.stack(kernels).flatten() * .5, energy)
        dq, dc = torch.autograd.grad(energy.sum(), (charge, data[properties.cell]))
        torch.testing.assert_close(dq, 2 * energy)
        assert dc.isfinite().all() and not dc[1].count_nonzero()
