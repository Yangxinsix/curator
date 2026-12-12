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
