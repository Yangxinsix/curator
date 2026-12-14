from __future__ import annotations

import math

import pytest
import torch

from curator.data import properties
from curator.layer import PairRepulsionEnergy, ZBLBasis


def _sample_pair_data():
    return {
        properties.edge_idx: torch.tensor([[0, 1], [1, 0]], dtype=torch.long),
        properties.edge_dist: torch.tensor([1.2, 1.2], dtype=torch.float64),
        properties.atomic_types: torch.tensor([0, 1], dtype=torch.long),
        properties.image_idx: torch.tensor([0, 0], dtype=torch.long),
        properties.n_atoms: torch.tensor([2], dtype=torch.long),
    }


def test_pair_repulsion_energy_matches_nequip_zbl_parameterization():
    module = PairRepulsionEnergy(
        pair_fn=ZBLBasis(
            p=6,
            screening_exponent=0.23,
            screening_length=0.46850,
            phi_coefficients=(0.18175, 0.50986, 0.28022, 0.02817),
            phi_exponents=(3.19980, 0.94229, 0.40290, 0.20162),
            energy_prefactor=3.25,
            cutoff=4.0,
            cutoff_by_species=False,
            scatter_to="center",
        ),
        atomic_numbers=torch.tensor([3, 8], dtype=torch.long),
    )

    result = module(_sample_pair_data())

    assert properties.energy in result
    distance = 1.2
    screening = (3**0.23 + 8**0.23) * distance / 0.46850
    phi = sum(
        c * math.exp(-a * screening)
        for c, a in zip(
            (0.18175, 0.50986, 0.28022, 0.02817),
            (3.19980, 0.94229, 0.40290, 0.20162),
        )
    )
    u = distance / 4.0
    envelope = 1 - 28 * u**6 + 48 * u**7 - 21 * u**8
    directed_pair = 3.25 * 3 * 8 / distance * phi * envelope
    assert result[properties.energy].item() == pytest.approx(2 * directed_pair)

    data = _sample_pair_data()
    data[properties.edge_dist].fill_(4.0)
    assert module(data)[properties.energy].item() == 0.0
