"""Hessian labels occupy every structure's real atom span, even when absent."""

import pytest
import torch

from curator.data import AtomsData, collate_atoms_data, properties as p
from curator.data.atoms_data import atoms_data_from_dict


def sample(n, targets, layout):
    atoms = {p.n_atoms: torch.tensor([n])}
    if layout == "targets":
        return AtomsData(atoms, targets, "default")
    if layout == "flat":
        return {**atoms, **targets}
    return atoms_data_from_dict({**atoms, **targets}, task="default")


@pytest.mark.parametrize("layout", ["targets", "flat", "reader"])
@pytest.mark.parametrize("key", [p.energy_hessian, "teacher_" + p.energy_hessian])
def test_missing_hessian_uses_actual_atom_span(layout, key):
    first = torch.ones(2, 3, 2, 3, dtype=torch.float64)
    last = first.new_full((1, 3, 1, 3), 2.)
    samples = [sample(2, {key: first}, layout), sample(3, {}, layout), sample(1, {key: last}, layout)]
    batch = collate_atoms_data(samples)
    expected = first.new_zeros(6, 3, 6, 3)
    expected[:2, :, :2, :] = first
    expected[5:, :, 5:, :] = last
    torch.testing.assert_close(batch[key], expected)
    assert batch[key] is batch["targets"][key]
    assert batch["masks"][key].tolist() == [True, False, True]
    assert key in samples[0] and key not in samples[1]


@pytest.mark.parametrize("prefix", ["", "teacher_"])
def test_projected_targets_and_probes_keep_independent_masks(prefix):
    projected = prefix + p.energy_hessian_projected
    probes = prefix + p.energy_hessian_probe_vectors
    vectors = torch.arange(24, dtype=torch.float64).reshape(4, 2, 3)
    batch = collate_atoms_data([
        sample(1, {probes: vectors[:, :1]}, "reader"),
        sample(2, {projected: 2 * vectors, probes: vectors}, "targets"),
        sample(3, {}, "flat"),
    ])
    expected = vectors.new_zeros(4, 6, 3)
    expected[:, 1:3] = 2 * vectors
    torch.testing.assert_close(batch[projected], expected)
    expected[:, :1] = vectors[:, :1]
    expected[:, 1:3] = vectors
    torch.testing.assert_close(batch[probes], expected)
    for key in (projected, probes):
        assert batch[key] is batch["targets"][key]
    assert batch["masks"][projected].tolist() == [False, True, False]
    assert batch["masks"][probes].tolist() == [True, True, False]
