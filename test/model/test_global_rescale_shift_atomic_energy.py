import torch

from curator.data import properties
from curator.data.properties import HeadConfig
from curator.layer import GlobalRescaleShift


def _energy_head() -> HeadConfig:
    return HeadConfig(
        key=properties.energy,
        is_atomwise=True,
        reduction="sum",
        atomwise_key=properties.atomic_energy,
        write_atomwise=False,
        dim=1,
        scale_by=2.0,
        shift_by=1.5,
        atomwise_shift=False,
        atomwise_normalization=True,
    )


def test_global_rescale_shift_prefers_atomic_energy_and_syncs_energy():
    module = GlobalRescaleShift(heads=[_energy_head()]).eval()
    data = {
        properties.atomic_energy: torch.tensor([1.0, 2.0, 3.0]),
        properties.energy: torch.tensor([999.0]),
        properties.Z: torch.tensor([3, 3, 8], dtype=torch.long),
        properties.image_idx: torch.tensor([0, 0, 0], dtype=torch.long),
        properties.n_atoms: torch.tensor([3], dtype=torch.long),
    }

    scaled = module.scale(data, force_process=True)
    assert torch.allclose(scaled[properties.atomic_energy], torch.tensor([3.5, 5.5, 7.5]))
    assert torch.allclose(scaled[properties.energy], torch.tensor([16.5]))

    unscaled = module.unscale(scaled, force_process=True)
    assert torch.allclose(unscaled[properties.atomic_energy], torch.tensor([1.0, 2.0, 3.0]))
    assert torch.allclose(unscaled[properties.energy], torch.tensor([6.0]))


def test_global_rescale_shift_falls_back_to_energy_when_atomic_energy_is_absent():
    module = GlobalRescaleShift(heads=[_energy_head()]).eval()
    data = {
        properties.energy: torch.tensor([6.0]),
        properties.Z: torch.tensor([3, 3, 8], dtype=torch.long),
        properties.n_atoms: torch.tensor([3], dtype=torch.long),
    }

    scaled = module.scale(data, force_process=True)
    assert torch.allclose(scaled[properties.energy], torch.tensor([16.5]))

    unscaled = module.unscale(scaled, force_process=True)
    assert torch.allclose(unscaled[properties.energy], torch.tensor([6.0]))
