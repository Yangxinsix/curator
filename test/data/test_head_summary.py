import pytest
from omegaconf import OmegaConf

from curator.data import properties as p
from curator.data.datamodule import AtomsDataModule
from curator.layer import GlobalRescaleShift


@pytest.mark.parametrize("override", [False, True])
def test_calibration_summary_matches_configured_heads(override):
    heads = OmegaConf.create([
        {"key": "energy", "scale_by": 2.5, "shift_by": False},
        {"key": "custom", "scale_by": 4.0},
        "atomic_charge",
    ])
    extra = ["custom"]
    if override:
        extra.append({"key": "energy", "scale_by": 3.0, "shift_by": False})
    dm = AtomsDataModule(
        batch_size=2, heads=heads, rescale_shift_heads=extra,
        species=["H"], avg_num_neighbors=1.0, atomic_energies=None,
    )
    scale = 3.0 if override else 2.5
    layer = GlobalRescaleShift(["energy"])
    layer.setup_from_datamodule(dm)
    assert layer.get_scale(p.energy).item() == scale
    assert layer.get_scale("custom").item() == 4.0
    assert dm._heads_summary() == (
        f"energy(shift=None,scale={scale:.3f}), custom(shift=None,scale=4.000), atomic_charge"
    )


def test_single_string_head_keeps_complete_name():
    dm = AtomsDataModule(batch_size=2, heads="atomic_charge")
    assert dm._heads_summary() == "atomic_charge, energy(shift=None,scale=None)"
