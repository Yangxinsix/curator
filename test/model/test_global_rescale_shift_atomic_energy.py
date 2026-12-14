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


def test_physical_terms_and_normalized_copies_use_live_derivative_scale():
    p = properties
    layer = GlobalRescaleShift(
        heads=[_energy_head(), {"key": p.forces, "scale_by": 9.0}],
        physical_contributions=[
            dict(source="long_range", destination=p.energy, scale_like=p.energy),
            dict(source="long_forces", destination=p.forces, scale_like=p.forces),
        ],
        normalized_copies=[dict(source="mu", destination="penalty", scale_like=p.energy)],
    )
    layer.energy_derivatives = [p.forces]
    layer._derivatives_before_scale = [p.forces]
    layer.scales[0].scale.fill_(4.)
    values = {
        p.atomic_energy: torch.tensor([1., 2., 3.]),
        p.energy: torch.tensor([999.]),
        p.n_atoms: torch.tensor([3]),
        p.image_idx: torch.tensor([0, 0, 0]),
        p.forces: torch.ones(3, 3),
        "long_range": torch.tensor([8.]),
        "long_forces": torch.full((3, 3), 12.),
        "mu": torch.tensor([-2., 0., 2.]),
    }
    normalized = layer.train()(values)
    physical = layer.eval()(values)
    torch.testing.assert_close(normalized[p.energy], torch.tensor([8.]))
    torch.testing.assert_close(physical[p.energy], torch.tensor([36.5]))
    torch.testing.assert_close(physical[p.forces], torch.full((3, 3), 16.))
    torch.testing.assert_close(normalized[p.forces], torch.full((3, 3), 4.))
    torch.testing.assert_close(normalized["penalty"], values["mu"] / 4.)
    torch.testing.assert_close(normalized["penalty"], physical["penalty"])
    torch.testing.assert_close(layer.unscale(physical, force_process=True), normalized)
    torch.testing.assert_close(layer.scale(normalized, force_process=True), physical)
    torch.testing.assert_close(torch.jit.script(layer)(values), physical)


def test_old_rescale_pickles_default_to_no_corrections():
    import copy
    layer = GlobalRescaleShift(heads=[_energy_head()]).eval()
    values = {properties.energy: torch.tensor([6.]), properties.n_atoms: torch.tensor([3])}
    expected = layer(values)
    del layer._physical_contributions, layer._normalized_copies, layer.model_outputs
    torch.testing.assert_close(copy.deepcopy(layer)(values), expected)
