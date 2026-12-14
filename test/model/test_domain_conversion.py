"""Domain transforms must remain resolvable from old configs and checkpoints."""

import pickle

import pytest
import torch
from hydra.utils import get_class, get_method

from curator import model
from curator.data import properties as p
from curator.data.properties import HeadConfig
from curator.layer import GlobalRescaleShift, PairwiseDistance
from curator.model import checkpoint_upgrade, conversion, multi_domain


def _potential():
    head = HeadConfig(key=p.energy, is_atomwise=True, atomwise_key=p.atomic_energy,
                      reduction="sum", shift_by=0.25, scale_by=1.1)
    return model.NeuralNetworkPotential(
        model.Painn(num_features=4, num_interactions=1, num_basis=3, cutoff=3.),
        input_modules=[PairwiseDistance(compute_distance_from_R=True)],
        output_modules=[GlobalRescaleShift([head])],
    ).eval()


@pytest.mark.parametrize("operation", [
    "single_to_multi_domain", "multi_to_single_domain", "multi_to_selected_domains",
])
def test_existing_hydra_targets_and_pickle_globals(operation):
    name = "convert_" + operation
    transform = getattr(multi_domain, name)
    assert conversion.get_model_transform_registry()[operation] is transform
    assert get_method(f"curator.model.{name}") is transform
    assert get_method(f"curator.model.conversion.{name}") is transform
    # Protocol 0 encodes a global by module and name. New pickles use multi_domain.
    assert pickle.loads(f"ccurator.model.conversion\n{name}\n.".encode()) is transform


def test_domain_selection_preserves_readouts_and_calibration():
    single = _potential()
    multi = model.align_model_domains(single, ["4", "0", "8"])
    data = {
        p.positions: torch.tensor([[0., 0., 0.], [1., 0., 0.]]),
        p.edge_idx: torch.tensor([[0, 1], [1, 0]]),
        p.Z: torch.tensor([1, 8]),
        p.n_atoms: torch.tensor([2]),
        p.image_idx: torch.tensor([0, 0]),
    }
    torch.testing.assert_close(multi(data, force_domain=4)[p.energy], single(data)[p.energy])
    with torch.no_grad():
        multi.output_modules[0].domain_modules["0"].shifts[0].shift.add_(1.)
        next(multi.representation.readout.domain_modules["8"].parameters()).add_(1.)

    # Integers select by position. An exact string key wins over index lookup.
    for selector, key in [(0, 4), ("0", 0), ("last", 8)]:
        selected = conversion.apply_model_transform(
            multi, {"type": "multi_to_single_domain", "domain": selector},
        )
        assert type(selected) is model.NeuralNetworkPotential
        assert not selected.training
        torch.testing.assert_close(selected(data)[p.energy], multi(data, force_domain=key)[p.energy])

    subset = model.convert_multi_to_selected_domains(multi, domains=[0, "4", "last"])
    assert list(subset.representation.readout.domain_modules) == ["4", "8"]
    assert list(subset.output_modules[0].domain_modules) == ["4", "8"]
    assert list(multi.representation.readout.domain_modules) == ["4", "0", "8"]
    with pytest.raises(ValueError, match="not found"):
        model.convert_multi_to_selected_domains(multi, domains=["missing"])


def test_upgrade_retains_legacy_pickle_metadata_and_module_paths(tmp_path):
    assert get_class("curator.model.painn.PainnModel") is model.Painn
    assert get_class("curator.model.nequip.NequipModel") is model.Nequip
    checkpoint_upgrade._register_legacy_outputspec()
    old_spec = pickle.loads(b"ccurator.layer._atomwise_nn\nOutputSpec\n.")(p.energy)
    path = tmp_path / "model.pt"
    original = _potential()
    torch.save({"model": original, "metadata": old_spec}, path)
    upgraded = checkpoint_upgrade.upgrade_checkpoint(path)
    payload = torch.load(upgraded, map_location="cpu", weights_only=False)
    assert payload["metadata"].key == p.energy
    assert type(payload["model"]) is get_class("curator.model.multi_domain.MultiDomainPotential")
    restored = model.convert_multi_to_single_domain(payload["model"])
    torch.testing.assert_close(restored.state_dict(), original.state_dict(), atol=0., rtol=0.)
