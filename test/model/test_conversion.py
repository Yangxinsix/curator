"""Offline checks for model conversions exposed at the historical import path."""

import pickle
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from curator.model import conversion


def test_mace_conversion_uses_package_loader_and_selected_head(tmp_path, monkeypatch):
    official = SimpleNamespace(heads=["first", "second"])

    def load(path, *, device):
        assert path == "source.model" and device == "cpu"
        return official

    def build(source, domains, *, mode):
        assert source is official and domains == {"0": 1} and mode == "single"
        return nn.Linear(2, 1)

    monkeypatch.setattr(conversion, "_load_official_mace_model", load)
    monkeypatch.setattr(conversion, "_build_curator_mace_model", build)
    output = tmp_path / "converted.pt"
    conversion.convert_mace_to_curator("source.model", output, head="second", device="cpu")
    assert isinstance(torch.load(output, map_location="cpu", weights_only=False), nn.Linear)


def test_nequip_conversion_uses_package_loader_and_constructor(monkeypatch):
    official = SimpleNamespace(model=SimpleNamespace(func=nn.Identity()))

    def load(path, *, compile_mode):
        assert path == "source.nequip" and compile_mode == "eager"
        return official

    def convert(source):
        assert source is official
        return conversion._unwrap_official_nequip_model(source)[1]

    monkeypatch.setattr(conversion, "_load_official_nequip_saved_model", load)
    monkeypatch.setattr(conversion, "create_model_from_nequip", convert)
    assert conversion.load_official_nequip_as_curator("source.nequip") is official.model.func


def test_old_mace_readout_pickle_selects_and_reshapes_one_head():
    # A protocol 0 GLOBAL preserves the name used before conversion became a package.
    load = pickle.loads(b"ccurator.model.conversion\n_load_official_mace_energy_head\n.")
    source, target = nn.Module(), nn.Module()
    source.linear = nn.Linear(2, 2, bias=False)
    target.linear = nn.Linear(2, 1, bias=False)
    with torch.no_grad():
        source.linear.weight.copy_(torch.tensor([[1., 2.], [3., 4.]]))
    load(SimpleNamespace(readouts=[target]), SimpleNamespace(readouts=[source]),
         head_idx=1, num_mace_heads=2, mlp_count_irreps=0)
    torch.testing.assert_close(target.linear.weight, torch.tensor([[2., 4.]]))
    with pytest.raises(ValueError, match="missing required tensors"):
        conversion._load_external_mapping(
            target, source.state_dict(), label="readout", required_prefixes=["linear.weight"],
        )
