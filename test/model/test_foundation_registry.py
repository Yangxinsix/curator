"""Offline adapter contracts. No model downloads or optional runtimes required."""
import json

import pytest
import torch
from ase.calculators.emt import EMT

from curator.model.adapter import (
    ASECalculatorAdapter, format_external_model_spec, is_external_model_spec,
    parse_external_model_spec, registered_adapter_schemes,
)
from curator.model.foundation import list_foundation_models


def test_optional_schemes_and_registry(tmp_path):
    known = registered_adapter_schemes()
    assert {"nequip", "nequip_net", "allegro", "mace", "matgl",
            "eqv2", "orb", "sevennet", "mattersim"} <= set(known)
    for scheme in known:
        spec = f"{scheme}:local-model?adapter=none&version=0.1"
        assert is_external_model_spec(spec)
        assert format_external_model_spec(parse_external_model_spec(spec)) == spec
    result = list_foundation_models(backend="mace", require={"energy": True}, out=str(tmp_path))
    assert result["num_candidates"] > 0
    assert result["num_rejected"] > 0
    persisted = json.loads((tmp_path / "foundation_model_candidates.json").read_text())
    assert persisted["candidates"] == result["candidates"]
    assert all(item["backend"] == "mace" for item in result["candidates"])


def test_ase_adapter_honors_outputs_and_batch():
    data = {
        "atomic_numbers": torch.tensor([29, 29, 29]),
        "positions": torch.tensor([[0., 0., 0.], [2.4, 0., 0.], [0., 0., 0.]], dtype=torch.double),
        "n_atoms": torch.tensor([2, 1]),
        "pbc": torch.zeros(2, 3, dtype=torch.bool),
    }
    result = ASECalculatorAdapter(EMT(), model_outputs=["energy", "forces"])(data)
    assert result["energy"].shape == (2,)
    assert result["forces"].dtype == torch.double
    torch.testing.assert_close(result["forces"][0], -result["forces"][1])
    assert result["forces"][2].norm() == pytest.approx(0.)
    assert "stress" not in result


def test_matgl_aliases_allow_local_overrides(tmp_path, monkeypatch):
    from curator.model.adapter.matgl import _matgl_resource
    monkeypatch.chdir(tmp_path)
    assert _matgl_resource("M3GNet") == "M3GNet-PES-MatPES-PBE-2025.2"
    assert _matgl_resource("custom-model") == "custom-model"
    (tmp_path / "M3GNet").mkdir()
    assert _matgl_resource("M3GNet") == "M3GNet"


def test_ase_missing_stress_cannot_echo_reference_labels():
    from ase.calculators.calculator import Calculator

    batch = {
        "atomic_numbers": torch.tensor([29]),
        "positions": torch.zeros((1, 3)),
        "n_atoms": torch.tensor([1]),
        "pbc": torch.zeros((1, 3), dtype=torch.bool),
        "stress": torch.ones((1, 6)),
    }
    assert "stress" not in ASECalculatorAdapter(Calculator(), model_outputs=["stress"])(batch.copy())

    class BrokenCalculator(Calculator):
        def get_stress(self, atoms=None):
            raise RuntimeError("backend failure")

    with pytest.raises(RuntimeError, match="backend failure"):
        ASECalculatorAdapter(BrokenCalculator(), model_outputs=["stress"])(batch)


def test_foundation_discovery_keeps_provider_overrides_and_fallback(monkeypatch):
    from io import BytesIO

    from curator.model import foundation

    def listing(url, timeout):
        assert timeout == 7
        if "matgl" in url:
            return BytesIO(b'[{"type":"dir","name":"example-PES"}]')
        if "orb-models" in url:
            return BytesIO(b"`orb-example`")
        assert url == "https://www.nequip.net/models"
        return BytesIO(b"mir-group/NequIP-Tutorial mir-group/NequIP-Test mir-group/Allegro-Test")

    monkeypatch.setattr(foundation, "urlopen", listing)
    monkeypatch.setattr(foundation, "_discover_hf_matgl_entries", lambda limit: ([], ["fallback"]))
    monkeypatch.setattr(foundation, "_discover_hf_eqv2_entries", lambda limit: ([], []))
    monkeypatch.setattr(foundation, "_discover_hf_nequip_entries", lambda limit: ([], []))
    result = foundation.list_foundation_models(
        include_builtin=False, include_dynamic=True, discovery_timeout_sec=7, discovery_limit=1,
    )
    assert [row["id"] for row in result["candidates"]] == [
        "matgl:example-PES", "orb:orb-example", "nequip:nequip-test", "allegro:allegro-test",
    ]
    assert result["warnings"] == ["fallback"]


def test_fetch_registry_alias_uses_patched_loader_and_local_hash(tmp_path, monkeypatch):
    import hashlib
    from types import SimpleNamespace

    from curator.model import foundation

    local = tmp_path / "example.model"
    local.write_bytes(b"example")
    registry = tmp_path / "registry.json"
    registry.write_text(json.dumps({"models": {"test": {"adapter_spec": f"mace:{local}", "aliases": ["alias"]}}}))

    def load(spec, device):
        assert spec == f"mace:{local}" and device == "cpu"
        return SimpleNamespace(model_outputs=["energy", "forces", "stress"], species=["Cu"], cutoff=4.2)

    monkeypatch.setattr(foundation, "load_external_model", load)
    result = foundation.fetch_model(
        "alias", registry_path=str(registry), out=str(tmp_path), elements=["29"], hash_resource=True, probe=True,
    )
    assert result["ok"] and result["status"] == "ready"
    assert result["probe"]["cutoff"] == 4.2
    assert result["resource"]["sha256"] == hashlib.sha256(local.read_bytes()).hexdigest()
    assert result["alias_used"] == "alias"


def test_matgl_calculator_registry_is_inference_only(tmp_path):
    from curator.model.foundation import fetch_model

    options = {"download": False, "out": str(tmp_path)}
    native = fetch_model("matgl:TensorNet", require={"finetune": True}, **options)
    assert native["ok"] and not native["capabilities"]["stress"]
    ase = fetch_model("matgl:TensorNet?as_calculator=true", require={"finetune": True}, **options)
    assert not ase["ok"] and ase["status"] == "unsupported_requirement"
    assert ase["capabilities"]["stress"] and not ase["capabilities"]["features"]
    energy = fetch_model("matgl:TensorNet?as_calculator=true&calc_forces=false&calc_stresses=false", **options)
    assert not energy["capabilities"]["forces"] and not energy["capabilities"]["stress"]
