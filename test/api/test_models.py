"""Model API tests use only small local CPU fixtures."""
import json

import numpy as np
import pytest
import torch

from curator.api import inspect_model, list_models, load_model


def _module(cutoff=4.5):
    module = torch.nn.Linear(3, 1)
    module.cutoff = cutoff
    module.model_outputs = ["energy", "forces"]
    return module


def test_offline_catalog_and_aliases(monkeypatch, tmp_path):
    from curator.model import foundation

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(foundation, "urlopen", lambda *a, **kw: pytest.fail("network access"))
    monkeypatch.setattr(foundation, "load_external_model", lambda *a, **kw: pytest.fail("model loaded"))
    listing = list_models(backend="mace", elements="Si", require={"forces": True})
    assert listing["ok"] and listing["status"] == "completed"
    assert listing["filters"]["elements"] == ["Si"]
    assert listing["num_candidates"] and all(row["backend"] == "mace" for row in listing["candidates"])
    assert listing["warnings"]
    assert list_models(backend="orb", require={"finetune": True})["num_candidates"] == 0
    info = inspect_model("mace-small")
    assert not info["loaded"] and info["kind"] == "foundation"
    assert info["adapter_spec"] == "mace:small" and info["capabilities"]["energy"]
    assert inspect_model("mace:small")["id"] == info["id"]
    assert inspect_model("mace:/local/test.model")["kind"] == "adapter"
    assert inspect_model("mir-group/NequIP-MP-L")["id"] == "nequip-mp-l"
    assert inspect_model("MatterSim-v1.0.0-1M")["id"] == "mattersim-v1-1m"
    with pytest.raises(ValueError, match="trusted local"):
        inspect_model("mace-small", load=True)
    with pytest.raises(ValueError, match="Unknown capabilities"):
        list_models(require={"misspelled": True})
    with pytest.raises(TypeError, match="booleans"):
        list_models(require={"energy": "no"})
    json.dumps([listing, info], allow_nan=False)
    assert not list(tmp_path.iterdir())


def test_catalog_alias_loads_through_adapter(monkeypatch):
    from curator.model import adapter

    def fake_loader(spec, device):
        assert spec == "mace:small" and device == "cpu"
        return _module()

    monkeypatch.setattr(adapter, "load_external_model", fake_loader)
    assert not load_model("mace-small").training


@pytest.mark.parametrize("suffix,kind", [(".ckpt", "checkpoint"), (".pth", "checkpoint"), (".pt", "compiled")])
def test_inspection_never_deserializes_torch_by_default(tmp_path, monkeypatch, suffix, kind):
    path = tmp_path / ("untrusted" + suffix)
    path.write_bytes(b"not a model")

    def fail(*a, **kw):
        pytest.fail("inspection tried to deserialize the model")

    monkeypatch.setattr(torch, "load", fail)
    monkeypatch.setattr(torch.jit, "load", fail)
    info = inspect_model(path)
    assert not info["loaded"] and info["kind"] == kind
    assert info["size_bytes"] == path.stat().st_size


def test_trusted_native_and_ensemble(tmp_path):
    first = _module()
    second = _module(cutoff=6.0)
    path = tmp_path / "model.ckpt"
    torch.save({"model": first}, path)
    info = inspect_model(str(path), load=True)
    assert info["num_parameters"] == 4 and info["cutoff"] == first.cutoff
    assert info["capabilities"] == {"energy": True, "forces": True, "stress": False}
    assert load_model(first) is first and not first.training
    assert inspect_model(first)["loaded"]
    ensemble = load_model([path, second])
    assert len(ensemble.models) == 2 and not ensemble.training
    torch.testing.assert_close(ensemble.models[0].weight, first.weight)
    assert inspect_model(ensemble)["cutoff"] == 6.0
    json.dumps(info, allow_nan=False)


@pytest.mark.parametrize("use_last", [True, False])
def test_run_selection_is_authoritative(tmp_path, use_last):
    module = _module()
    selected = tmp_path / ("last.ckpt" if use_last else "model.pth")
    torch.save(module, selected)
    (tmp_path / "best_model_val_loss=0.1.ckpt").touch()
    record = dict(schema=1, status="completed", artifacts=dict(
        best_checkpoint=None if use_last else selected.name, last_checkpoint="last.ckpt",
    ))
    (tmp_path / "manifest.json").write_text(json.dumps({"backend": "torch", "training": record}))
    info = inspect_model(tmp_path)
    assert info["kind"] == "run" and info["path"] == str(selected)
    torch.testing.assert_close(load_model(tmp_path).weight, module.weight)
    selected.unlink()
    with pytest.raises(FileNotFoundError, match=selected.name):
        load_model(tmp_path)


def test_compiled_model_file_and_run(tmp_path):
    x = torch.ones(1, 3)
    module = _module()
    path = tmp_path / "compiled_model.pt"
    torch.jit.trace(module, x).save(str(path))
    torch.testing.assert_close(load_model(path)(x), module(x))
    assert inspect_model(tmp_path, load=True)["num_parameters"] == 4


def test_inspect_native_jax_file_without_loading_weights(tmp_path):
    path = tmp_path / "checkpoints" / "best.npz"
    path.parent.mkdir()
    metadata = dict(format="curator.jax.v2", dtype="float64", calibration={"version": 1},
                    model={"name": "mace", "representation": {"cutoff": 5.0}, "species": [6, 8]})
    np.savez(path, metadata=json.dumps(metadata), unrelated=np.array([object()]))
    for source in (path, tmp_path):
        info = inspect_model(source)
        assert info["backend"] == "jax" and info["architecture"] == "mace" and not info["loaded"]
        assert info["cutoff"] == 5 and info["species"] == [6, 8]
        json.dumps(info, allow_nan=False)
        with pytest.raises(ValueError, match="JAX evaluation"):
            load_model(source)


def test_invalid_model_sources(tmp_path):
    with pytest.raises(FileNotFoundError):
        inspect_model(tmp_path / "missing.pt")
    with pytest.raises(FileNotFoundError):
        load_model(tmp_path)
    with pytest.raises(ValueError, match="at least one"):
        load_model([])
    with pytest.raises(TypeError, match="torch.nn.Module"):
        load_model(42)


def test_inspect_requires_explicit_load_and_valid_metadata(tmp_path):
    path = tmp_path / "results.npz"
    np.savez(path, predictions=[1., 2.])
    with pytest.raises(ValueError, match="JAX checkpoint metadata"):
        inspect_model(path)
    with pytest.raises(TypeError, match="boolean"):
        inspect_model(tmp_path, load="false")
    with pytest.raises(ValueError, match="nonempty"):
        load_model("")


def test_run_does_not_follow_checkpoint_from_another_directory(tmp_path):
    run = tmp_path / "run"
    run.mkdir()
    (tmp_path / "stale.ckpt").touch()
    training = dict(schema=1, status="completed", artifacts={"best_checkpoint": "../stale.ckpt"})
    (run / "manifest.json").write_text(json.dumps({"backend": "torch", "training": training}))
    with pytest.raises(ValueError, match="outside run directory"):
        inspect_model(run)
