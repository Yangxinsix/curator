"""External fine-tuning checkpoints reload weights without native config fallback."""

import pytest
import torch
from torch import nn

from curator.data import properties as p
from curator.data.properties import HeadConfig
from curator.layer import GlobalRescaleShift
from curator.layer.wrappers.utils import temporary_default_dtype
from curator.model import NeuralNetworkPotential
from curator.model import conversion, external
from curator.utils import load_model, load_trained_model


class TinyExternalRepresentation(nn.Module):
    model_outputs = [p.energy, p.forces]
    cutoff = 1.0

    def __init__(self):
        super().__init__()
        # Nested model. must remain intact when stripping Lightning's prefix.
        self.model = nn.Linear(1, 1, bias=False)
        self.constructor_constant = torch.tensor(2.0).sqrt().item()

    def forward(self, data):
        value = self.model.weight.reshape(())
        data[p.energy] = value.expand(len(data[p.n_atoms]))
        data[p.forces] = value.expand(len(data[p.Z]), 3)
        return data


def tiny_external():
    return NeuralNetworkPotential(
        representation=TinyExternalRepresentation(),
        output_modules=[GlobalRescaleShift([HeadConfig(key=p.energy, scale_by=1.0, shift_by=0.0)])],
        model_outputs=[p.energy, p.forces],
    )


def checkpoint_payload():
    with temporary_default_dtype(torch.float64):
        expected = tiny_external()
    with torch.no_grad():
        expected.representation.model.weight.fill_(1.0 + 2.0 ** -40)
        expected.output_modules[0].scales[0].scale.fill_(0.731234567890123)
        expected.output_modules[0].shifts[0].shift.fill_(-21.1234567890123)
        expected.output_modules[0].atomic_shifts[0].load_values({8: -1.234567890123, 12: -0.345678901234})
    payload = {
        "external_model_spec": "matgl:local-test-model",
        "model_params": {"_target_": "this.native.config.must.not.be.used"},
        "wrapper_config": {"backend": "e3nn", "adapter": "none"},
        "state_dict": {"model." + key: value.clone() for key, value in expected.state_dict().items()},
    }
    payload["state_dict"]["outputs.unrelated_metric"] = torch.tensor(7)
    return expected, payload


@pytest.mark.parametrize("load_weights_only", [False, True])
def test_external_checkpoint_preserves_dtype_calibration_and_predictions(tmp_path, monkeypatch, load_weights_only):
    expected, payload = checkpoint_payload()
    constructed_dtypes = []

    def load_external(spec, device):
        assert spec == payload["external_model_spec"]
        assert device == torch.device("cpu")
        constructed_dtypes.append(torch.get_default_dtype())
        # Some source loaders explicitly return FP32 despite the default dtype.
        return tiny_external().float()

    monkeypatch.setattr(external, "load_external_model", load_external)
    path = tmp_path / "best.ckpt"
    torch.save(payload, path)
    original_dtype = torch.get_default_dtype()
    actual = load_model(path, device="cpu", load_compiled=False, load_weights_only=load_weights_only)
    assert torch.get_default_dtype() == original_dtype
    assert constructed_dtypes == [torch.float64]
    # Compare with the original FP64 constructor. Python's pow and Torch's
    # sqrt can differ by one bit on different CPU implementations.
    assert actual.representation.constructor_constant == expected.representation.constructor_constant
    assert actual._curator_external_model_spec == payload["external_model_spec"]
    assert actual._curator_checkpoint_save_mode == "state_dict"
    for key, value in expected.state_dict().items():
        torch.testing.assert_close(actual.state_dict()[key], value, rtol=0, atol=0)
    batch = {p.n_atoms: torch.tensor([2]), p.Z: torch.tensor([8, 12]), p.image_idx: torch.tensor([0, 0])}
    wanted, obtained = expected.eval()(batch), actual.eval()(batch)
    for key in (p.energy, p.forces):
        torch.testing.assert_close(obtained[key], wanted[key], rtol=0, atol=0)


def test_external_checkpoint_restores_wrapper_before_weights(tmp_path, monkeypatch):
    _, payload = checkpoint_payload()
    payload["wrapper_config"]["adapter"] = "lora"
    payload["state_dict"]["model.wrapper_weight"] = torch.tensor([0.1234567890123], dtype=torch.float64)
    monkeypatch.setattr(external, "load_external_model", lambda *args, **kwargs: tiny_external())
    converted = []

    def convert(model, wrapper, *, target_dtype=None):
        converted.append((wrapper.adapter, target_dtype))
        model.register_parameter("wrapper_weight", nn.Parameter(torch.zeros(1, dtype=target_dtype)))
        return model

    monkeypatch.setattr(conversion, "convert_model_wrapper", convert)
    path = tmp_path / "wrapped.ckpt"
    torch.save(payload, path)
    model = load_trained_model(path, device="cpu")
    assert converted == [("lora", torch.float64)]
    torch.testing.assert_close(model.wrapper_weight, payload["state_dict"]["model.wrapper_weight"], rtol=0, atol=0)


@pytest.mark.parametrize("corruption", ["missing", "unexpected"])
def test_external_checkpoint_rejects_model_state_mismatch(tmp_path, monkeypatch, corruption):
    _, payload = checkpoint_payload()
    if corruption == "missing":
        del payload["state_dict"]["model.representation.model.weight"]
    else:
        payload["state_dict"]["model.wrong_weight"] = torch.zeros(1)
    monkeypatch.setattr(external, "load_external_model", lambda *args, **kwargs: tiny_external())
    path = tmp_path / "broken.ckpt"
    torch.save(payload, path)
    with pytest.raises(RuntimeError, match="Missing key|Unexpected key"):
        load_trained_model(path, device="cpu")


@pytest.mark.parametrize("full_model", [False, True])
def test_legacy_native_checkpoint_still_loads(tmp_path, full_model):
    expected = nn.Linear(1, 1, bias=False)
    with torch.no_grad():
        expected.weight.fill_(0.25)
    payload = {"model": expected} if full_model else {
        "model_params": {"_target_": "torch.nn.Linear", "in_features": 1, "out_features": 1, "bias": False},
        "state_dict": {"model.weight": expected.weight.clone()},
    }
    path = tmp_path / "legacy.ckpt"
    torch.save(payload, path)
    actual = load_trained_model(path, device="cpu")
    torch.testing.assert_close(actual.weight, expected.weight, rtol=0, atol=0)


@pytest.mark.parametrize("lightning_prefix", [True, False])
def test_training_preserves_calibration_and_nested_model(tmp_path, monkeypatch, lightning_prefix):
    from omegaconf import OmegaConf
    from curator.commands.train import _load_model, _prepare_model

    expected, payload = checkpoint_payload()
    if not lightning_prefix:
        payload["state_dict"] = expected.state_dict()
    path = tmp_path / "initial.ckpt"
    torch.save(payload, path)
    monkeypatch.setattr(external, "load_external_model", lambda *args, **kwargs: tiny_external())
    config = OmegaConf.create({"model_path": str(path), "compile": False})
    loaded = _load_model(config, build_dtype=torch.float64)
    actual = _prepare_model(loaded, config=config, datamodule=object(), data_dtype=torch.float64)
    assert actual._initialized
    expected.to(dtype=torch.float64)  # Trainer casts floating buffers to the data dtype.
    for key, value in expected.state_dict().items():
        torch.testing.assert_close(actual.state_dict()[key], value, rtol=0, atol=0)


def test_training_rejects_partial_external_checkpoint(tmp_path, monkeypatch):
    from omegaconf import OmegaConf
    from curator.commands.train import _load_model

    _, payload = checkpoint_payload()
    del payload["state_dict"]["model.representation.model.weight"]
    path = tmp_path / "incomplete.ckpt"
    torch.save(payload, path)
    monkeypatch.setattr(external, "load_external_model", lambda *args, **kwargs: tiny_external())
    with pytest.raises(RuntimeError, match="Missing key"):
        _load_model(OmegaConf.create({"model_path": str(path)}), build_dtype=torch.float64)
