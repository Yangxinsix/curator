"""Legacy Torch checkpoints and Hydra targets must share one layer class."""

from importlib import import_module
from io import BytesIO
import pickle

from hydra.utils import get_class
import pytest
import torch

from curator import layer


@pytest.mark.parametrize("old, new, names", [
    ("_interaction", "interaction.base", ("Interaction", "LammpsMessagePassing")),
    ("_convnet", "interaction.convnet", ("ConvNetLayer",)),
    ("_mace_interaction", "interaction.mace", (
        "EquivariantProductBasisBlock", "RealAgnosticInteractionBlock",
        "RealAgnosticResidualInteractionBlock", "RealAgnosticDensityInteractionBlock",
        "RealAgnosticDensityResidualInteractionBlock",
    )),
    ("_nequip_interaction", "interaction.nequip", ("InteractionLayer",)),
    ("_painn_message", "interaction.painn_message", ("PainnMessage",)),
    ("_painn_update", "interaction.painn_update", ("PainnUpdate",)),
    ("_charge_equilibration", "physics.charge_equilibration", ("ChargeEquilibration",)),
    ("_ewald", "physics.ewald", ("EwaldSummation",)),
    ("_pair_repulsion", "physics.pair_repulsion", ("PairRepulsionEnergy", "ZBLBasis")),
])
def test_old_module_imports_hydra_and_pickle(old, new, names):
    path = f"curator.layer.{old}"
    module = import_module(f"curator.layer.{new}")
    assert import_module(path) is getattr(layer, old) is module
    for name in names:
        cls = getattr(module, name)
        assert get_class(f"{path}.{name}") is cls
        # Protocol 0 GLOBAL reproduces the original module and name, even
        # after a new torch.save would emit the relocated module name.
        assert pickle.loads(f"c{path}\n{name}\n.".encode("ascii")) is cls
        if old != "_interaction":
            assert get_class(f"curator.layer.{name}") is cls
            assert name in layer.__all__


def test_legacy_torch_module_restores_and_scripts(monkeypatch):
    update = layer.PainnUpdate(4)
    features = torch.arange(32, dtype=torch.float32).reshape(2, 16) / 32
    expected = update(features)
    # Historical full-object checkpoints carried fixed Cartesian biases.
    for linear in (update.update_U, update.update_V):
        linear.bias = torch.nn.Parameter(torch.ones(4))
    checkpoint = BytesIO()
    with monkeypatch.context() as patch:
        patch.setattr(layer.PainnUpdate, "__module__", "curator.layer._painn_update")
        torch.save(update, checkpoint)
    checkpoint.seek(0)
    restored = torch.load(checkpoint, map_location="cpu", weights_only=False)
    assert type(restored) is layer.PainnUpdate
    assert restored.update_U.bias is restored.update_V.bias is None
    torch.testing.assert_close(restored(features), expected)

    archive = BytesIO()
    torch.jit.save(torch.jit.script(restored), archive)
    archive.seek(0)
    scripted = torch.jit.load(archive, map_location="cpu")
    torch.testing.assert_close(scripted(features), expected)


def test_public_layer_exports_are_unique_names():
    assert len(layer.__all__) == len(set(layer.__all__))
    for name in layer.__all__:
        assert isinstance(name, str)
        assert getattr(layer, name) is not None
    assert get_class("curator.layer._atomwise_nn.AtomwiseNN") is layer.AtomwiseNN
    assert get_class("curator.layer._energy_hessian.EnergyHessianSample").__name__ == "EnergyHessianSample"
