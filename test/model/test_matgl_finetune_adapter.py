"""MatGL pretrained potentials retain their force gradients in Curator training."""
from copy import deepcopy
from functools import partial

import numpy as np
import pytest
import torch
from ase.build import bulk
pytest.importorskip("matscipy")
from matscipy.neighbours import neighbour_list
from torch import nn

matgl = pytest.importorskip("matgl")
pytest.importorskip("torch_geometric")

from matgl.apps.pes import Potential
from matgl.models import CHGNet, TensorNet
from torch_geometric.data import Batch, Data

from curator.data import AseDataReader, properties as p
from curator.data.dataset import collate_atomsdata
from curator.model.adapter import load_external_model
from curator.model.base import NeuralNetworkPotential
from curator.model.lit_module import LitNNP
from curator.train.model_output import ModelOutput


@pytest.fixture(params=["tensornet", "chgnet"])
def potential(request):
    torch.manual_seed(42)
    if request.param == "tensornet":
        core = TensorNet(
            element_types=("Mg", "O"), units=4, nblocks=1, cutoff=3.5,
            use_warp=False,
        )
    else:
        core = CHGNet(
            element_types=("Mg", "O"), dim_atom_embedding=4,
            dim_bond_embedding=4, dim_angle_embedding=4, num_blocks=2,
            atom_conv_hidden_dims=(4,), bond_conv_hidden_dims=(4,),
            final_hidden_dims=(4,), cutoff=3.5, threebody_cutoff=3.0,
        )
    return Potential(core, data_std=2.3, element_refs=np.array([-1.0, -2.0])).double()


def atoms_and_batch():
    atoms = bulk("MgO", "rocksalt", a=4.21725941, cubic=True)
    atoms.positions += np.random.default_rng(7).normal(0.0, 0.02, (len(atoms), 3))
    reader = AseDataReader(3.5, default_dtype=torch.float64, return_cell_displacements=True)
    return atoms, reader(atoms)


def native_graph(atoms):
    # Independently build the native input from ASE/matscipy, without the adapter.
    source, target, images = neighbour_list("ijS", atoms, 3.5)
    return Data(
        num_nodes=len(atoms), edge_index=torch.tensor(np.array([source, target])),
        node_type=torch.tensor([0 if symbol == "Mg" else 1 for symbol in atoms.symbols]),
        frac_coords=torch.tensor(atoms.get_scaled_positions(False), dtype=torch.float64),
        pbc_offset=torch.tensor(images, dtype=torch.float64),
    )


def wrapped_model(monkeypatch, potential):
    monkeypatch.setattr(matgl, "load_model", lambda resource: deepcopy(potential))
    return load_external_model("matgl:test-potential").double()


def test_matgl_energy_force_batch_parity_and_double_backward(monkeypatch, potential):
    atoms, data = atoms_and_batch()
    data = collate_atomsdata([data, deepcopy(data)])
    data[p.positions].requires_grad_()
    model = wrapped_model(monkeypatch, potential).train()
    assert isinstance(model, NeuralNetworkPotential)
    assert model._curator_checkpoint_save_mode == "state_dict"
    assert model._curator_external_model_spec == "matgl:test-potential"
    assert model.final_layer is model.representation.final_layer
    result = model(data)

    potential.calc_stresses = False
    native = potential(
        Batch.from_data_list([native_graph(atoms), native_graph(atoms)]),
        torch.tensor(np.stack([atoms.cell.array] * 2), dtype=torch.float64),
        torch.zeros((2, 2), dtype=torch.float64),
    )
    torch.testing.assert_close(result[p.energy], native[0].reshape(-1), rtol=1e-11, atol=1e-11)
    torch.testing.assert_close(result[p.forces], native[1], rtol=1e-10, atol=1e-11)
    energy_gradient = torch.autograd.grad(result[p.energy].sum(), data[p.positions], retain_graph=True)[0]
    torch.testing.assert_close(-energy_gradient, result[p.forces], rtol=1e-11, atol=1e-11)

    result[p.forces].square().mean().backward()
    gradients = [parameter.grad for parameter in model.parameters() if parameter.grad is not None]
    assert gradients and all(torch.isfinite(gradient).all() for gradient in gradients)
    assert sum(gradient.square().sum() for gradient in gradients) > 0
    assert result[p.forces].dtype == torch.float64


def test_matgl_force_loss_trains_with_litnnp(monkeypatch, potential, tmp_path):
    from pytorch_lightning import Trainer
    from torch.utils.data import DataLoader

    _, data = atoms_and_batch()
    data[p.forces] = torch.zeros_like(data[p.positions])
    model = wrapped_model(monkeypatch, potential)
    model._initialized = True
    initial = {key: value.detach().clone() for key, value in model.named_parameters()}
    task = LitNNP(
        model, [ModelOutput(p.forces, nn.MSELoss())],
        partial(torch.optim.Adam, lr=1e-4),
    )
    loader = DataLoader([data], batch_size=None)
    trainer = Trainer(
        default_root_dir=tmp_path, accelerator="cpu", devices=1, precision="64-true",
        max_steps=2, logger=False, enable_checkpointing=False,
        enable_progress_bar=False, enable_model_summary=False, num_sanity_val_steps=0,
    )
    trainer.fit(task, loader)
    assert any(not torch.equal(value, initial[key]) for key, value in model.named_parameters())


@pytest.mark.parametrize("checkpoint", [False, True])
def test_matgl_cli_load_and_prepare_preserve_float64(monkeypatch, potential, tmp_path, checkpoint):
    from ase.calculators.singlepoint import SinglePointCalculator
    from ase.io import write
    from omegaconf import OmegaConf

    from curator.commands.train import _load_model, _prepare_model
    from curator.data.datamodule import AtomsDataModule

    # Providers such as TensorNet explicitly construct FP32 parameters even
    # while Curator requests FP64 with temporary_default_dtype.
    monkeypatch.setattr(matgl, "load_model", lambda resource: deepcopy(potential).float())
    expected = load_external_model("matgl:test-potential").double()
    source = "matgl:test-potential"
    if checkpoint:
        with torch.no_grad():
            next(expected.parameters()).add_(1e-11)
        path = tmp_path / "initial.ckpt"
        torch.save({
            "external_model_spec": source,
            "state_dict": {"model." + key: value for key, value in expected.state_dict().items()},
        }, path)
        source = str(path)

    atoms, _ = atoms_and_batch()
    atoms.calc = SinglePointCalculator(atoms, energy=-25.0, forces=np.zeros((len(atoms), 3)))
    train_path = tmp_path / "train.traj"
    write(train_path, atoms)
    datamodule = AtomsDataModule(
        batch_size=1, val_batch_size=1, train_path=str(train_path), val_path=str(train_path),
        cutoff=3.5, default_dtype=torch.float64, atomic_energies=None, num_workers=0,
        rescale_shift_heads=[{"key": p.energy, "scale_by": 1.0, "shift_by": 0.0}],
    )
    datamodule.setup()
    config = OmegaConf.create({"model_path": source, "compile": False})
    loaded = _load_model(config, build_dtype=torch.float64)
    actual = _prepare_model(loaded, config=config, datamodule=datamodule, data_dtype=torch.float64)
    for key, wanted in expected.state_dict().items():
        torch.testing.assert_close(actual.state_dict()[key], wanted, rtol=0, atol=0)
    assert all(parameter.dtype == torch.float64 for parameter in actual.parameters())


def test_matgl_lora_force_update_checkpoint_and_merge(monkeypatch, potential, tmp_path):
    from omegaconf import OmegaConf

    from curator.commands.train import _load_model, _prepare_model
    from curator.layer.wrappers import WrapperConfig, collect_adapter_parameter_groups, get_model_wrapper_config
    from curator.model.conversion import convert_model_wrapper
    from curator.utils import load_model

    base = wrapped_model(monkeypatch, potential)
    config = OmegaConf.create({
        "model_path": "matgl:test-potential", "compile": False,
        "wrapper": {"adapter": "lora", "lora_freeze_base": True, "lora_rank": 2, "lora_alpha": 2.0},
    })
    loaded = _load_model(config, build_dtype=torch.float64)
    model = _prepare_model(loaded, config=config, datamodule=object(), data_dtype=torch.float64)
    assert model.final_layer is model.representation.core_model.final_layer
    assert model.final_layer is model.representation.readout
    groups = {group.name: set(group.params) for group in model.representation.parameter_groups()}
    assert groups["backbone"].isdisjoint(groups["readout"])
    assert groups["readout"] | groups["backbone"] == set(model.representation.parameters())
    adapters = collect_adapter_parameter_groups(model)[0].params
    assert set(adapters) <= groups["readout"]
    assert set(adapters) == {p for p in model.representation.parameters() if p.requires_grad}

    _, batch = atoms_and_batch()
    reference = base(deepcopy(batch))
    prediction = model.train()(deepcopy(batch))
    for key in (p.energy, p.forces):
        torch.testing.assert_close(reference[key], prediction[key])
    prediction[p.forces].square().mean().backward()
    assert any(param.grad is not None and param.grad.norm() > 0 for param in adapters)
    torch.optim.Adam(adapters, lr=1e-3).step()

    expected = model.eval()(deepcopy(batch))
    assert not torch.equal(reference[p.forces], expected[p.forces])
    path = tmp_path / "lora.ckpt"
    torch.save({
        "external_model_spec": model._curator_external_model_spec,
        "wrapper_config": get_model_wrapper_config(model).to_dict(),
        "state_dict": {"model." + key: value for key, value in model.state_dict().items()},
    }, path)
    restored = load_model(path, device="cpu", load_compiled=False)
    merged = convert_model_wrapper(restored, WrapperConfig())
    assert not any("lora_" in name for name in merged.state_dict())
    assert merged.final_layer is merged.representation.core_model.final_layer
    for candidate in (restored, merged):
        result = candidate.eval()(deepcopy(batch))
        for key in (p.energy, p.forces):
            torch.testing.assert_close(result[key], expected[key], rtol=1e-10, atol=1e-11)


def test_matgl_ase_calculator_matches_native_stress_in_ev_per_angstrom_cubed(monkeypatch, potential):
    from curator.model.adapter import ASECalculatorAdapter
    from curator.simulate.core.calculator import MLCalculator

    monkeypatch.setattr(matgl, "load_model", lambda resource: deepcopy(potential).float())
    native = load_external_model("matgl:test-potential?calc_stresses=true")
    adapter = load_external_model("matgl:test-potential?as_calculator=true", device=torch.device("cpu"))
    assert isinstance(adapter, ASECalculatorAdapter)
    assert adapter.representation.cutoff == native.representation.cutoff
    atoms, batch = atoms_and_batch()
    expected = native(deepcopy(batch))
    actual = adapter(deepcopy(batch))
    atoms.calc = MLCalculator(model=adapter, device="cpu")
    np.testing.assert_allclose(atoms.get_forces(), actual[p.forces].numpy(), rtol=2e-4, atol=1e-5)
    np.testing.assert_allclose(atoms.get_stress(), actual[p.stress][0].numpy(), rtol=2e-4, atol=1e-5)
    for key in (p.energy, p.forces, p.stress):
        torch.testing.assert_close(actual[key], expected[key].to(actual[key]), rtol=2e-4, atol=1e-5)
