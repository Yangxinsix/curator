import torch
from torch import nn
import pytest

from curator.data import properties
from curator.layer import EnergyHessianOutput, ForceOutput, PairwiseDistance
from curator.train.distill import add_hessian_output
from curator.train.model_output import DistillOutput


class _AtomicForces(ForceOutput):
    def forward(self, data):
        return data


class _Model(nn.Module):
    def __init__(self, output_modules):
        super().__init__()
        self.input_modules = nn.ModuleList(
            [
                PairwiseDistance(
                    compute_distance_from_R=False,
                    compute_forces=False,
                )
            ]
        )
        self.output_modules = nn.ModuleList(output_modules)


def test_add_hessian_output_inserts_after_forces_without_reordering():
    before = nn.Identity()
    forces = _AtomicForces()
    after = nn.ReLU()
    rescale = nn.Sigmoid()
    model = _Model([before, forces, after, rescale])
    output_modules = model.output_modules
    hessian = EnergyHessianOutput(vectorize=False)

    returned = add_hessian_output(model, hessian)

    assert returned is model
    assert model.output_modules is output_modules
    assert list(model.output_modules) == [before, forces, hessian, after, rescale]
    assert model.input_modules[0].compute_distance_from_R
    assert model.input_modules[0].compute_forces

    with pytest.raises(ValueError, match="already has"):
        add_hessian_output(model, EnergyHessianOutput())


class _RecordingRescale(nn.Module):
    def __init__(self, divisor):
        super().__init__()
        self.divisor = divisor
        self.calls = 0

    def unscale(self, data, force_process=False):
        assert force_process
        self.calls += 1
        result = data.copy()
        for key in (
            properties.energy_hessian,
            properties.energy_hessian_sampled,
            properties.energy_hessian_projected,
        ):
            if key in result:
                result[key] = result[key] / self.divisor
        return result


def test_distill_uses_same_student_rescale_path_online_and_offline(monkeypatch):
    student_property = properties.energy_hessian_projected
    physical_teacher_value = torch.full((2, 3), 8.0)
    expected = torch.full((2, 3), 2.0)
    rescale = _RecordingRescale(divisor=4.0)

    offline = DistillOutput(
        "offline_hessian",
        None,
        student_property=student_property,
        teacher_property="teacher_hessian",
    )
    offline.bind_rescale_layers([rescale])
    torch.testing.assert_close(
        offline._teacher_target_from_batch(
            {"teacher_hessian": physical_teacher_value}
        ),
        expected,
    )

    online = DistillOutput(
        "online_hessian",
        "unused-teacher-path",
        student_property=student_property,
        teacher_output_property="teacher_hessian",
    )
    online.bind_rescale_layers([rescale])
    monkeypatch.setattr(
        online,
        "_teacher_prediction",
        lambda pred, target: {"teacher_hessian": physical_teacher_value},
    )
    _, normalized_target = online._resolve_inputs(
        {student_property: torch.zeros_like(physical_teacher_value)},
        {},
        apply_sampling=True,
    )

    torch.testing.assert_close(normalized_target[student_property], expected)
    assert rescale.calls == 2


class _Direct(ForceOutput):
    model_outputs = [properties.forces]

    def forward(self, data):
        data[properties.forces] = -2. * data[properties.positions]
        return data


def _direct_model(*, only_train=False):
    from curator.model import NeuralNetworkPotential
    from curator.layer import GlobalRescaleShift

    rescale = GlobalRescaleShift(heads=[
        properties.HeadConfig(key=properties.energy, scale_by=3.),
        properties.HeadConfig(key=properties.forces, scale_by=4.),
    ])
    modules = [_Direct(), rescale]
    if only_train:
        modules.append(EnergyHessianOutput(vectorize=False, only_train=True))
    return NeuralNetworkPotential(
        nn.Identity(), input_modules=[PairwiseDistance(compute_forces=False)],
        output_modules=modules,
    )


def _positions():
    return {
        properties.positions: torch.tensor([[0., 0., 0.], [.8, 0., 0.]]),
        properties.edge_idx: torch.tensor([[0, 1], [1, 0]]),
        properties.n_atoms: torch.tensor([2]),
    }


@pytest.mark.parametrize("only_train", [False, True])
def test_preparing_direct_teacher_yields_a_single_calibrated_jacobian(only_train):
    from curator.train.distill import prepare_teacher_model_for_offline_distillation

    model = _direct_model(only_train=only_train).eval()
    columns = {properties.energy_hessian: "teacher_hessian"}
    prepare_teacher_model_for_offline_distillation(model, columns)
    prepare_teacher_model_for_offline_distillation(model, columns)
    assert sum(isinstance(module, EnergyHessianOutput) for module in model.output_modules) == 1
    batch = _positions()
    pred = model(batch)
    hessian = pred[properties.energy_hessian]
    torch.testing.assert_close(hessian.reshape(6, 6), 8. * torch.eye(6))
    torch.testing.assert_close(pred[properties.forces], -8. * batch[properties.positions])
    out = DistillOutput("hessian", None, properties.energy_hessian, "teacher_hessian")
    out.bind_rescale_layers([m for m in model.output_modules if hasattr(m, "unscale")])
    reference = out._teacher_target_from_batch({"teacher_hessian": hessian})
    torch.testing.assert_close(reference.reshape(6, 6), 2. * torch.eye(6))


def test_training_only_hessian_does_not_report_fake_predictions():
    model = _direct_model(only_train=True)
    model.input_modules[0].compute_distance_from_R = True
    model.input_modules[0].compute_forces = True
    assert properties.energy_hessian in model(_positions())
    batch = _positions()
    batch[properties.energy_hessian] = torch.ones(2, 3, 2, 3)
    assert properties.energy_hessian not in model.eval()(batch)


@pytest.mark.parametrize("as_list", [False, True])
def test_finetuning_adds_the_hessian_without_losing_loaded_calibration(tmp_path, as_list):
    from curator.commands.train import _load_model
    from curator.layer import GlobalRescaleShift
    from omegaconf import OmegaConf

    source = tmp_path / "model.ckpt"
    torch.save({"model": _direct_model(), "outputs": [nn.Identity()]}, source)
    hessian = {"_target_": "curator.layer.EnergyHessianOutput", "vectorize": False}
    cfg = OmegaConf.create({
        "model_path": {"path": str(source), "mode": "model"},
        "model": {"output_modules": [hessian] if as_list else {"energy_hessian_output": hessian}},
        "task": {"distill": {"mode": "online"}},
    })
    loaded = _load_model(cfg)
    assert not loaded.initialize_from_datamodule
    assert loaded.outputs is None
    assert [type(m) for m in loaded.model.output_modules] == [_Direct, GlobalRescaleShift, EnergyHessianOutput]
    assert loaded.model.input_modules[0].compute_distance_from_R
    assert loaded.model.input_modules[0].compute_forces
    val = loaded.model.eval()(_positions())[properties.energy_hessian]
    torch.testing.assert_close(val.reshape(6, 6), 8. * torch.eye(6))
