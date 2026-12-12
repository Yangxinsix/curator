"""The online Hydra selector should never open a label file or run a teacher at setup."""

from pathlib import Path

from hydra.utils import instantiate
from omegaconf import OmegaConf
import pytest
import torch
from torch import nn

from curator.config_utils import read_user_config
from curator.data import properties as p
from curator.layer import GradientOutput
from curator.model.base import NeuralNetworkPotential
from curator.train.distill import iter_distill_outputs, prepare_distillation


class _Harmonic(nn.Module):
    def __init__(self):
        super().__init__()
        self.k = nn.Parameter(torch.tensor(3.))

    def forward(self, data):
        data[p.energy] = (self.k * data[p.positions].square().sum() / 2).reshape(1)
        return data


@pytest.mark.parametrize("preset", [
    "energy_force_distill",
    "energy_force_teacher_hessian_distill",
    "energy_force_teacher_projected_hessian_distill",
    "energy_force_teacher_dynamic_projected_hessian_distill",
])
def test_online_labels_use_shared_teacher_and_student_probes(tmp_path, monkeypatch, preset):
    cfg = read_user_config(overrides=[
        "device=cpu", "task/distill=online", f"task/outputs={preset}", f"run_path={tmp_path}",
        "data.datapath=training.traj", "task.distill.teacher_model_path=teacher.ckpt",
    ])
    calls = []

    def load_model(path, **kwargs):
        calls.append(path)
        gradient = GradientOutput(grad_on_edge_diff=False, grad_on_positions=True,
                                  model_outputs=[p.energy, p.forces])
        return NeuralNetworkPotential(_Harmonic(), output_modules=[gradient])

    monkeypatch.setattr("curator.utils.load_model", load_model)
    prepare_distillation(cfg)
    assert cfg.data.datapath == "training.traj"
    assert not calls and not (tmp_path / "distill_dataset").exists()

    x = torch.arange(6, dtype=torch.float32).reshape(2, 3).requires_grad_()
    target = {p.positions: x, p.n_atoms: torch.tensor([2]), p.image_idx: torch.tensor([0, 0])}
    pred = {p.energy: (1.5 * x.square().sum()).reshape(1), p.forces: -3 * x}
    if "hessian" in preset:
        module = next(m for m in cfg.model.output_modules if m._target_ == "curator.layer.EnergyHessianOutput")
        pred.update(instantiate(module)(dict(target, **pred)))
        if "projected" in preset:
            assert p.energy_hessian_probe_vectors in pred

    for output in iter_distill_outputs(cfg.task.outputs):
        assert output.teacher_model_path == "teacher.ckpt"
        loss, count = instantiate(output).calculate_loss(pred, target)
        assert count > 0
        torch.testing.assert_close(loss, torch.zeros_like(loss))
    assert calls == [Path("teacher.ckpt")]
    assert not any(value.requires_grad for value in target["__distill_teacher_cache__"]["distill_teacher"].values())


def test_missing_online_teacher_fails_and_unconfigured_distillation_keeps_legacy_error():
    cfg = read_user_config(overrides=["device=cpu", "task/distill=online", "task/outputs=energy_force_distill"])
    with pytest.raises(ValueError, match="teacher_model_path"):
        prepare_distillation(cfg)
    with pytest.raises(ValueError, match="task.distill"):
        prepare_distillation(OmegaConf.create({"task": {"outputs": OmegaConf.to_container(cfg.task.outputs)}}))
