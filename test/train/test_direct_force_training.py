"""Prediction heads outside the representation participate in head-only updates."""

import pytest
import torch
from hydra.utils import instantiate

from curator.commands.deploy import _disable_internal_neighborlists
from curator.config_utils import read_user_config


@pytest.mark.parametrize("explicit_rate", [None, 0.0, 0.005])
def test_head_only_trains_direct_forces_and_respects_explicit_output_group(explicit_rate):
    cfg = read_user_config(overrides=[
        "finetune=head_only",
        "model/force_output@model.output_modules.force_output=direct",
        "model.representation.num_features=8",
        "model.representation.num_interactions=1",
    ])
    # The MACE preset sets weight decay on output_modules without setting LR.
    cfg.task.optimizer_groups.output_modules = {"weight_decay": 0.0}
    if explicit_rate is not None:
        cfg.task.optimizer_groups.output_modules.lr = explicit_rate
    model = instantiate(cfg.model)
    task = instantiate(cfg.task, model=model)
    task.save_configuration(cfg)
    # An unrelated trainable calibration must remain frozen under head_only.
    other_parameter = torch.nn.Parameter(torch.zeros(1))
    model.output_modules[1].register_parameter("probe", other_parameter)
    groups = task._build_optimizer_param_groups()
    rates = {
        id(param): group.get("lr", cfg.task.optimizer.lr)
        for group in groups for param in group["params"]
    }
    assert len(rates) == sum(len(group["params"]) for group in groups)
    assert rates[id(other_parameter)] == (explicit_rate or 0)
    assert rates[id(model.representation.atom_embedding.weight)] == 0
    expected = explicit_rate if explicit_rate is not None else cfg.task.optimizer_groups.readout.lr
    assert cfg.task.optimizer_groups.readout.lr > 0
    for param in model.output_modules[0].parameters():
        assert rates[id(param)] == expected


@pytest.mark.parametrize("selection", ["gradient", "direct"])
def test_deploy_retains_bound_force_policy(selection):
    cfg = read_user_config(overrides=[
        f"model/force_output@model.output_modules.force_output={selection}",
        "model.representation.num_features=8", "model.representation.num_interactions=1",
    ])
    model = instantiate(cfg.model)
    assert _disable_internal_neighborlists(model) == 1
    assert model.input_modules[0].compute_forces == (selection == "gradient")
