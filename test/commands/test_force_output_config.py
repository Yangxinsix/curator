from pathlib import Path

import pytest
from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra
from omegaconf import OmegaConf

from curator.config_utils import read_user_config


CONFIG_DIR = str((Path(__file__).parents[2] / "curator" / "configs").resolve())
DIRECT_FORCE_OVERRIDE = "model/force_output@model.output_modules.force_output=direct"
HESSIAN_OUTPUTS = (
    "energy_force_hessian_distill",
    "energy_force_projected_hessian_distill",
    "energy_force_teacher_hessian_distill",
    "energy_force_teacher_projected_hessian_distill",
    "energy_force_teacher_dynamic_projected_hessian_distill",
)


def _compose(*overrides):
    GlobalHydra.instance().clear()
    with initialize_config_dir(version_base=None, config_dir=CONFIG_DIR):
        return compose(config_name="train", overrides=list(overrides))


def _output_targets(config):
    return [str(module._target_) for module in config.model.output_modules]


def test_force_output_override_replaces_the_stable_slot():
    gradient = _compose()
    direct = _compose(DIRECT_FORCE_OVERRIDE)

    assert list(gradient.model.output_modules) == ["force_output", "global_rescale_shift"]
    assert gradient.model.output_modules.force_output._target_ == "curator.layer.GradientOutput"
    assert list(direct.model.output_modules) == ["force_output", "global_rescale_shift"]
    assert direct.model.output_modules.force_output._target_ == "curator.layer.DirectForceOutput"


def test_output_modules_default_composes_without_a_duplicate_package():
    GlobalHydra.instance().clear()
    with initialize_config_dir(version_base=None, config_dir=CONFIG_DIR):
        config = compose(config_name="model/output_modules/default")

    assert list(config.model.output_modules) == ["force_output", "global_rescale_shift"]


@pytest.mark.parametrize("outputs", HESSIAN_OUTPUTS)
def test_hessian_output_params_do_not_select_a_force_implementation(outputs):
    config = _compose(f"task/outputs={outputs}", DIRECT_FORCE_OVERRIDE)

    assert list(config.model.output_modules) == [
        "force_output",
        "global_rescale_shift",
        "energy_hessian_output",
    ]
    assert config.model.output_modules.force_output._target_ == "curator.layer.DirectForceOutput"
    assert config.model.output_modules.energy_hessian_output._target_ == "curator.layer.EnergyHessianOutput"
    assert "gradient_output" not in config.model.output_modules
    assert config.model.input_modules.pairwise_distance.compute_distance_from_R is True
    assert config.model.input_modules.pairwise_distance.compute_forces is True


def test_read_user_config_accepts_force_output_selection_in_defaults():
    user_config = OmegaConf.create(
        {
            "defaults": [
                {"task/outputs": "energy_force_hessian_distill"},
                {
                    "model/force_output@model.output_modules.force_output": "direct",
                },
            ],
        }
    )

    config = read_user_config(user_config, config_path=CONFIG_DIR, config_name="train")

    assert _output_targets(config) == [
        "curator.layer.DirectForceOutput",
        "curator.layer.GlobalRescaleShift",
        "curator.layer.EnergyHessianOutput",
    ]


def test_read_user_config_preserves_legacy_list_style_output_modules():
    user_config = OmegaConf.create(
        {
            "model": {
                "output_modules": [
                    {"_target_": "curator.layer.GradientOutput"},
                    {"_target_": "curator.layer.GlobalRescaleShift"},
                ],
            },
        }
    )

    config = read_user_config(user_config, config_path=CONFIG_DIR, config_name="train")

    assert _output_targets(config) == [
        "curator.layer.GradientOutput",
        "curator.layer.GlobalRescaleShift",
    ]


def test_read_user_config_migrates_legacy_dict_force_slot():
    user_config = OmegaConf.create(
        {
            "model": {
                "output_modules": {
                    "gradient_output": {
                        "_target_": "curator.layer.DirectForceOutput",
                    }
                }
            }
        }
    )

    config = read_user_config(user_config, config_path=CONFIG_DIR, config_name="train")

    assert _output_targets(config) == [
        "curator.layer.DirectForceOutput",
        "curator.layer.GlobalRescaleShift",
    ]


@pytest.mark.parametrize(
    "outputs",
    [
        "energy_force_virial",
        "energy_force_virial_pa",
        "energy_force_virial_per_species",
    ],
)
def test_virial_output_params_use_stable_dict_slots(outputs):
    config = _compose(f"task/outputs={outputs}")

    assert "force_output" in config.model.output_modules
    assert config.model.output_modules.force_output._target_ == "curator.layer.GradientOutput"


def test_direct_force_virial_uses_separate_energy_derivative():
    from hydra.utils import instantiate
    import torch

    config = read_user_config(overrides=[
        "task/outputs=energy_force_virial", DIRECT_FORCE_OVERRIDE,
        "model.representation.num_features=8", "model.representation.num_interactions=1",
    ])
    model = instantiate(config.model)
    assert _output_targets(config) == [
        "curator.layer.DirectForceOutput", "curator.layer.GlobalRescaleShift",
        "curator.layer.GradientOutput",
    ]
    assert not model.output_modules[-1].produces_forces
    prediction = model({
        "atomic_numbers": torch.tensor([1, 6]),
        "_edge_index": torch.tensor([[0, 1], [1, 0]]),
        "_edge_difference": torch.tensor([[1., 0., 0.], [-1., 0., 0.]]),
        "n_atoms": torch.tensor([2]),
        "_image_index": torch.tensor([0, 0]),
    })
    assert prediction["virial"].shape == (1, 6)
    assert prediction["forces"].shape == (2, 3)
    prediction["forces"].square().sum().backward()
    assert any(p.grad is not None for p in model.output_modules[0].parameters())


def test_conservative_hessian_preserves_position_gradients_and_legacy_overrides():
    config = read_user_config(overrides=["task/outputs=energy_force_hessian_distill"])
    output = config.model.output_modules[0]
    assert output.grad_on_positions and not output.grad_on_edge_diff
    config = read_user_config(overrides=["++model.output_modules.gradient_output.compute_edge_forces=true"])
    assert config.model.output_modules[0].compute_edge_forces


def test_dual_force_slots_rejected():
    with pytest.raises(ValueError, match="cannot define both"):
        read_user_config({"model": {"output_modules": {"gradient_output": {}, "force_output": {}}}})
