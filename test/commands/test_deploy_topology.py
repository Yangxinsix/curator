"""A full LAMMPS graph must not replace a known training-time neighbor cap."""
import pytest
import torch
from omegaconf import OmegaConf

from curator.data import BatchNeighborList, NativeNeighborList
from curator.layer import PairwiseDistance
from curator.utils import load_model, load_models, load_trained_model, require_full_neighbor_list


@pytest.mark.parametrize("from_dir", [False, True])
def test_validate_original_checkpoint_before_returning_embedded_model(tmp_path, monkeypatch, from_dir):
    path = tmp_path / "best.ckpt"
    torch.save({"model": torch.nn.Linear(1, 1), "data_params": {"max_neighbors": 4}}, path)
    model = load_models(path, device="cpu")[0]  # Ordinary evaluation remains available.
    assert isinstance(model, torch.nn.Linear)

    count = 0
    load = torch.load

    def counted(*args, **kwargs):
        nonlocal count
        count += 1
        return load(*args, **kwargs)

    monkeypatch.setattr(torch, "load", counted)
    # An uncapped deployment config cannot override how the model was trained.
    cfg = OmegaConf.create({"data": {"max_neighbors": None}})
    with pytest.raises(ValueError, match=r"max_neighbors=4.*LAMMPS"):
        load_models(tmp_path if from_dir else path, device="cpu", cfg=cfg, require_full_neighbors=True)
    assert count == 1


def test_state_dict_caps_are_checked_before_reconstruction(tmp_path):
    path = tmp_path / "weights.ckpt"
    torch.save({"state_dict": {}, "data_params": {"max_neighbors": 5}}, path)
    with pytest.raises(ValueError, match="max_neighbors=5"):
        load_trained_model(path, device="cpu", load_weights_only=True, require_full_neighbors=True)


def test_domain_caps_respect_overrides_and_inheritance():
    data = OmegaConf.create(dict(max_neighbors=7, datapath={
        "target": {"datapath": "target.traj", "max_neighbors": None},
        "replay": "replay.traj",
    }))
    with pytest.raises(ValueError, match=r"replay.max_neighbors=7"):
        require_full_neighbor_list(None, data_config=data)
    data.datapath.replay = {"max_neighbors": None}
    require_full_neighbor_list(None, data_config=data)
    data.max_neighbors = None
    data.datapath.target.max_neighbors = 3
    with pytest.raises(ValueError, match=r"target.max_neighbors=3"):
        require_full_neighbor_list(None, data_config=data)


def test_explicit_transforms_are_checked_even_when_automatic_neighbors_are_off():
    data = {"compute_neighbor_list": False, "max_neighbors": 7}
    require_full_neighbor_list(None, data_config=data)
    for transform in ({"_target_": "curator.data.NativeNeighborList", "max_neighbors": 6},
                      NativeNeighborList(4., max_neighbors=6)):
        with pytest.raises(ValueError, match=r"transforms.*max_neighbors=6"):
            require_full_neighbor_list(None, data_config={**data, "transforms": [transform]})


def test_check_every_model_and_reject_capped_internal_neighbor_lists(tmp_path):
    model = PairwiseDistance(
        compute_neighbor_list=True, cutoff=4.,
        batch_neighbor_list=BatchNeighborList(4., neighbor_list="Batched", max_neighbors=2),
    )
    with pytest.raises(ValueError, match=r"batch_nl.*max_neighbors=2"):
        load_models([PairwiseDistance(), model], device="cpu", require_full_neighbors=True)
    assert model.batch_nl.neighbor_list.max_neighbors == 2
    path = tmp_path / "module.pth"
    torch.save(model, path)
    with pytest.raises(ValueError, match=r"batch_nl.*max_neighbors=2"):
        load_model(path, device="cpu", require_full_neighbors=True)


def test_user_data_config_is_checked_without_treating_model_options_as_graph_caps(tmp_path):
    path = tmp_path / "model.ckpt"
    torch.save({"model": torch.nn.Linear(1, 1)}, path)
    config = OmegaConf.create({
        "limit": None,
        "data": {"max_neighbors": "${limit}"},
        "model": {"representation": {"max_neighbors": 300}},
    })
    assert load_models(path, device="cpu", cfg=config, require_full_neighbors=True)
    config.limit = 8
    with pytest.raises(ValueError, match="max_neighbors=8"):
        load_models(path, device="cpu", cfg=config, require_full_neighbors=True)


def test_training_paths_do_not_need_to_resolve_at_export(monkeypatch):
    monkeypatch.delenv("CURATOR_DEPLOY_TEST_DATA", raising=False)
    path = "${oc.env:CURATOR_DEPLOY_TEST_DATA}"
    data = OmegaConf.create({"datapath": path})
    require_full_neighbor_list(None, data_config=data)
    data.datapath = {"target": path, "replay": {"max_neighbors": 3}}
    with pytest.raises(ValueError, match="replay.max_neighbors=3"):
        require_full_neighbor_list(None, data_config=data)


def test_reconstruction_cannot_override_original_pairwise_neighbor_cap(tmp_path):
    path = tmp_path / "weights.ckpt"
    layer = {"compute_neighbor_list": True, "batch_neighbor_list": {"max_neighbors": 3}}
    torch.save({"model_params": {"input_modules": {"pairwise_distance": layer}}, "state_dict": {}}, path)
    config = OmegaConf.create({"data": {}, "model": {"input_modules": []}})
    with pytest.raises(ValueError, match=r"batch_neighbor_list.max_neighbors=3"):
        load_model(path, device="cpu", load_weights_only=True, cfg=config, require_full_neighbors=True)


def test_external_models_cannot_skip_caps(monkeypatch):
    from curator.model import adapter

    neighbor = NativeNeighborList(4., max_neighbors=9)
    monkeypatch.setattr(adapter, "load_external_model", lambda spec, device: neighbor)
    with pytest.raises(ValueError, match="max_neighbors=9"):
        load_models("matgl:local-test-model", device="cpu", require_full_neighbors=True)


def test_plain_model_and_script_without_cap_are_unchanged(tmp_path):
    model = torch.nn.Linear(1, 1)
    assert load_models(model, device="cpu", require_full_neighbors=True)[0] is model
    path = tmp_path / "model.pt"
    torch.jit.script(model).save(str(path))
    reloaded = load_model(path, device="cpu", require_full_neighbors=True)
    torch.testing.assert_close(model.weight, reloaded.weight)
