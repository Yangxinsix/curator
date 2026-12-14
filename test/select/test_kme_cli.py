"""One selection round with a tiny untrained scalar readout and unlabeled frames."""
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
import torch
from ase import Atoms
from ase.io import read, write
from torch.utils.data import Subset

from curator.data import AseDataset, TorchNeighborList, collate_atoms_data
from curator.layer import PairwiseDistance
from curator.layer.feature import Q5NystromMap
from curator.layer.feature.atomic_readout import atomic_readout_factors
from curator.model.base import NeuralNetworkPotential
from curator.model.painn import Painn
from curator.select import GeneralActiveLearning, select_kme


@pytest.fixture
def model():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(31)
        return NeuralNetworkPotential(
            Painn(num_interactions=1, num_features=8, cutoff=4.5),
            input_modules=[PairwiseDistance(compute_distance_from_R=True)],
        ).double().eval()


@pytest.fixture
def trajectory(tmp_path):
    frames = []
    for i in range(14):
        positions = [[0, 0, 0], [1.1 + 0.077 * i, 0, 0], [0.2, 0.4 + 0.004 * i**2, 0]]
        frame = Atoms("HCO", positions=positions)
        frames.append(frame[:2] if i % 3 == 0 else frame)
    path = tmp_path / "pool.traj"
    write(path, frames)
    return path


def _selector(model, **options):
    return GeneralActiveLearning(**{
        "models": [model], "selection": "kernel_maxdet",
        "feature_specs": [{"preset": "fg-q5-nystrom", "num_features": 12}],
        "selection_kwargs": {"anchors": [9, 2]},
        "transforms": [TorchNeighborList(cutoff=4.5)], "batch_size": 4, "device": "cpu",
        **options,
    })


def test_real_readout_matches_one_batch_and_preserves_original_indices(model, trajectory, tmp_path):
    frames = read(trajectory, index=":")
    dataset = AseDataset(frames, cutoff=4.5, transforms=[TorchNeighborList(cutoff=4.5)],
                         default_dtype=torch.float64)
    graph = collate_atoms_data([dataset[i] for i in range(len(dataset))])
    raw = atomic_readout_factors(model, graph)
    mapping = Q5NystromMap.fit(raw, dimension=12)
    expected, info = select_kme(
        mapping.transform(raw), np.cumsum([0, *map(len, frames)]),
        method="kernel_maxdet", anchors=[9, 2], batch_size=4,
    )
    destination = tmp_path / "result.json"
    images = tmp_path / "result.traj"
    actual = _selector(model).select(trajectory, select_batch_size=4, save_json=destination, save_images=images)
    assert actual == expected.tolist()
    assert all(p.grad is None for p in model.parameters())
    record = json.loads(destination.read_text())
    assert record["selection_protocol_version"] == 3 and record["feature_normalization"] == "none"
    assert record["selected"] == actual and record["selection_kwargs"]["anchors"] == [9, 2]
    assert record["diagnostics"]["ridge"] == pytest.approx(info["ridge"])
    np.testing.assert_allclose(record["diagnostics"]["mapping"]["sigmas"], mapping.sigmas, atol=1e-13)
    for frame, index in zip(read(images, index=":"), actual, strict=True):
        np.testing.assert_array_equal(frame.positions, frames[index].positions)


class _Keep:
    def __init__(self, rows):
        self.rows = rows

    def filter_dataset(self, dataset, label):
        return Subset(dataset, self.rows)


def test_filters_map_anchors_picks_and_direct_diagnostics(model, trajectory, tmp_path):
    filters = [_Keep([1, 2, 4, 5, 6, 7, 8, 9, 12]), _Keep([7, 1, 8, 4, 3, 0])]
    selector = _selector(model, selection="direct", structure_filter=filters)
    destination = tmp_path / "direct.json"
    selected = selector.select(trajectory, select_batch_size=4, save_json=destination)
    assert selected == [1, 5, 6, 12]
    info = json.loads(destination.read_text())["diagnostics"]
    assert info["frame_landmarks"] == info["probe_frames"] == [1, 2, 5, 6, 9, 12]
    assert info["mapping"]["source_atoms"] == sum(len(read(trajectory, index=i)) for i in info["frame_landmarks"])


@pytest.mark.parametrize("indices, message", [
    ([0, 1, 2, 3], "anchor"), ([0, 2, 9, 9], "unique"), ([2, 9], "remaining"),
])
def test_invalid_filtered_pool(model, trajectory, indices, message):
    with pytest.raises(ValueError, match=message):
        _selector(model, structure_filter=_Keep(indices)).select(trajectory, select_batch_size=1)


@pytest.mark.parametrize("options", [
    {"train_set": "other.traj"}, {"normalize_features": True},
    {"save_selected_features": True}, {"compute_features_only": True},
])
def test_incompatible_legacy_options(model, options):
    with pytest.raises(ValueError, match="anchors|fg-q5-nystrom"):
        _selector(model).select("unused.traj", **options)


@pytest.mark.parametrize("options", [
    {"feature_specs": [{"preset": "fg-q5-nystrom"}, {"preset": "gnn-id"}]},
    {"feature_specs": [{"preset": "fg-q5-nystrom", "sigma": 1.0}]},
    {"feature_specs": [{"preset": "fg-q5-nystrom", "seed": -1}]},
    {"feature_specs": [{"preset": "fg-q5-nystrom", "num_features": 0}]},
    {"models": []}, {"selection_kwargs": {"regularization": 0.5}}, {"num_layers": 1}, {"batch_size": 0},
])
def test_no_silent_preset_overrides(model, options):
    with pytest.raises(ValueError):
        _selector(model, **options)


def test_zero_budget_skips_calibration_and_protects_existing_protocol(model, trajectory, tmp_path):
    path = tmp_path / "previous.json"
    path.write_text('{"selection_protocol_version":2,"feature_normalization":"none"}')
    with pytest.raises(ValueError, match="protocol"):
        _selector(model).select(trajectory, select_batch_size=0, save_json=path)
    assert json.loads(path.read_text())["selection_protocol_version"] == 2
    assert _selector(model.train()).select(trajectory, select_batch_size=0) == []


@pytest.mark.parametrize("budget", [0, 4])
def test_cli_from_saved_model(model, trajectory, tmp_path, budget):
    pytest.importorskip("curator.native._neighbors")
    torch.save(model.float().train(), tmp_path / "model.ckpt")
    config = tmp_path / "select_q5.yaml"
    config.write_text("""model_path: model.ckpt
pool_set: pool.traj
run_path: selection_q5
device: cpu
feature_specs: [{preset: fg-q5-nystrom, seed: 17}]
method: op_maxdet
selection_kwargs: {anchors: [2, 9], seed: 71}
select_batch_size: 4
""")
    root = Path(__file__).resolve().parents[2]
    command = [sys.executable, "-c", "from curator.commands.select import select; select()", f"cfg={config.name}"]
    if budget == 0:
        command.append("select_batch_size=0")
    subprocess.run(
        command,
        cwd=tmp_path, env={**os.environ, "PYTHONPATH": str(root), "CUDA_VISIBLE_DEVICES": ""},
        check=True, timeout=100,
    )
    record = json.loads((tmp_path / "selection_q5" / "selected.json").read_text())
    assert len(set(record["selected"])) == budget and set(record["selected"]).isdisjoint([2, 9])
    assert record["selection_kwargs"] == {"anchors": [2, 9], "seed": 71}
    if budget == 0:
        assert record["diagnostics"] == {"batch_size": 0}
    else:
        assert record["diagnostics"]["mapping"]["dimension"] == 2048
        assert record["diagnostics"]["mapping"]["seed"] == 17


def _q5_config():
    return {
        "feature_specs": [{"preset": "fg-q5-nystrom", "num_features": 12, "seed": 123}],
        "selection_kwargs": {"anchors": [9, 2], "seed": 47},
        "data_batch_size": 4,
        "save_images": True,
        "transforms": [{"_target_": "curator.data.TorchNeighborList", "cutoff": 4.5}],
    }


def test_q5_api_matches_checkpoint_and_leaves_in_memory_model_unchanged(model, trajectory, tmp_path):
    from curator.api import select

    model.float().train()
    model.representation.readout.eval()
    parameter = next(model.parameters())
    parameter.grad = torch.full_like(parameter, 0.25)
    checkpoint = tmp_path / "model.ckpt"
    torch.save(model, checkpoint)
    pristine = {k: v.clone() for k, v in model.state_dict().items()}
    modes = [module.training for module in model.modules()]
    hooks = [(len(m._forward_pre_hooks), len(m._forward_hooks)) for m in model.modules()]
    config = _q5_config()
    for name, source in (("file", checkpoint), ("memory", model)):
        result = select(
            source, trajectory, budget=3, method="kernel_maxdet",
            cfg=config, out=tmp_path / name,
        )
        assert result["ok"] and result["count"] == 3
        assert len(set(result["selected"])) == 3
        assert set(result["selected"]).isdisjoint({9, 2})
        record = json.loads(Path(result["artifacts"]["selection"]).read_text())
        assert result["selected"] == record["selected"]
        assert record["diagnostics"]["mapping"]["seed"] == 123
        assert record["selection_kwargs"] == config["selection_kwargs"]
        assert len(read(result["artifacts"]["images"], index=":")) == 3
        if name == "file":
            expected = record
        else:
            assert record == expected
    assert config == _q5_config()
    assert modes == [m.training for m in model.modules()]
    assert hooks == [(len(m._forward_pre_hooks), len(m._forward_hooks)) for m in model.modules()]
    assert parameter is next(model.parameters())
    torch.testing.assert_close(parameter.grad, torch.full_like(parameter, 0.25))
    for key, tensor in model.state_dict().items():
        torch.testing.assert_close(tensor, pristine[key], rtol=0, atol=0)


def test_api_rejects_mixed_q5_presets_before_attaching_hooks(model, trajectory, tmp_path):
    from curator.api import select

    config = _q5_config()
    config["feature_specs"].insert(0, {"preset": "fg-sketch"})
    with pytest.raises(ValueError, match="one feature spec"):
        select(model, trajectory, budget=1, method="fps", cfg=config, out=tmp_path / "mixed")
    assert all(not m._forward_pre_hooks and not m._forward_hooks for m in model.modules())
    assert not (tmp_path / "mixed" / "selected.json").exists()


def test_command_rejects_zero_budget_for_legacy_presets(tmp_path):
    from curator.api.operations import run_operation

    with pytest.raises(ValueError, match="positive integer"):
        run_operation("select", {
            "model_path": "unused.ckpt", "pool_set": "unused.traj", "device": "cpu",
            "run_path": str(tmp_path), "feature_specs": [{"preset": "fg-sketch"}],
            "select_batch_size": 0,
        })


def test_q5_consumes_workflow_shards_in_order(model, trajectory, tmp_path):
    from omegaconf import OmegaConf

    frames = read(trajectory, index=":")
    regular, empty, warnings = [tmp_path / f"{name}.traj" for name in ("regular", "empty", "warnings")]
    write(regular, frames[:7])
    empty.touch()
    write(warnings, frames[7:])
    sources = OmegaConf.create([str(path) for path in (regular, empty, warnings)])
    full = _selector(model).select(trajectory, select_batch_size=4)
    record = tmp_path / "selection.json"
    assert _selector(model).select(sources, select_batch_size=4, save_json=record) == full
    assert json.loads(record.read_text())["dataset"]["pool"] == list(sources)


def test_public_api_accepts_ordered_trajectory_paths(model, trajectory, tmp_path):
    from curator.api import extract_features, select

    frames = read(trajectory, index=":")
    first, empty, last = [tmp_path / f"{name}.traj" for name in ("first", "empty", "last")]
    write(first, frames[:7])
    empty.touch()
    write(last, frames[7:])
    sources = [first, str(empty), last]
    config = _q5_config()
    options = dict(cfg=config, budget=4, method="kernel_maxdet")
    expected = select(model, trajectory, out=tmp_path / "one", **options)
    selected = select(model, sources, out=tmp_path / "many", **options)
    assert selected["selected"] == expected["selected"]
    exported = extract_features(model, tuple(sources), out=tmp_path / "features", cfg={
        "feature_specs": [{"preset": "gnn-id"}], "transforms": config["transforms"],
    })
    for result in (selected, exported):
        payload = json.loads(Path(result["artifacts"]["selection"]).read_text())
        assert payload["dataset"]["pool"] == list(map(str, sources))
        assert payload["summary"]["pool_size_before"] == len(frames)
    with pytest.raises(ValueError, match="at least one"):
        select(model, [], budget=1)
