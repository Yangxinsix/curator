"""Selection must keep training, filtered and original trajectory IDs distinct."""
import pytest
import torch
from torch.utils.data import Subset

from curator.layer.feature.store import H5Feature
from curator.select import (
    FeatureKernelMatrix, ForceFilter, GeneralActiveLearning,
    deterministic_CUR, max_det_greedy_local, max_diag,
)


@pytest.mark.parametrize("selector", [max_diag, deterministic_CUR])
def test_structural_selection_excludes_training_tail_and_respects_zero_budget(selector):
    kernel = FeatureKernelMatrix(torch.diag(torch.tensor([0.5, 2.0, 10.0], dtype=torch.double))[None])
    assert selector(kernel, batch_size=0).tolist() == []
    assert selector(kernel, batch_size=1, n_train=1).tolist() == [1]
    assert sorted(selector(kernel, batch_size=4, n_train=1).tolist()) == [0, 1]


def test_local_selection_maps_first_atom_to_frame_and_never_returns_train():
    kernel = FeatureKernelMatrix(torch.diag(torch.tensor([1., 2., 3., 4., 5.]))[None])
    sizes = torch.tensor([1, 2, 2])
    assert max_det_greedy_local(kernel, 1, sizes, n_train=2).tolist() == [1]
    assert max_det_greedy_local(kernel, 3, sizes, n_train=2).tolist() == [1, 0]
    with pytest.raises(ValueError, match="boundary"):
        max_det_greedy_local(kernel, 1, sizes, n_train=1)


def test_nested_filters_report_original_frame_indices():
    pool = [{"forces": torch.tensor([[0., 0., f]])} for f in (1., 2., 3., 4., 5.)]
    subset = Subset(pool, [4, 0, 3, 1])
    filtered = ForceFilter(max_force=3.).filter_dataset(subset)
    assert GeneralActiveLearning._index_map(pool, filtered) == [0, 1]


@pytest.mark.parametrize("legacy_store", [True, False])
def test_export_uses_filtered_ids_preserves_order_and_map_identity(tmp_path, monkeypatch, legacy_store):
    name = "gnn-id"
    values = torch.tensor([[3.], [2.], [1.]])
    store = H5Feature(tmp_path / "pool.h5", num_models=1, kernels=[name], dataset_size=3)
    identity = [[{"kernel": name, "seed": 3}]]
    store.ensure(feature_identities=identity)
    store.append(name, 0, values, image_idx=None if legacy_store else torch.arange(3))
    monkeypatch.setattr(GeneralActiveLearning, "_build_calculators", lambda *args: [])
    selector = GeneralActiveLearning(
        [torch.nn.Linear(1, 1)], selection="max_diag", feature_specs=[{"preset": name}],
        save_features=store.path,
    )
    monkeypatch.setattr(selector, "_read_trajectory", lambda source: list(range(6)))
    monkeypatch.setattr(selector, "_make_dataset", lambda frames: frames)
    monkeypatch.setattr(selector, "_filter_set", lambda pool, label: (pool[:3], [5, 2, 3]))
    monkeypatch.setattr(selector, "_stats", lambda *args, **kwargs: selector)
    monkeypatch.setattr(selector, "get_features", lambda **kwargs: {name: values[None]}, raising=False)
    destination = tmp_path / "selected.h5"
    ids = selector.select("unused.traj", select_batch_size=2, save_selected_features=destination)
    assert ids == [2, 5]
    selected = H5Feature(destination, num_models=1, kernels=[name], dataset_size=2)
    selected.ensure(feature_identities=identity)
    torch.testing.assert_close(selected.load(name)[0], values[[1, 0]])
    with pytest.raises(ValueError, match="must differ"):
        selector.select("unused.traj", select_batch_size=2, save_selected_features=store.path)
    torch.testing.assert_close(store.load(name)[0], values)
