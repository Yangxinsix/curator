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


def test_edge_readout_streams_raw_features_and_resumes_each_kernel(tmp_path, monkeypatch):
    from ase import Atoms
    from ase.io import write
    from curator.data import properties

    class ScalarLinearLayer(torch.nn.Module):
        # Simulate an externally packaged class without importing a model package.
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.ones(1))

        def forward(self, x):
            return x * self.weight

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.edge_readout = ScalarLinearLayer()

        def forward(self, data):
            edges = data[properties.edge_idx]
            self.edge_readout(self.edge_readout.weight.new_ones((len(edges), 1)))
            return data

    trajectory = tmp_path / "h.traj"
    write(trajectory, [
        Atoms("H2", positions=[[0, 0, 0], [1, 0, 0]]),
        Atoms("H3", positions=[[0, 0, 0], [1, 0, 0], [0, 1, 0]]),
    ])
    store_path = tmp_path / "pool.h5"
    selector = GeneralActiveLearning(
        [Model()], target_layer="edge_readout", selection="max_det_greedy_local",
        feature_specs=[{"preset": "local_gnn-id"}, {"preset": "gnn-id"}],
        save_features=store_path, batch_size=2,
    )
    store = H5Feature(store_path, num_models=1)
    with monkeypatch.context() as patch:
        patch.setattr(H5Feature, "load", lambda *args: pytest.fail("unexpected dense load"))
        original = H5Feature.append

        def interrupt(target, name, *args, **kwargs):
            if name == "gnn-id":
                raise RuntimeError("interrupted")
            original(target, name, *args, **kwargs)

        patch.setattr(H5Feature, "append", interrupt)
        with pytest.raises(RuntimeError, match="interrupted"):
            selector.select(trajectory, compute_features_only=True)
        patch.setattr(H5Feature, "append", original)
        selector.select(trajectory, train_set=trajectory, compute_features_only=True)
        assert store.count("local_gnn-id", 0) == 8
        assert store.count("gnn-id", 0) == 2

    for path in (store_path, tmp_path / "pool_train.h5"):
        cache = H5Feature(path, num_models=1)
        assert cache.load_image_idx("local_gnn-id").tolist() == [[0, 0] + [1] * 6]
        assert cache.load("gnn-id").flatten().tolist() == [2, 6]
    assert len(selector.select(trajectory, select_batch_size=1)) == 1


def test_edge_readout_uses_center_indices_when_edge_and_atom_counts_coincide():
    from curator.data import properties
    from curator.layer.feature.calculator import FeatureCalculator
    from curator.layer.feature.extractor import FeatureExtractor

    calculator = FeatureCalculator(extractor=FeatureExtractor(target_layer="edge_readout"))
    data = {
        properties.n_atoms: torch.tensor([2, 3]),
        properties.image_idx: torch.tensor([0, 0, 1, 1, 1]),
        properties.edge_idx: torch.tensor([[0, 1], [2, 3], [3, 2], [2, 4], [4, 2]]),
    }
    assert calculator.image_indices(data, 5).tolist() == [0, 1, 1, 1, 1]
    with pytest.raises(ValueError, match="one readout row"):
        calculator.image_indices(data, 4)
    data[properties.edge_idx] = data[properties.edge_idx][:1]
    with pytest.raises(ValueError, match="at least one edge"):
        calculator.image_indices(data, 1)


def test_domain_hooks_select_one_readout():
    from curator.data import properties
    from curator.layer.feature.extractor import FeatureExtractor

    model = torch.nn.Module()
    model.readout = torch.nn.Module()
    domains = model.readout.domain_modules = torch.nn.ModuleDict({
        "first": torch.nn.Linear(1, 1), "second": torch.nn.Linear(1, 1),
    })
    for target, expected in ((None, 0), ("second", 1)):
        extractor = FeatureExtractor(model, target_domain=target)
        domains["first"](torch.zeros(1, 1))
        domains["second"](torch.ones(1, 1))
        feature, = extractor({})[properties.feature]
        assert feature[0, 0].item() == expected
        extractor.detach()
