"""Check graph ownership, device policy, periodic shifts and batched gradients."""

import os

import pytest
import torch
from ase import Atoms

from curator.data import BatchNeighborList, NativeNeighborList, properties as p
from curator.data.torch_neighbors import TorchNeighborGraphs
from curator.layer import PairwiseDistance
from curator.model import NeuralNetworkPotential
from curator.native import _cuda_build
from curator.simulate._neighbors import use_cuda_neighbors
from curator.simulate.core.calculator import MLCalculator


def _model(search=None):
    distances = PairwiseDistance(compute_neighbor_list=True, compute_distance_from_R=True,
                                 cutoff=1., batch_neighbor_list=search)
    model = NeuralNetworkPotential(torch.nn.Identity(), [distances], model_outputs=["all"])
    model.register_parameter("reference", torch.nn.Parameter(torch.tensor(0., dtype=torch.float64)))
    return model


def _record(monkeypatch):
    calls = []
    search = TorchNeighborGraphs._search

    def capture(self, xyz, *args):
        calls.append(xyz.device.type)
        return search(self, xyz, *args)

    monkeypatch.setattr(TorchNeighborGraphs, "_search", capture)
    return calls


def test_auto_uses_cuda_only_on_supported_installations(monkeypatch):
    monkeypatch.setattr(_cuda_build, "available", lambda: True)
    assert use_cuda_neighbors("auto", cuda_device=True)
    assert not use_cuda_neighbors("cpu", cuda_device=True)
    assert not use_cuda_neighbors("auto", cuda_device=False)
    assert not use_cuda_neighbors("auto", cuda_device=True, native_graph=False)
    with pytest.raises(ValueError, match="default graph"):
        use_cuda_neighbors("cuda", cuda_device=True, native_graph=False)
    monkeypatch.setattr(_cuda_build, "available", lambda: False)
    assert not use_cuda_neighbors("auto", cuda_device=True)
    assert use_cuda_neighbors("cuda", cuda_device=True)
    with pytest.raises(ValueError, match="CUDA"):
        MLCalculator(_model(), device="cpu", cutoff=1., neighbor_backend="cuda")
    with pytest.raises(ValueError, match="neighbor_backend"):
        MLCalculator(_model(), device="cpu", cutoff=1., neighbor_backend="invalid")


def test_ase_calculator_builds_once_even_if_model_can_search(monkeypatch):
    calls = _record(monkeypatch)
    atoms = Atoms("H3", positions=[[0., 0., 0.], [.2, 0., 0.], [.7, 0., 0.]])
    model = _model()
    calc = MLCalculator(model, device="cpu", cutoff=1.)

    def unexpected(*args):
        pytest.fail("the potential tried to rebuild the calculator graph")

    monkeypatch.setattr(model.input_modules[0].batch_nl, "forward", unexpected)
    calc.calculate(atoms)
    assert calls == ["cpu"]
    assert calc.results[p.n_pairs] == 6
    atoms.positions[2, 0] = 2.
    calc.calculate(atoms)
    assert calls == ["cpu"] * 2
    assert calc.results[p.n_pairs] == 2


def test_failed_graph_does_not_cache_previous_results(monkeypatch):
    atoms = Atoms("H2", positions=[[0., 0., 0.], [.5, 0., 0.]])
    calc = MLCalculator(_model(), device="cpu", cutoff=1.)
    calc.calculate(atoms)
    assert calc.results[p.n_pairs] == 2

    def fail_search(*args, **kwargs):
        raise ValueError("invalid graph")

    monkeypatch.setattr(TorchNeighborGraphs, "_search", fail_search)
    atoms.positions[1, 0] = 2.
    with pytest.raises(ValueError, match="invalid graph"):
        calc.calculate(atoms)
    assert not calc.results


def test_ase_retains_parameter_precision_for_cutoff_decision():
    atoms = Atoms("H2", positions=[[0., 0., 0.], [1. + 1.e-9, 0., 0.]])
    calc = MLCalculator(_model(), device="cpu", cutoff=1., neighbor_backend="cpu")
    calc.calculate(atoms)
    assert calc.results[p.positions].dtype.name == "float64"
    assert calc.results[p.n_pairs] == 0


@pytest.mark.parametrize("owner", ["model", "transform", "batch_transform"])
def test_custom_neighbor_cap_is_authoritative(monkeypatch, owner):
    calls = _record(monkeypatch)
    atoms = Atoms("H3", positions=[[0., 0., 0.], [.2, 0., 0.], [.7, 0., 0.]])
    search = (NativeNeighborList if owner == "transform" else BatchNeighborList)(1., max_neighbors=1)
    model = _model(search if owner == "model" else None)
    transforms = [search] if owner != "model" else None
    calc = MLCalculator(model, device="cpu", cutoff=1., transforms=transforms)
    calc.calculate(atoms)
    assert not calls
    assert calc.results[p.n_pairs] == 3


def test_torchsim_batched_periodic_and_open_frames(monkeypatch):
    from curator.interface import torchsim as adapter

    monkeypatch.setattr(adapter, "_HAS_TORCHSIM", True)
    monkeypatch.setattr(adapter, "SimState", type("State", (), {}))
    calls = _record(monkeypatch)
    model = _model()
    calc = adapter.CuratorTorchSimAdapter(model, cutoff=1., device="cpu",
                                         return_cell_displacements=True, detach=False)
    xyz = torch.tensor([[0., 0., 0.], [4.25, 0., 0.], [0., 0., 0.], [2., 0., 0.]],
                       dtype=torch.float64, requires_grad=True)
    cell = torch.tensor([[2., 0., 0.], [0., 0., 0.], [0., 0., 0.]] * 2,
                        dtype=torch.float64, requires_grad=True)
    raw = {p.positions: xyz, p.Z: torch.ones(4, dtype=torch.long), p.n_atoms: torch.tensor([2, 2]),
           p.cell: cell, p.pbc: torch.tensor([[True, False, False], [False] * 3])}
    result = calc.forward(raw)
    assert calls == ["cpu", "cpu"]
    assert result[p.n_pairs].tolist() == [2, 0]
    assert result[p.image_idx].tolist() == [0, 0, 1, 1]
    assert result[p.edge_ptr].tolist() == [0, 1, 2, 2, 2]
    assert result[p.cell_shift][:, 0].tolist() == [-2, 2]
    assert result[p.cell_displacements][:, 0].tolist() == [-4., 4.]
    grad, lattice = torch.autograd.grad(result[p.edge_dist].sum(), (xyz, cell))
    torch.testing.assert_close(grad[:, 0], xyz.new_tensor([-2., 2., 0., 0.]))
    assert lattice[0, 0] == -4.
    # The same tensor mapping no longer counts as freshly built outside the adapter.
    result[p.positions] = xyz.detach().clone()
    result[p.positions][1, 0] = 1.1
    result[p.pbc] = torch.zeros(2, 3, dtype=torch.bool)
    assert model(result)[p.n_pairs].tolist() == [0, 0]


@pytest.mark.skipif(os.getenv("CURATOR_TEST_CUDA") != "1", reason="requires an allocated CUDA device")
def test_torch_calculator_device_choice(cuda_guard, monkeypatch):
    calls = _record(monkeypatch)
    atoms = Atoms("H2", positions=[[0., 0., 0.], [.5, 0., 0.]])
    model = _model()
    for options in ({}, {"neighbor_backend": "cpu"}, {"neighbor_backend": "cuda"}):
        calc = MLCalculator(model, device="cuda", cutoff=1., **options)
        calc.calculate(atoms)
        assert calc.results[p.n_pairs] == 2
    assert calls == ["cuda", "cpu", "cuda"]


def test_painn_matches_native_transform_for_unwrapped_periodic_geometry():
    import numpy as np

    from curator.layer import GradientOutput
    from curator.model.painn import Painn

    atoms = Atoms("H2O", positions=[[0., 0., 0.], [20.4, 0., .1], [.3, .2, .1]],
                  cell=[4., 4., 4.], pbc=True)
    model = NeuralNetworkPotential(
        Painn(cutoff=1., num_interactions=2, num_features=4, num_basis=3),
        [PairwiseDistance(compute_neighbor_list=True, cutoff=1.)],
        [GradientOutput(model_outputs=[p.forces, p.stress])],
        model_outputs=[p.energy, p.forces, p.stress],
    ).double()
    reference = MLCalculator(model, device="cpu", cutoff=1., transforms=[NativeNeighborList(1.)])
    actual = MLCalculator(model, device="cpu", cutoff=1.)
    reference.calculate(atoms)
    actual.calculate(atoms)
    for key in (p.energy, p.forces, p.stress):
        np.testing.assert_allclose(actual.results[key], reference.results[key], atol=1.e-11, rtol=1.e-9)


def test_simulation_configs_forward_neighbor_backend(tmp_path):
    from curator.simulate.backends.ase import AseSimulationBackend
    from curator.simulate.backends.torchsim import TorchSimSimulationBackend
    from curator.simulate.spec import SimulationRequest

    request = SimulationRequest.from_inputs(
        task={}, system={"init_structures": ["init.traj"], "start_indices": [0]},
        model={"model_path": ["model.ckpt"], "uncertainty_method": "none", "neighbor_backend": "cpu"},
        protocol={"preset": "short_md_smoke_v1"}, backend_policy={"mode": "ase"}, out=tmp_path,
    )
    ase = AseSimulationBackend()
    case = ase.plan_cases(request)[0]
    assert ase.build_config(case)["simulator"]["callbacks"][0]["neighbor_backend"] == "cpu"
    cfg = TorchSimSimulationBackend().build_config(case)
    assert cfg["simulator"]["engine"]["model"]["neighbor_backend"] == "cpu"
