"""ML-IAP edge cases with real CPU potentials and borrowed-array stand-ins."""
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from curator.data import properties as p
from curator.layer import GlobalRescaleShift, GradientOutput, PairwiseDistance
from curator.model import NeuralNetworkPotential, Painn
from curator.model.mtp import MTP
from curator.simulate.lammps_mliap_interface import LAMMPS_MLIAP


def potential(name="painn"):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(3407)
        rep = (Painn(2, 8, 3., num_basis=4) if name == "painn" else
               MTP(species=["Li", "O"], n_max=2, avg_num_neighbors=2.))
        return NeuralNetworkPotential(
            rep, [PairwiseDistance()],
            [GradientOutput(), GlobalRescaleShift(heads=[
                dict(key=p.energy, scale_by=1.5, shift_by=-4.),
            ])],
            model_outputs=[p.energy],
        ).eval()


class BorrowedData(SimpleNamespace):
    """Like Kokkos, expose a writable view with no property setter."""

    @property
    def eatoms(self):
        return self.buffer


@pytest.mark.parametrize("name", ["painn", "mtp"])
@pytest.mark.parametrize("npairs", [0, 1])
def test_small_local_graph(name, npairs):
    model = potential(name)
    diff = torch.tensor([[1.1, .3, -.1]])[:npairs].clone().requires_grad_()
    batch = {
        p.n_atoms: torch.tensor([2]), p.Z: torch.tensor([3, 8]),
        p.edge_idx: torch.tensor([[0, 1]])[:npairs], p.edge_diff: diff,
        p.positions: torch.zeros(2, 3), p.image_idx: torch.tensor([0, 0]),
    }
    original = model.forward_with_lammps(batch, n_local=2, n_ghost=0)
    grad, = torch.autograd.grad(original[p.energy].sum(), diff)
    captured = []
    data = BorrowedData(
        nlocal=2, ntotal=2, npairs=npairs, elems=np.array([0, 1]),
        update_pair_forces=captured.append, energy=123.,
        buffer=np.full(2, np.nan), nlistatoms=2, iatoms=np.array([1, 0]),
    )
    # Empty lists need no pair fields. Native storage may be NULL.
    if npairs:
        data.pair_i = np.array([0])
        data.pair_j = np.array([1])
        data.rij = diff.detach().numpy()
    LAMMPS_MLIAP(model, ["Li", "O"]).compute_forces(data)
    assert data.energy == pytest.approx(original[p.energy].item())
    assert data.eatoms.sum() == pytest.approx(data.energy)
    if not npairs:
        assert not captured and grad.shape == (0, 3)
        return
    assert captured[0].shape == (npairs, 3)
    assert captured[0].dtype == np.float64 and captured[0].flags.c_contiguous
    np.testing.assert_allclose(captured[0], grad.detach().numpy(), atol=1e-6, rtol=1e-5)


@pytest.mark.parametrize("nghost", [0, 2])
@pytest.mark.parametrize("exchange", [True, False])
def test_empty_partition_clears_fields_and_keeps_communication(exchange, nghost):
    adapter = LAMMPS_MLIAP(potential(), ["Li", "O"])
    scalars, arrays = {"stale": 1.}, {"stale": np.ones(1)}
    calls = []

    def communicate(direction):
        def copy(src, dst, width):
            calls.append(direction)
            assert src.shape == dst.shape == (nghost, width)
            dst.copy_(src)
        return copy

    data = SimpleNamespace(
        nlocal=0, ntotal=nghost, npairs=0, nlistatoms=0,
        energy=123., clear_uncertainties=scalars.clear, clear_uncertainty_arrays=arrays.clear,
    )
    if exchange:
        data.nprocs = 2
        data.forward_exchange = communicate("forward")
        data.reverse_exchange = communicate("reverse")
    adapter.compute_forces(data)
    assert data.energy == 0.
    assert not scalars and not arrays
    assert calls == (["forward", "forward", "reverse", "reverse"] if exchange else [])


def test_eatoms_follow_neighbor_list_and_detect_short_force_buffer():
    adapter = LAMMPS_MLIAP(potential(), ["Li", "O"])
    captured = []
    data = BorrowedData(
        nlocal=2, ntotal=2, npairs=1, nlistatoms=2,
        iatoms=np.array([1, 0]), buffer=np.full(2, np.nan),
        update_pair_forces=captured.append,
    )
    out = {p.atomic_energy: torch.tensor([3., 4.]), p.edge_forces: torch.zeros(1, 3)}
    adapter._write_core_outputs(data, out, 2)
    np.testing.assert_array_equal(data.eatoms, [4., 3.])
    data.npairs = 2
    with pytest.raises(ValueError, match="edge_forces"):
        adapter._write_core_outputs(data, out, 2)
    assert len(captured) == 1


@pytest.mark.parametrize("ordered", [False, True])
@pytest.mark.parametrize("bridge,dtype,expected", [
    (True, torch.float32, torch.float32),
    (True, torch.float64, torch.float64),
    (False, torch.float32, torch.float64),
])
def test_cuda_edge_writeback_dispatch_without_a_device(monkeypatch, ordered, bridge, dtype, expected):
    # Stand in for device storage while exercising dtype and stream dispatch on CPU.
    class DeviceBuffer(torch.Tensor):
        @property
        def is_cuda(self):
            return True

    syncs, double, single = [], [], []
    monkeypatch.setattr(torch.cuda, "synchronize", syncs.append)
    data = SimpleNamespace(eflag=0, npairs=2, update_pair_forces=double.append)
    if bridge:
        data.update_pair_forces_float32 = single.append
    forces = torch.arange(6, dtype=dtype).view(3, 2).T.as_subclass(DeviceBuffer)
    output = {p.atomic_energy: torch.zeros(2), p.edge_forces: forces}
    adapter = LAMMPS_MLIAP(potential(), ["Li", "O"])
    adapter._write_core_outputs(data, output, 2, stream_ordered=ordered)
    assert bool(single) == (expected == torch.float32)
    result, = single + double
    assert result.dtype == expected and result.is_contiguous()
    assert torch.equal(result, forces)
    assert len(syncs) == (0 if ordered else 2)


@pytest.mark.parametrize("eflag", [0, 1, 2, 3])
def test_energy_tallies_respect_lammps_flags_and_use_double_accumulation(eflag):
    adapter = LAMMPS_MLIAP(potential(), ["Li", "O"])
    captured = []
    data = BorrowedData(
        nlocal=3, ntotal=3, npairs=1, nlistatoms=3, eflag=eflag, energy=None,
        iatoms=np.array([1, 2, 0]), buffer=np.full(3, np.nan),
        update_pair_forces=captured.append,
    )
    out = {p.atomic_energy: torch.tensor([2.**26, 1., -2.**26], dtype=torch.float32),
           p.edge_forces: torch.tensor([[1., 2., 3.]])}
    adapter._write_core_outputs(data, out, 3)
    assert data.energy == (1. if eflag & 1 else None)
    if eflag & 2:
        np.testing.assert_array_equal(data.eatoms, [1., -2.**26, 2.**26])
    else:
        assert np.isnan(data.eatoms).all()
    np.testing.assert_array_equal(captured, [[[1., 2., 3.]]])


def test_dtype_and_selected_domain_survive_deployment():
    adapter = LAMMPS_MLIAP(potential().double(), ["Li", "O"], head=1)
    data = SimpleNamespace(
        nlocal=2, ntotal=2, npairs=1, elems=np.array([0, 1]),
        pair_i=np.array([0]), pair_j=np.array([1]), rij=np.ones((1, 3)),
    )
    batch = adapter._prepare_batch(data, use_ghost_exchange=False)
    assert batch[p.edge_diff].dtype == torch.float64
    assert batch[p.domain].tolist() == [1]
    assert batch[p.domain_atom].tolist() == [1, 1]


def periodic_graph(owners, exchange=True, nprocs=1):
    def forward(src, dst, width):
        data.calls.append("forward")
        dst.copy_(src.index_select(0, torch.as_tensor(owners).long()))

    def reverse(src, dst, width):
        data.calls.append("reverse")
        dst.zero_().index_add_(0, torch.as_tensor(owners).long(), src)

    forces = []
    data = SimpleNamespace(
        nlocal=2, ntotal=4, npairs=3, elems=np.array([0, 1, 1, 0]),
        pair_i=np.array([0, 1, 0]), pair_j=np.array([2, 3, 3]),
        rij=np.array([[1.2, .3, -.2], [-1.2, -.3, .2], [.8, -1., .7]]),
        forces=forces, calls=[], update_pair_forces=forces.append,
    )
    if nprocs is not None:
        data.nprocs = nprocs
    if exchange:
        data.forward_exchange = forward
        data.reverse_exchange = reverse
        data.single_rank_owner_map = owners
    else:
        data.tags = np.array([71, 15, 15, 71])
    return data


@pytest.mark.parametrize("exchange", [True, False])
def test_periodic_folding_matches_halo_across_same_shape_reordering(monkeypatch, exchange):
    owners = np.array([0, 1, 1, 0], dtype=np.int32)
    ref = periodic_graph(owners, nprocs=2)
    data = periodic_graph(owners, exchange=exchange)
    monkeypatch.delenv("CURATOR_PAINN_SINGLE_RANK", raising=False)
    adapter = LAMMPS_MLIAP(potential(), ["Li", "O"])
    reference = LAMMPS_MLIAP(potential(), ["Li", "O"])
    for step in range(2):
        if step:
            owners[:] = [0, 1, 0, 1]
            if not exchange:
                data.tags[:] = [15, 71, 15, 71]
        raw_j, raw_rij = data.pair_j.copy(), data.rij.copy()
        reference.compute_forces(ref)
        adapter.compute_forces(data)
        assert data.energy == pytest.approx(ref.energy)
        np.testing.assert_allclose(data.eatoms, ref.eatoms, atol=1e-6)
        np.testing.assert_allclose(data.forces[-1], ref.forces[-1], atol=1e-6)
        np.testing.assert_array_equal(data.pair_j, raw_j)
        np.testing.assert_array_equal(data.rij, raw_rij)
        assert not data.calls
        assert ref.calls[-4:] == ["forward", "forward", "reverse", "reverse"]


@pytest.mark.parametrize("nprocs,enabled", [(None, True), (2, True), (1, False)])
def test_folding_respects_painn_opt_out_and_requires_one_confirmed_rank(monkeypatch, nprocs, enabled):
    monkeypatch.setenv("CURATOR_PAINN_SINGLE_RANK", "1" if enabled else "0")
    owners = np.array([0, 1, 1, 0], dtype=np.int32)
    data = periodic_graph(owners, nprocs=nprocs)
    # The borrowed map is never consulted on these paths.
    data.single_rank_owner_map = object()
    LAMMPS_MLIAP(potential(), ["Li", "O"]).compute_forces(data)
    assert data.calls == ["forward", "forward", "reverse", "reverse"]


@pytest.mark.parametrize("name", ["mace", "nequip"])
def test_registered_models_use_local_owners_without_touching_pair_order(name, monkeypatch):
    from curator.model.mace import MACE
    from curator.model.nequip import Nequip

    monkeypatch.setenv("CURATOR_PAINN_SINGLE_RANK", "0")  # Only a PaiNN override.
    options = dict(num_interactions=2, num_features=4, num_basis=3, cutoff=3., lmax=1,
                   species=["Li", "O"], heads=[dict(key=p.energy, write_atomwise=True)])
    rep = (MACE(**options, correlation=2, radial_MLP=[4]) if name == "mace"
           else Nequip(**options, radial_mlp_width=4))
    model = NeuralNetworkPotential(rep, [PairwiseDistance()], [GradientOutput()]).double().eval()
    adapter = LAMMPS_MLIAP(model, ["Li", "O"])
    owners = np.array([0, 1, 1, 0], dtype=np.int32)
    data = periodic_graph(owners)
    expected = adapter.model({
        p.n_atoms: torch.tensor([2]), p.Z: torch.tensor([3, 8]), p.n_pairs: torch.tensor([data.npairs]),
        p.edge_idx: torch.tensor(np.stack([data.pair_i, owners[data.pair_j]], axis=1)),
        p.edge_diff: torch.tensor(data.rij),
    })
    adapter.compute_forces(data)
    assert not data.calls
    np.testing.assert_allclose(data.eatoms, expected[p.atomic_energy].detach().numpy(), atol=1e-10)
    np.testing.assert_allclose(data.forces[-1], expected[p.edge_forces].numpy(), atol=1e-10)


@pytest.mark.parametrize("nlocal", [0, 2])
def test_distributed_message_passing_requires_both_callbacks_even_without_ghosts(nlocal):
    adapter = LAMMPS_MLIAP(potential(), ["Li", "O"])
    data = SimpleNamespace(nlocal=nlocal, ntotal=nlocal, nprocs=2, npairs=0,
                           forward_exchange=lambda *args: pytest.fail("unexpected communication"),
                           reverse_exchange=None)
    with pytest.raises(ValueError, match="forward_exchange and reverse_exchange"):
        adapter.compute_forces(data)


def test_unregistered_message_layers_are_rejected_before_distributed_communication():
    model = potential()
    model.representation = torch.nn.Identity()
    model.representation.cutoff = 3.
    adapter = LAMMPS_MLIAP(model, ["Li", "O"])
    data = periodic_graph(np.array([0, 1, 1, 0]), nprocs=2)
    with pytest.raises(ValueError, match="register_message_passing"):
        adapter.compute_forces(data)
    assert not data.calls and not data.forces


def test_distributed_adapter_cannot_bypass_selected_head_restriction():
    adapter = LAMMPS_MLIAP(potential(), ["Li", "O"], head=1)
    data = periodic_graph(np.array([0, 1, 1, 0]), nprocs=2)
    with pytest.raises(ValueError, match="single MPI rank"):
        adapter.compute_forces(data)
    assert not data.calls and not data.forces


def test_single_rank_requires_owners_or_exchange_for_periodic_neighbors():
    adapter = LAMMPS_MLIAP(potential(), ["Li", "O"])
    data = periodic_graph(None, exchange=False)
    del data.tags
    with pytest.raises(ValueError, match="owner map or halo exchange"):
        adapter.compute_forces(data)
    data.single_rank_owner_map = np.array([0, 1, 1, 0])
    adapter.compute_forces(data)
    assert np.isfinite(data.energy) and not data.calls


def test_distributed_descriptor_uses_ghost_species_without_exchange():
    data = periodic_graph(None, exchange=False, nprocs=2)
    del data.tags
    LAMMPS_MLIAP(potential("mtp"), ["Li", "O"]).compute_forces(data)
    assert not data.calls and np.isfinite(data.energy)
    assert data.eatoms.shape == (2,) and data.forces[0].shape == (3, 3)


def test_local_tag_map_requires_unique_owned_ids():
    data = periodic_graph(None, exchange=False)
    data.tags.fill(71)
    with pytest.raises(ValueError, match="unique"):
        LAMMPS_MLIAP(potential(), ["Li", "O"]).compute_forces(data)


def test_missing_owners_retains_halo_and_malformed_map_fails(monkeypatch):
    monkeypatch.setenv("CURATOR_PAINN_SINGLE_RANK", "1")
    adapter = LAMMPS_MLIAP(potential(), ["Li", "O"])
    data = periodic_graph(np.array([0, 1, 1, 0], dtype=np.int32))
    del data.single_rank_owner_map
    adapter.compute_forces(data)
    assert data.calls == ["forward", "forward", "reverse", "reverse"]
    data.single_rank_owner_map = np.array([0, 1, -1, 0], dtype=np.int32)
    with pytest.raises(ValueError, match="owner map"):
        adapter.compute_forces(data)


def test_native_element_types_are_always_zero_based():
    adapter = LAMMPS_MLIAP(potential(), ["Li", "O"])
    data = SimpleNamespace(nlocal=1, ntotal=1, npairs=0, elems=np.array([1], dtype=np.int32),
                           zero_based_types=True)
    assert adapter._prepare_batch(data, False)[p.Z].tolist() == [8]


def test_exported_uncertainty_requires_runtime_storage():
    from curator.model.ensemble import EnsembleModel

    model = EnsembleModel([potential(), potential()], per_atom_uncertainty=True)
    adapter = LAMMPS_MLIAP(model, ["Li", "O"])
    adapter.require_uncertainty_bridge = True
    data = SimpleNamespace(nlocal=1, ntotal=1, npairs=0, elems=np.array([0]))
    with pytest.raises(RuntimeError, match="clear_uncertainties"):
        adapter.compute_forces(data)
    scalars, arrays = {}, {}
    data.clear_uncertainties = scalars.clear
    data.set_uncertainty = scalars.__setitem__
    with pytest.raises(RuntimeError, match="clear_uncertainty_arrays"):
        adapter.compute_forces(data)
    data.clear_uncertainty_arrays = arrays.clear
    data.set_uncertainty_array = arrays.__setitem__
    adapter.compute_forces(data)
    assert set(scalars) == set(adapter.scalar_uncertainty_output_keys)
    assert set(arrays) == set(adapter.per_atom_uncertainty_output_keys)
    assert all(x.shape == (1,) for x in arrays.values())

    # On the next timestep this rank owns no atoms. It still exchanges
    # messages for every ensemble member, but has no uncertainty to report.
    calls = []
    data.nlocal = data.ntotal = 0
    data.forward_exchange = lambda src, dst, width: calls.append("forward")
    data.reverse_exchange = lambda src, dst, width: calls.append("reverse")
    adapter.compute_forces(data)
    assert data.energy == 0 and not scalars and not arrays
    assert calls == ["forward", "forward", "reverse", "reverse"] * 2


def test_memory_limit_is_applied_to_selected_device(monkeypatch):
    calls = []
    monkeypatch.setattr(torch.cuda, "set_per_process_memory_fraction",
                        lambda value, device: calls.append((value, device)))
    monkeypatch.delenv("CURATOR_CUDA_MEMORY_FRACTION", raising=False)
    LAMMPS_MLIAP._configure_cuda_memory_fraction(2)
    assert not calls
    monkeypatch.setenv("CURATOR_CUDA_MEMORY_FRACTION", "0.45")
    LAMMPS_MLIAP._configure_cuda_memory_fraction(2)
    assert calls == [(0.45, 2)]
    monkeypatch.setenv("CURATOR_CUDA_MEMORY_FRACTION", "nan")
    with pytest.raises(ValueError, match="CURATOR_CUDA_MEMORY_FRACTION"):
        LAMMPS_MLIAP._configure_cuda_memory_fraction(2)


def test_host_exchange_only_on_distributed_partitions():
    owners = np.array([0, 1, 1, 0], dtype=np.int32)
    single = periodic_graph(owners, nprocs=1)
    single.host_exchange = True
    del single.single_rank_owner_map
    single.tags = np.array([71, 15, 15, 71])
    distributed = periodic_graph(owners, nprocs=2)
    distributed.host_exchange = True
    adapter = LAMMPS_MLIAP(potential(), ["Li", "O"])
    adapter.compute_forces(single)
    assert not single.calls
    adapter.compute_forces(distributed)
    assert distributed.calls == ["forward", "forward", "reverse", "reverse"]
    np.testing.assert_allclose(single.eatoms, distributed.eatoms, atol=1e-6)
    np.testing.assert_allclose(single.forces[0], distributed.forces[0], atol=1e-6)


def test_export_does_not_freeze_runtime_or_debug_paths(tmp_path, monkeypatch):
    monkeypatch.setenv("CURATOR_FORCE_CPU", "1")
    monkeypatch.setenv("CURATOR_MLIAP_DUMP_DIR", "private-export-directory")
    adapter = LAMMPS_MLIAP(potential(), ["Li", "O"])
    adapter.initialized = True
    adapter.step = 7
    filename = tmp_path / "model.pt"
    torch.save(adapter, filename)
    assert b"private-export-directory" not in filename.read_bytes()

    monkeypatch.delenv("CURATOR_FORCE_CPU")
    monkeypatch.setenv("CURATOR_MLIAP_DUMP_DIR", "current-process")
    loaded = torch.load(filename, weights_only=False, map_location="cpu")
    assert not loaded.config.force_cpu and loaded.config.debug_dump_dir == "current-process"
    assert not loaded.initialized and loaded.step == 0
    legacy = dict(adapter.__dict__, _fold_painn=False)
    del legacy["_message_passing"]
    loaded.__setstate__(legacy)
    assert loaded._message_passing
    assert not loaded.config.force_cpu and loaded.config.debug_dump_dir == "current-process"
    assert not loaded.initialized and loaded.step == 0
