"""Numerical contracts for owner folding and optional tensor compilation."""
import copy

import numpy as np
import pytest
import torch

from curator.data import properties as p
from curator.layer import CosineCutoff, GradientOutput, PairwiseDistance
from curator.model import EnsembleModel, NeuralNetworkPotential, Painn
from curator.simulate.lammps_mliap_interface import LAMMPS_MLIAP


def model(cutoff_fn=None):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(79)
        representation = Painn(3, 8, 4.0, 4, cutoff_fn=cutoff_fn).double()
    representation.species = ["Si", "O"]
    return NeuralNetworkPotential(
        representation, input_modules=[PairwiseDistance()],
        output_modules=[GradientOutput(model_outputs=[p.forces, p.virial])],
        model_outputs=[p.energy, p.forces, p.virial],
    ).eval()


class PeriodicData:
    nlocal = nlistatoms = 2
    ntotal = npairs = 4
    nprocs = 1
    eflag = 1

    def __init__(self, *, expose_owner_map=False):
        self.tags = np.array([101, 901, 901, 101])
        self.elems = np.array([0, 1, 1, 0])
        self.pair_i = np.array([0, 1, 0, 1])
        self.pair_j = np.array([1, 0, 2, 3])
        self.rij = np.array([[1.1, .2, .1], [-1.1, -.2, -.1],
                             [-2.9, .2, .1], [2.9, -.2, -.1]])
        self.owners = torch.tensor([0, 1, 1, 0])
        self.forward_calls = self.reverse_calls = 0
        if expose_owner_map:
            self.single_rank_owner_map = self.owners.int()
            self.owner_map_epoch = 1

    def forward_exchange(self, source, destination, width):
        destination.copy_(source[self.owners])
        self.forward_calls += 1

    def reverse_exchange(self, source, destination, width):
        destination.zero_()
        destination[:2].index_add_(0, self.owners, source)
        self.reverse_calls += 1

    def update_pair_forces(self, forces):
        self.edge_forces = torch.as_tensor(forces).clone()

    def reorder(self):
        # Same atom/edge counts, different local order and ghost ownership.
        self.tags = self.tags[[1, 0, 2, 3]]
        self.elems = self.elems[[1, 0, 2, 3]]
        old_to_new = np.array([1, 0, 2, 3])
        self.pair_i = old_to_new[self.pair_i]
        self.pair_j = old_to_new[self.pair_j]
        self.owners = torch.tensor([0, 1, 0, 1])
        if hasattr(self, "single_rank_owner_map"):
            self.single_rank_owner_map = self.owners.int()
            self.owner_map_epoch += 1


def reference(source, data):
    dtype = next(source.parameters()).dtype
    indices = torch.stack((torch.from_numpy(data.pair_i), torch.from_numpy(data.pair_j)), 1)
    return source({
        p.Z: torch.tensor([14, 8])[torch.from_numpy(data.elems[:2])],
        p.n_atoms: torch.tensor([2]), p.image_idx: torch.zeros(2, dtype=torch.long),
        p.positions: torch.zeros(2, 3, dtype=dtype),
        p.edge_idx: data.owners[indices], p.edge_diff: torch.as_tensor(data.rij, dtype=dtype).clone(),
    })


def check_parity(wrapper, data, expected, *, tolerance=1e-11):
    wrapper.compute_forces(data)
    force = torch.zeros(2, 3, dtype=torch.double)
    force.index_add_(0, data.owners[torch.from_numpy(data.pair_i)], data.edge_forces)
    force.index_add_(0, data.owners[torch.from_numpy(data.pair_j)], -data.edge_forces)
    virial = torch.einsum("ei,ej->ij", torch.from_numpy(data.rij), -data.edge_forces)
    for actual, target in (
        (torch.tensor(data.energy, dtype=torch.double), expected[p.energy].reshape(())),
        (force, expected[p.forces]),
        (virial.reshape(-1)[[0, 4, 8, 5, 2, 1]], expected[p.virial].reshape(-1)),
    ):
        torch.testing.assert_close(actual, target.double(), atol=tolerance, rtol=tolerance)


class NonzeroBoundaryCutoff(CosineCutoff):
    """Custom subclass whose attribute alone cannot promise a zero envelope."""
    def forward(self, distances):
        return torch.ones_like(distances)


@pytest.mark.parametrize("cutoff_fn", [CosineCutoff(4.0), CosineCutoff(6.0), NonzeroBoundaryCutoff(4.0)])
@pytest.mark.parametrize("compile_mode", [False, True])
def test_fp32_cutoff_rounding_preserves_custom_envelope_semantics(monkeypatch, cutoff_fn, compile_mode):
    monkeypatch.setenv("CURATOR_PAINN_SINGLE_RANK", "1")
    monkeypatch.setenv("CURATOR_PAINN_COMPILE", str(int(compile_mode)))
    if compile_mode:
        if not hasattr(torch, "compile"):
            pytest.skip("torch.compile unavailable")
        # Exercise the real AOT forward/backward while avoiding an expensive
        # CPU Inductor cold build in a numerical boundary regression.
        compile_blocks = Painn.compile_lammps_blocks
        monkeypatch.setattr(Painn, "compile_lammps_blocks", lambda self: compile_blocks(self, backend="aot_eager"))
    source = model(cutoff_fn=cutoff_fn).float()
    data = PeriodicData(expose_owner_map=True)
    data.rij[2:] = [[4.0 - 5e-8, 0., 0.], [-4.0 + 5e-8, 0., 0.]]
    assert np.all(np.linalg.norm(data.rij[2:], axis=1) < source.representation.cutoff)
    assert torch.all(torch.linalg.vector_norm(torch.tensor(data.rij[2:], dtype=torch.float32), dim=1) == 4.0)
    expected = reference(source, data)
    wrapper = LAMMPS_MLIAP(copy.deepcopy(source))
    check_parity(wrapper, data, expected, tolerance=1e-6)
    assert data.forward_calls == data.reverse_calls == 0
    assert hasattr(wrapper.model.representation, "_lammps_blocks") is compile_mode
    assert torch.count_nonzero(data.edge_forces[2:]) == 0
    if type(cutoff_fn) is not CosineCutoff or cutoff_fn.cutoff != 4.0:
        unmasked = copy.deepcopy(source)
        monkeypatch.setattr(unmasked.representation, "_apply_cutoff_mask", lambda *_: None)
        # This verifies that the fixture detects the previously lost mask.
        assert not torch.allclose(reference(unmasked, data)[p.energy], expected[p.energy])


def test_compile_request_requires_folded_graph(monkeypatch):
    monkeypatch.setenv("CURATOR_PAINN_COMPILE", "1")
    monkeypatch.setenv("CURATOR_PAINN_SINGLE_RANK", "0")
    wrapper = LAMMPS_MLIAP(model())
    with pytest.raises(RuntimeError, match="folded single-rank"):
        wrapper.compute_forces(PeriodicData())


def test_compile_after_owner_validation_then_reorder(monkeypatch):
    monkeypatch.setenv("CURATOR_PAINN_COMPILE", "1")
    monkeypatch.setenv("CURATOR_PAINN_SINGLE_RANK", "1")
    monkeypatch.setenv("CURATOR_PAINN_FUSED", "1")
    calls = []

    def capture(layer, **kwargs):
        calls.append(layer)
        return layer

    monkeypatch.setattr(torch, "compile", capture, raising=False)
    source = model()
    wrapper = LAMMPS_MLIAP(copy.deepcopy(source))
    data = PeriodicData()
    tags = data.tags
    data.tags = tags.astype(float) + .5
    with pytest.raises(ValueError, match="integers"):
        wrapper.compute_forces(data)
    assert not calls
    data.tags = tags
    check_parity(wrapper, data, reference(source, data))
    data.reorder()
    check_parity(wrapper, data, reference(source, data))
    assert len(calls) == 6
    assert data.forward_calls == data.reverse_calls == 0
    restored = copy.deepcopy(wrapper)
    assert not hasattr(restored, "_compile_painn")
    assert not hasattr(restored.model.representation, "_lammps_blocks")
    assert not hasattr(restored.model.output_modules[0], "_lammps_release_graph")
    data.nprocs = 2
    with pytest.raises(RuntimeError, match="folded single-rank"):
        wrapper.compute_forces(data)
    with pytest.raises(RuntimeError, match="standalone PaiNN"):
        LAMMPS_MLIAP(EnsembleModel([model(), model()]))._initialize_device(PeriodicData())


def test_compile_bypasses_hooked_layers_and_training(monkeypatch):
    with pytest.raises(RuntimeError, match="eval mode"):
        model().train().representation.compile_lammps_blocks()
    calls = []

    def capture(layer, **kwargs):
        def compiled(*args, **kwargs):
            calls.append(layer)
            return layer(*args, **kwargs)
        return compiled

    monkeypatch.setattr(torch, "compile", capture, raising=False)
    m = model()
    rep = m.representation
    rep.compile_lammps_blocks()
    hooks = []
    handle = rep.message_layers[0].register_forward_pre_hook(lambda *args: hooks.append(1))
    try:
        reference(m, PeriodicData())
    finally:
        handle.remove()
    assert hooks == [1] and len(calls) == 4
    assert rep.message_layers[0] not in calls and rep.update_layers[0] not in calls
    calls.clear()
    reference(m.train(), PeriodicData())
    assert not calls


def test_legacy_reload_drops_process_local_painn_flags():
    wrapper = LAMMPS_MLIAP(model())
    old = dict(wrapper.__dict__, _fold_painn=True, _compile_painn=True, _fold_local=True)
    wrapper.__setstate__(old)
    assert wrapper._message_passing and not wrapper.initialized
    assert not {"_fold_painn", "_compile_painn", "_fold_local"}.intersection(vars(wrapper))


@pytest.mark.skipif(not hasattr(torch, "compile"), reason="torch.compile unavailable")
def test_compiled_blocks_match_energy_force_and_preserve_reference_second_derivatives():
    source = model()
    compiled = copy.deepcopy(source)
    compiled.representation.compile_lammps_blocks(backend="aot_eager")
    compiled.output_modules[0]._lammps_release_graph = True
    data = PeriodicData()
    expected = reference(source, data)
    observed = reference(compiled, data)
    for key in (p.energy, p.forces, p.virial):
        torch.testing.assert_close(observed[key], expected[key], atol=1e-11, rtol=1e-11)
    assert source.state_dict().keys() == compiled.state_dict().keys()

    # Normal model callers can still differentiate forces through the model.
    source.train()
    compiled.train()
    result = reference(compiled, data)
    expected = reference(source, data)
    gradients = torch.autograd.grad(result[p.forces].square().sum(), tuple(compiled.parameters()), allow_unused=True)
    reference_gradients = torch.autograd.grad(expected[p.forces].square().sum(), tuple(source.parameters()), allow_unused=True)
    for actual, target in zip(gradients, reference_gradients):
        if target is None:
            assert actual is None
        else:
            torch.testing.assert_close(actual, target, atol=1e-10, rtol=1e-10)
    rebuilt = copy.deepcopy(compiled)
    assert not hasattr(rebuilt.representation, "_lammps_blocks")


@pytest.mark.parametrize("backend,override,threads", [
    ("inductor", None, 1), ("inductor", "3", 3), ("aot_eager", None, None),
])
def test_compile_thread_policy_uses_public_options(monkeypatch, backend, override, threads):
    monkeypatch.delenv("TORCHINDUCTOR_COMPILE_THREADS", raising=False)
    if override is not None:
        monkeypatch.setenv("TORCHINDUCTOR_COMPILE_THREADS", override)
    calls = []

    def compile_block(function, **options):
        calls.append(options)
        return function

    monkeypatch.setattr(torch, "compile", compile_block, raising=False)
    model().representation.compile_lammps_blocks(backend=backend)
    assert len(calls) == 6
    for options in calls:
        assert options["backend"] == backend
        if threads is None:
            assert "options" not in options
        else:
            assert options["options"] == {"compile_threads": threads}
