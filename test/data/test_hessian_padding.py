"""A change of bucket must not change Torch curvature labels or training."""

import pytest
import torch
from torch import nn

from curator.data import collate_atoms_data, properties as p
from curator.data.padding import micro_pad, physical_batch
from curator.layer import CosineCutoff, EnergyHessianOutput, GradientOutput, PairwiseDistance, PolynomialCutoff
from curator.layer._energy_hessian import EnergyHessianSample, get_full_energy_hessian
from curator.model.base import NeuralNetworkPotential
from curator.model.painn import Painn
from curator.train.model_output import DistillOutput, ModelOutput


_BUCKETS = [dict(graphs=6, atoms=9, edges=16)]
_PROBES = p.energy_hessian_probe_vectors
_PROJECTED = p.energy_hessian_projected
_TEACHER = "teacher_" + p.energy_hessian


def _frame(n):
    pos = torch.rand(n, 3, dtype=torch.float64, generator=torch.Generator().manual_seed(n))
    edges = (~torch.eye(n, dtype=torch.bool)).nonzero()
    return {p.n_atoms: torch.tensor([n]), p.Z: torch.ones(n, dtype=torch.long), p.positions: pos,
            p.edge_idx: edges, p.n_pairs: torch.tensor([len(edges)]), "weight": .7}


def _batch(mode):
    frames = [_frame(n) for n in (2, 3, 1)]
    # The middle structure has no teacher. It still occupies three atom slots.
    for frame, n in [(frames[0], 2), (frames[2], 1)]:
        if mode == "projected":
            frame[_PROBES] = torch.arange(6 * n, dtype=torch.float64).reshape(2, n, 3) / 7
            frame["teacher_" + _PROJECTED] = .4 * frame[_PROBES]
        else:
            key = p.energy_hessian if mode == "dense" else _TEACHER
            frame[key] = .4 * torch.eye(n * 3, dtype=torch.float64).reshape(n, 3, n, 3)
    if mode == "dense":
        frames[0][p.energy_hessian][0, 0, 1, 0] = torch.nan
    if mode == "projected":
        frames[0]["teacher_" + _PROJECTED][0, 0, 1] = torch.nan
    batch = collate_atoms_data(frames)
    batch["keep"] = torch.tensor([True, False, True, True, True, True])
    return batch


def _task(mode):
    if mode == "dense":
        return EnergyHessianOutput(), ModelOutput(p.energy_hessian, nn.MSELoss())
    if mode == "sampled":
        indices = p.energy_hessian_sample_indices
        return (
            EnergyHessianOutput(num_samples=2, mask_key="keep", vectorize=False,
                                model_outputs=[p.energy_hessian_sampled, indices]),
            DistillOutput(mode, None, p.energy_hessian_sampled, _TEACHER, sample_index_key=indices,
                          sample_fn=EnergyHessianSample(mask_key="keep")),
        )
    dynamic = mode.startswith("dynamic")
    return (
        EnergyHessianOutput(num_probes=2, vectorize=False, normalize_probes=dynamic,
                            probe_distribution="rademacher" if mode == "dynamic_sign" else "gaussian",
                            model_outputs=[_PROJECTED, _PROBES]),
        DistillOutput(mode, None, _PROJECTED, _TEACHER if dynamic else "teacher_" + _PROJECTED,
                      teacher_projection_probe_key=_PROBES if dynamic else None),
    )


@pytest.mark.parametrize("cutoff_type", [CosineCutoff, PolynomialCutoff])
def test_dense_cutoff_hessian_gradients_after_warmup(cutoff_type):
    cutoff = cutoff_type(3.)
    xyz = torch.tensor([[0., 0., 0.], [1.1, .2, .3], [2.1, .6, .1]], dtype=torch.double)
    pairs = torch.tensor([[1, 0], [2, 0], [1, 2]])

    def evaluate(vectorize, padded=False):
        pos = (nn.functional.pad(xyz, (0, 0, 0, 2)) if padded else xyz.clone()).requires_grad_()
        mask = torch.arange(5) < 3 if padded else None
        radius = (pos[pairs[:, 0]] - pos[pairs[:, 1]]).norm(dim=1)
        weight = pos.new_tensor(1., requires_grad=True)
        energy = (weight * radius * cutoff(radius)).sum()
        forces, = torch.autograd.grad(-energy, pos, create_graph=True)
        hessian = get_full_energy_hessian(forces, pos, create_graph=True, vectorize=vectorize, node_mask=mask)
        loss = hessian.square().sum()
        gradient, = torch.autograd.grad(loss, weight)
        return loss.detach(), gradient, hessian.detach()[:3, :, :3, :]

    # A scripted cutoff can change its backward graph after profiling, even
    # when the Hessian itself stays correct. H is linear in weight, so the
    # derivative of ||H||² at weight=1 must equal twice the loss.
    expected = evaluate(False)
    assert expected[0] > 0
    torch.testing.assert_close(expected[1], 2 * expected[0], rtol=1.e-10, atol=1.e-11)
    for padded in (False, True, False, True):
        torch.testing.assert_close(evaluate(True, padded), expected, rtol=1.e-10, atol=1.e-11)


@pytest.mark.parametrize("cutoff_type", [CosineCutoff, PolynomialCutoff])
def test_cutoff_torchscript_matches_eager(cutoff_type):
    cutoff = cutoff_type(3.)
    deployed = torch.jit.script(cutoff)
    radius = torch.tensor([.7, 1.5, 2.9, 3., 4.], dtype=torch.double, requires_grad=True)

    def evaluate(module):
        values = module(radius)
        derivative, = torch.autograd.grad(values.sum(), radius)
        return values, derivative

    torch.testing.assert_close(evaluate(deployed), evaluate(cutoff))


@pytest.mark.parametrize("mode,count", [
    ("dense", 44), ("sampled", 12), ("projected", 17), ("dynamic", 18), ("dynamic_sign", 18),
])
def test_padded_hessian_loss_count_and_gradients(mode, count):
    head, objective = _task(mode)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(19)
        model = NeuralNetworkPotential(
            Painn(num_interactions=1, num_features=4, num_basis=3, cutoff=3.),
            [PairwiseDistance(compute_distance_from_R=True)],
            [GradientOutput(grad_on_edge_diff=False, grad_on_positions=True), head],
        ).double()
    batch = _batch(mode)
    padded = micro_pad(batch, buckets=_BUCKETS)
    physical = physical_batch(padded)
    for key in batch["targets"]:
        assert padded["targets"][key] is padded[key]
        assert physical["targets"][key] is physical[key]
        assert padded["masks"][key].tolist() == [True, False, True, False, False, False]
        torch.testing.assert_close(physical[key], batch[key], equal_nan=True)
        if key.endswith(p.energy_hessian):
            assert padded[key].shape == (9, 3, 9, 3)
            assert not padded[key][6:].any() and not padded[key][:, :, 6:].any()
        else:
            assert padded[key].shape == (2, 9, 3)
            assert not padded[key][:, 6:].any()

    def evaluate(data, expected):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(71)
            pred = model(data)
            loss, observed = objective.calculate_loss(pred, data)
            assert observed == expected
            rng = torch.get_rng_state()
        grads = torch.autograd.grad(loss, tuple(model.parameters()), allow_unused=True)
        return pred, loss.detach(), rng, grads

    baseline, loss, rng, grads = evaluate(batch, count)
    predicted, actual, advanced, actual_grads = evaluate(padded, count)
    assert torch.equal(advanced, rng)
    torch.testing.assert_close(actual, loss, atol=1.e-11, rtol=1.e-10)
    assert any(g is not None and g.abs().sum() > 0 for g in grads)
    torch.testing.assert_close(actual_grads, grads, atol=1.e-11, rtol=1.e-10)
    restored = physical_batch({**padded, **predicted})
    for key in head.model_outputs:
        torch.testing.assert_close(restored[key], baseline[key], atol=1.e-11, rtol=1.e-10)
        if isinstance(predicted[key], list):
            assert all(not block.numel() for block in predicted[key][3:])
        elif key == p.energy_hessian:
            assert not predicted[key][6:].any() and not predicted[key][:, :, 6:].any()
        else:
            assert not predicted[key][:, 6:].any()

    # A repeated DDP tail batch retains labels, but contributes no gradients.
    replica = micro_pad(dict(_batch(mode), graph_mask=torch.zeros(3, dtype=torch.bool)), buckets=_BUCKETS)
    _, loss, _, grads = evaluate(replica, 0)
    assert loss == 0 and all(grad is None or not grad.any() for grad in grads)


def test_flat_probes_preserve_probe_count_without_creating_dense_labels():
    batch = collate_atoms_data([_frame(2)])
    vectors = torch.arange(24).reshape(4, 2, 3)
    batch["teacher_" + _PROBES] = vectors
    padded = micro_pad(batch, atom_multiple=8, edge_multiple=8)
    assert padded["teacher_" + _PROBES].shape == (4, 8, 3)
    assert _TEACHER not in padded and p.energy_hessian not in padded
    torch.testing.assert_close(physical_batch(padded)["teacher_" + _PROBES], vectors)


@pytest.mark.parametrize("key,shape", [
    (p.energy_hessian, (2, 3, 1, 3)), ("teacher_" + _PROJECTED, (1, 3, 3)),
    (_PROBES, (3, 2)), (p.energy_hessian_sampled, (3, 2, 3)),
])
def test_unsupported_or_misaligned_hessian_labels_fail_before_training(key, shape):
    batch = collate_atoms_data([_frame(2)])
    batch["targets"][key] = torch.zeros(shape)
    with pytest.raises(ValueError, match=key):
        micro_pad(batch, buckets=_BUCKETS)
