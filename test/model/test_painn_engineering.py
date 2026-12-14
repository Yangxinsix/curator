import math

import torch
from torch import nn

from curator.data import properties
from curator.layer import (
    PairwiseDistance,
    ResidualAdd,
    ScaledSiLU,
    VarianceScale,
)
from curator.model import NeuralNetworkPotential, Painn
from e3nn import o3


class _CountingBasis(nn.Module):
    def __init__(self, num_basis):
        super().__init__()
        self.num_basis = num_basis
        self.irreps_out = o3.Irreps(f"{num_basis}x0e")
        self.calls = 0

    def forward(self, distances):
        self.calls += 1
        return distances.unsqueeze(-1).expand(-1, self.num_basis)


def _batch():
    return {
        properties.positions: torch.tensor(
            [[0.0, 0.0, 0.0], [1.1, 0.2, 0.0], [0.1, 1.0, 0.3]]
        ),
        properties.Z: torch.tensor([1, 6, 8]),
        properties.n_atoms: torch.tensor([3]),
        properties.cell: torch.eye(3).unsqueeze(0),
        properties.edge_idx: torch.tensor(
            [[0, 1], [1, 0], [0, 2], [2, 0], [1, 2], [2, 1]]
        ),
    }


def test_painn_computes_shared_radial_encoding_once():
    basis = _CountingBasis(5)
    model = NeuralNetworkPotential(
        representation=Painn(
            num_interactions=3,
            num_features=8,
            cutoff=5.0,
            num_basis=5,
            radial_basis=basis,
            reuse_geometry=True,
        ),
        input_modules=[PairwiseDistance(compute_distance_from_R=True)],
        model_outputs=[properties.energy],
    )

    prediction = model(_batch())

    assert prediction[properties.energy].shape == (1,)
    assert basis.calls == 1


def test_painn_composes_optional_engineering_components():
    representation = Painn(
        num_interactions=2,
        num_features=8,
        cutoff=5.0,
        activation=ScaledSiLU,
        scalar_norm=nn.LayerNorm,
        message_residual_scale=1 / math.sqrt(2),
        state_vector_scale=1 / math.sqrt(3),
        message_vector_scale=1 / math.sqrt(8),
        inner_product_scale=1 / math.sqrt(8),
        scalar_update_scale=1 / math.sqrt(2),
        norm_eps=1e-8,
        vector_bias=False,
        layer_scales=[None, 1.25],
    )

    assert isinstance(representation.message_layers[0].scalar_norm, nn.LayerNorm)
    assert isinstance(representation.message_layers[0].scalar_message_mlp[1], ScaledSiLU)
    assert isinstance(representation.message_residuals[0], ResidualAdd)
    assert representation.message_residuals[0].scale.item() == torch.tensor(
        1 / math.sqrt(2)
    ).item()
    assert isinstance(representation.layer_scales[0], VarianceScale)
    assert not bool(representation.layer_scales[0].fitted.item())
    assert representation.layer_scales[1].scale.item() == 1.25
    assert representation.update_layers[0].update_U.bias is None


def test_painn_defaults_use_stable_equivariant_updates_without_residual_state():
    representation = Painn(
        num_interactions=2,
        num_features=8,
        cutoff=5.0,
    )

    assert representation.norm_eps == 1e-8
    assert representation.update_layers[0].update_U.bias is None
    assert not any(
        key.startswith("message_residuals.")
        for key in representation.state_dict()
    )


def test_painn_export_preserves_engineering_components():
    source = Painn(
        num_interactions=1,
        num_features=8,
        cutoff=5.0,
        activation=ScaledSiLU,
        scalar_norm=nn.LayerNorm,
        layer_scales=[1.5],
    )

    rebuilt = Painn(**source.export_init_kwargs())

    assert isinstance(rebuilt.message_layers[0].scalar_norm, nn.LayerNorm)
    assert isinstance(rebuilt.message_layers[0].scalar_message_mlp[1], ScaledSiLU)
    assert rebuilt.layer_scales[0].scale.item() == 1.5


def test_painn_supports_explicit_atomic_number_indexing_and_update_order():
    representation = Painn(
        num_interactions=1,
        num_features=8,
        cutoff=5.0,
        num_elements=83,
        atomic_number_offset=1,
        update_scalar_first=True,
    )

    assert representation.atom_embedding.num_embeddings == 83
    assert representation.atomic_number_offset == 1
    assert representation.update_layers[0].scalar_first


def test_custom_geometry_is_only_shared_on_request():
    basis = _CountingBasis(4)
    model = NeuralNetworkPotential(
        Painn(3, 8, 5., num_basis=4, radial_basis=basis),
        input_modules=[PairwiseDistance(compute_distance_from_R=True)],
    )
    model(_batch())
    assert basis.calls == 3


def test_painn_engineering_keeps_position_derivatives_and_scripts():
    from curator.layer import GradientOutput, reset_linear
    from curator.train import fit_variance_scales

    torch.manual_seed(57)
    rep = Painn(
        2, 8, 5., num_basis=4, activation=ScaledSiLU, scalar_norm=nn.LayerNorm,
        message_residual_scale=.7, state_vector_scale=.9, message_vector_scale=.8,
        inner_product_scale=.6, scalar_update_scale=.75, norm_eps=1.e-6,
        update_scalar_first=True, layer_scales=[None, 1.25], linear_initializer=reset_linear,
    )
    model = NeuralNetworkPotential(
        rep, [PairwiseDistance(compute_distance_from_R=True)], [GradientOutput()],
    )
    fitted = fit_variance_scales(model, [_batch()], reset=False)
    assert fitted["representation.layer_scales.0"] > 0.
    assert fitted["representation.layer_scales.1"] == 1.25
    prediction = model(_batch())
    prediction[properties.forces].square().sum().backward()
    assert torch.isfinite(rep.message_layers[0].scalar_norm.weight.grad).all()
    assert torch.count_nonzero(rep.update_layers[1].update_U.weight.grad)
    expected = model.eval()(_batch())
    torch.testing.assert_close(torch.jit.script(model)(_batch()), expected)
    rebuilt = model.clone_with_representation(Painn(**rep.export_init_kwargs()))
    rebuilt.load_state_dict(model.state_dict(), strict=True)
    torch.testing.assert_close(rebuilt(_batch()), expected)


def test_offset_embedding_handles_padding_without_negative_indices():
    from curator.layer import DirectForceOutput

    model = NeuralNetworkPotential(
        Painn(1, 8, 5., num_elements=8, atomic_number_offset=1),
        [PairwiseDistance(compute_distance_from_R=True)], [DirectForceOutput()],
    )
    batch = _batch()
    batch[properties.Z][-1] = 0
    batch["node_mask"] = torch.tensor([True, True, False])
    result = model(batch)
    assert torch.isfinite(result[properties.forces]).all()
    assert not torch.count_nonzero(result[properties.forces][-1])


def test_vector_bias_breaks_equivariance_and_is_rejected():
    import pytest

    with pytest.raises(ValueError, match="rotation equivariance"):
        Painn(1, 8, 5., vector_bias=True)


def test_load_legacy_shared_radial_encoding_and_delta_blocks(tmp_path):
    from curator.layer import GradientOutput, RadialBasisEdgeEncoding

    torch.manual_seed(83)
    rep = Painn(2, 8, 5., cutoff_before_filter=True, message_residual_scale=0.7, layer_scales=[1., .8])
    model = NeuralNetworkPotential(
        rep, [PairwiseDistance(compute_distance_from_R=True)], [GradientOutput()],
    ).eval()
    expected = model(_batch())

    # In the agent-curator layout the parent owned both the radial encoding
    # and the residuals, and each message/update returned a delta.
    rep.radial_encoding = RadialBasisEdgeEncoding(
        rep.message_layers[0].radial_basis, rep.message_layers[0].cutoff_fn,
    )
    del rep.cutoff_fn, rep.radial_basis, rep._reuse_geometry, rep.cutoff_before_filter
    for message, update in zip(rep.message_layers, rep.update_layers):
        del message.cutoff_fn, message.radial_basis, message.cutoff_before_filter
        message.resnet = False
        update.resnet = False
    checkpoint = tmp_path / "legacy.pt"
    torch.save(model, checkpoint)
    restored = torch.load(checkpoint, weights_only=False)
    torch.testing.assert_close(restored(_batch()), expected)
    torch.testing.assert_close(torch.jit.script(restored)(_batch()), expected)
