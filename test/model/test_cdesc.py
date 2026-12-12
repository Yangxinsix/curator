"""CDESC v1 bytes, training-time calibration and rejection boundaries."""

import hashlib
import struct

import numpy as np
import pytest
import torch

from curator.data.properties import HeadConfig
from curator.layer import GlobalRescaleShift, GradientOutput, PairwiseDistance
from curator.model import MTP, NEP, NeuralNetworkPotential, Painn
from curator.model.descriptor.cdesc import export_cdesc
from curator.model.mtp_backend import _NATIVE_BACKEND


def _scale(scale=2.5, shift=.3, references=None):
    return GlobalRescaleShift([HeadConfig(
        "energy", is_atomwise=True, atomwise_key="atomic_energy", reduction="sum",
        scale_by=scale, shift_by=shift, per_species_shift=references,
    )])


def _model(kind="nep", **config):
    torch.manual_seed(19)
    kwargs = dict(species=["O", "H"], avg_num_neighbors=3.5, cutoff=4.)
    if kind == "mtp":
        rep = MTP(**kwargs, n_max=2, max_level=8, **config)
    else:
        rep = NEP(**kwargs, n_max_radial=1, n_max_angular=2, **config)
    return NeuralNetworkPotential(
        rep, [PairwiseDistance()],
        [GradientOutput(model_outputs=["forces", "virial"]), _scale(references={"O": -.7, "H": 1.1})],
    ).eval()


def _decode(data, kind, expected_digest):
    # Independent unpacking using the native file layout and numeric IDs.
    header = struct.unpack_from("<8sIIIIIIQ", data)
    assert header == (b"CDESC\0\0\0", 1, 0x01020304, 4 if kind == "mtp" else 1,
                      2, 14 if kind == "mtp" else 18, 0, len(data))
    pos = 40
    for symbol in (b"H", b"O"):
        assert data[pos:pos + 16] == struct.pack("<II", 1, 0) + symbol + bytes(7)
        pos += 16
    fields = {}
    digest = hashlib.sha256()
    for _ in range(header[5]):
        start = pos
        key, dtype, rank, reserved, size, flags = struct.unpack_from("<IBBHQQ", data, pos)
        assert reserved == flags == 0
        shape = struct.unpack_from(f"<{rank}Q", data, pos + 24)
        pos += 24 + rank * 8
        fields[key] = np.frombuffer(data[pos:pos+size], {1: "<f4", 2: "<i4", 3: "u1"}[dtype]).reshape(shape)
        pos += size
        if key >= 100:
            digest.update(data[start:pos])
        padding = -pos % 8
        assert data[pos:pos+padding] == bytes(padding)
        pos += padding
    assert pos == len(data)
    assert digest.hexdigest() == expected_digest == fields[10].tobytes().hex()
    return fields


def _graph():
    return {
        "n_atoms": torch.tensor([3]), "atomic_numbers": torch.tensor([1, 8, 1]),
        "_edge_index": torch.tensor([[0, 1], [1, 0], [1, 2], [2, 1]]),
        "_edge_difference": torch.tensor([[1., .2, -.3], [-1., -.2, .3], [.1, .8, .4], [-.1, -.8, -.4]]),
    }


@pytest.mark.parametrize("kind,config", [
    ("mtp", {"cutoff_fn": "cosine"}), ("mtp", {"cutoff_fn": "polynomial"}),
    ("nep", {"typewise_network": True}), ("nep", {"include_q_1111": True}),
])
def test_cdesc_payload_matches_physical_model(kind, config, tmp_path):
    model = _model(kind, **config)
    path = tmp_path / "model.cdesc"
    digest = export_cdesc(model, path)
    fields = _decode(path.read_bytes(), kind, digest)
    rep = model.representation
    assert fields[1] == rep.cutoff and fields[3] == rep.avg_num_neighbors.item()
    assert fields[8] == 2.5
    np.testing.assert_allclose(fields[9], [1.4, -.4])
    if kind == "mtp":
        family, index = _NATIVE_BACKEND._packed(rep)
        for i, tensor in enumerate((rep.embeddings["radial"].basis.bessel_weights,
                                    rep.linear_coefficients, rep.atomic_bias, family, index)):
            np.testing.assert_array_equal(fields[400+i], tensor.detach())
        assert fields[408] == (rep.cutoff_fn_name == "cosine")
    else:
        for i, name in enumerate(("radial_coefficients", "angular_coefficients", "hidden_weight",
                                  "hidden_bias", "type_hidden_bias", "output_weight", "atomic_bias",
                                  "q_222_coefficients")):
            np.testing.assert_array_equal(fields[100+i], getattr(rep, name).detach())
        assert fields[7] == rep.typewise_network

    physical = model(_graph())
    raw = NeuralNetworkPotential(rep, [PairwiseDistance()], [
        GradientOutput(model_outputs=["forces", "virial"]),
    ]).eval()
    normalized = raw(_graph())
    for key in ("energy", "forces", "virial"):
        expected = fields[8] * normalized[key].detach().numpy()
        if key == "energy":
            expected += fields[9][[0, 1, 0]].sum()
        np.testing.assert_allclose(physical[key].detach(), expected, atol=1e-6, rtol=1e-6)
    data = path.read_bytes()
    assert export_cdesc(raw, path) == digest
    assert path.read_bytes() != data  # calibration is outside the parameter digest


def test_cdesc_v1_golden_bytes(tmp_path):
    rep = NEP(
        cutoff=3., angular_cutoff=2.5, avg_num_neighbors=4., species=["H"], l_max=1,
        n_max_radial=0, n_max_angular=0, basis_size_radial=0, basis_size_angular=0,
        num_neurons=1, include_q_222=False,
    )
    with torch.no_grad():
        rep.radial_coefficients.fill_(1.)
        rep.angular_coefficients.fill_(2.)
        rep.hidden_weight.copy_(torch.tensor([[3., 4.]]))
        rep.hidden_bias.fill_(5.)
        rep.type_hidden_bias.fill_(6.)
        rep.output_weight.fill_(7.)
        rep.atomic_bias.fill_(8.)
    model = NeuralNetworkPotential(rep, [PairwiseDistance()], [GradientOutput(), _scale(2., .25)])
    path = tmp_path / "golden.cdesc"
    export_cdesc(model, path)
    assert len(path.read_bytes()) == 776
    assert hashlib.sha256(path.read_bytes()).hexdigest() == (
        "f461c9fd3b1abb9d1ded39115c3e8037a94e99b42f69d38c856b1d8dbca0dbb1"
    )


@pytest.mark.parametrize("change,match", [
    (lambda m: m.double(), "float32"),
    (lambda m: m.set_energy_derivative_scaling(0), "version 1"),
    (lambda m: m.output_modules.append(torch.nn.Identity()), "output transform"),
    (lambda m: m.output_modules.append(GradientOutput()), "at most one"),
    (lambda m: m.model_outputs.append("charges"), "derivatives"),
    (lambda m: setattr(m, "heads", ["energy", "forces"]), "single energy head"),
    (lambda m: setattr(m.output_modules[-1], "_initialized", False), "uninitialized"),
    (lambda m: m.output_modules[-1].atomic_scales[0].enabled.fill_(True), "per-species"),
    (lambda m: setattr(m.output_modules[-1].shifts[0], "data_key", "energy"), "rescaling"),
    (lambda m: m.output_modules[-1].shifts[0].shift.fill_(float("inf")), "non-finite"),
    (lambda m: m.representation.hidden_bias.fill_(float("nan")), "non-finite"),
    (lambda m: m.representation.species.reverse(), "species order"),
    (lambda m: m.representation.z_to_type.fill_(0), "species order"),
    (lambda m: setattr(m.representation, "l_max", 5), "l_max"),
    (lambda m: setattr(m.representation, "num_neurons", 129), "hidden layer"),
    (lambda m: setattr(m.representation, "typewise_network", True), "hidden_weight shape"),
    (lambda m: setattr(m, "representation", Painn(1, 4, 4.)), "MTP or NEP"),
])
def test_cdesc_rejects_unsupported_models_before_writing(tmp_path, change, match):
    model = _model()
    with torch.no_grad():
        change(model)
    path = tmp_path / "invalid.cdesc"
    with pytest.raises(ValueError, match=match):
        export_cdesc(model, path)
    assert not path.exists()


def test_cdesc_rejects_incompatible_mtp_basis(tmp_path):
    with pytest.raises(ValueError, match="Bessel"):
        export_cdesc(_model("mtp", radial_basis="sine"), tmp_path / "sine.cdesc")
    model = _model("mtp")
    model.representation.basis_moment_0.fill_(-1)
    with pytest.raises(ValueError, match="basis channel"):
        export_cdesc(model, tmp_path / "invalid.cdesc")
