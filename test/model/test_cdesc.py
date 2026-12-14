"""CDESC v1 bytes, training-time calibration and rejection boundaries."""

import hashlib
from pathlib import Path
import shutil
import struct
import subprocess

import numpy as np
import pytest
import torch

from curator.data.properties import HeadConfig
from curator.layer import GlobalRescaleShift, GradientOutput, PairwiseDistance
from curator.model import ACE, CACE, MTP, NEP, NeuralNetworkPotential, Painn
from curator.model.dpa4c import DPA4C
from curator.model.descriptor.cdesc import (
    COMMON_FIELD_IDS, MODEL_FIELD_IDS, export_cdesc, read_cdesc, write_cdesc,
)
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
    elif kind == "ace":
        rep = ACE(**kwargs, **dict({"n_max": 2, "l_max": 1, "correlation": 2}, **config))
    elif kind == "cace":
        rep = CACE(**kwargs, **dict({
            "num_raw_radial": 2, "num_radial": 2, "l_max": 2,
            "correlation": 2, "embedding_dim": 2, "readout_hidden_features": [5],
        }, **config))
    elif kind == "dpa4c":
        del kwargs["avg_num_neighbors"]
        rep = DPA4C(**kwargs, **dict({
            "channels": 8, "l_max": 2, "radial_modes": 0, "n_radial": 4,
            "readout_hidden_features": [96, 96, 96],
        }, **config))
    else:
        rep = NEP(**kwargs, n_max_radial=1, n_max_angular=2, **config)
    return NeuralNetworkPotential(
        rep, [PairwiseDistance()],
        [GradientOutput(model_outputs=["forces", "virial"]), _scale(references={"O": -.7, "H": 1.1})],
    ).eval()


def _ace_model(**kwargs):
    return _model("ace", **kwargs)


def _cace_model(activation="silu", **kwargs):
    return _model("cace", readout_activation=activation, **kwargs)


def _dpa4c_model(**kwargs):
    return _model("dpa4c", **kwargs)


_LAYOUT = {"nep": (1, 18), "ace": (2, 21), "cace": (3, 26), "mtp": (4, 14), "dpa4c": (5, 27)}


def _decode(data, kind, expected_digest):
    # Independent unpacking using the native file layout and numeric IDs.
    header = struct.unpack_from("<8sIIIIIIQ", data)
    kind_id, count = _LAYOUT[kind]
    assert header == (b"CDESC\0\0\0", 1, 0x01020304, kind_id, 2, count, 0, len(data))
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
    ("ace", {"cutoff_fn": "cosine"}), ("cace", {"readout_activation": "silu"}), ("dpa4c", {}),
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
    elif kind == "ace":
        from curator.model.ace_backend import _NATIVE_BACKEND as ace
        for i, value in enumerate(ace._packed(rep)):
            np.testing.assert_array_equal(fields[203 + i], value.detach())
        assert fields[214] == 1
    elif kind == "cace":
        from curator.model.cace_backend import _NATIVE_BACKEND as cace
        for i, value in enumerate(cace._packed(rep)):
            np.testing.assert_array_equal(fields[303 + i], value.detach())
        assert fields[316] == 1
    elif kind == "dpa4c":
        np.testing.assert_array_equal(fields[500], [8, 4, 4, 4, 2])
        np.testing.assert_array_equal(fields[518], [70, 96, 96, 96, 1])
        np.testing.assert_array_equal(fields[506], rep.element_embedding.weight.detach())
        np.testing.assert_array_equal(fields[515], rep.calibration_inv_std)
        assert fields[503].shape == (2001, 8, 3)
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


@pytest.mark.parametrize("activation,code", [("identity", 0), ("silu", 1), ("tanh", 2)])
def test_cdesc_cace_readout_weights_match_runtime(tmp_path, activation, code):
    model = _cace_model(activation)
    path = tmp_path / "cace.cdesc"
    digest = export_cdesc(model, path)
    fields = _decode(path.read_bytes(), "cace", digest)
    assert fields[316] == code
    descriptor = torch.randn(3, model.representation.descriptor_dim)
    value = descriptor
    weight_offset = bias_offset = 0
    dims = fields[317].tolist()
    for index, (inputs, outputs) in enumerate(zip(dims, dims[1:])):
        count = inputs * outputs
        weight = torch.tensor(fields[318][weight_offset:weight_offset + count])
        bias = torch.tensor(fields[319][bias_offset:bias_offset + outputs])
        value = value @ weight.reshape(inputs, outputs) + bias
        if index < len(dims) - 2:
            if activation == "silu":
                value = torch.nn.functional.silu(value)
            elif activation == "tanh":
                value = torch.tanh(value)
        weight_offset += count
        bias_offset += outputs
    torch.testing.assert_close(value, model.representation.readout(descriptor))


@pytest.mark.parametrize("kind,config,match", [
    ("ace", {"radial_basis": "sine"}, "Bessel"),
    ("cace", {"radial_basis": "sine"}, "Bessel"),
    ("cace", {"trainable_radial": True}, "fixed Bessel"),
    ("cace", {"embedding_dim": 5}, "dimensions"),
    ("dpa4c", {"readout_hidden_features": [64]}, "SiLU"),
    ("dpa4c", {"readout_activation": "tanh"}, "SiLU"),
    ("dpa4c", {"channels": 32}, "Nano"),
])
def test_cdesc_rejects_unsupported_descriptor_profiles(tmp_path, kind, config, match):
    path = tmp_path / "invalid.cdesc"
    with pytest.raises(ValueError, match=match):
        export_cdesc(_model(kind, **config), path)
    assert not path.exists()


def test_cdesc_rejects_unrepresentable_cace_readouts(tmp_path):
    from curator.layer import Dense
    from curator.layer.wrappers.scalar import build_scalar_linear

    model = _cace_model()
    model.representation.readout[0].activation = torch.nn.ReLU()
    with pytest.raises(ValueError, match="activation"):
        export_cdesc(model, tmp_path / "cace-relu.cdesc")

    model = _cace_model()
    model.representation.readout[0].linear.weight_multiplier = 2.0
    with pytest.raises(ValueError, match="multipliers"):
        export_cdesc(model, tmp_path / "cace-multiplier.cdesc")

    model = _cace_model()
    model.representation.readout[-1] = Dense(5, 2)
    with pytest.raises(ValueError, match="one scalar"):
        export_cdesc(model, tmp_path / "cace-vector.cdesc")

    model = _cace_model()
    model.representation.readout[0] = torch.nn.Linear(model.representation.descriptor_dim, 5)
    with pytest.raises(ValueError, match="Dense/ScalarLinear"):
        export_cdesc(model, tmp_path / "cace-linear.cdesc")

    model.representation.readout[0] = build_scalar_linear(
        model.representation.descriptor_dim, 5, use_elora=True, rank=2, alpha=2., activation=torch.nn.SiLU()
    )
    with pytest.raises(ValueError, match="unmerged LoRA"):
        export_cdesc(model, tmp_path / "cace-elora.cdesc")
    model.representation.readout[0].merge_elora()
    assert len(export_cdesc(model, tmp_path / "cace-merged-elora.cdesc")) == 64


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
    (lambda m: m.output_modules.append(GradientOutput(model_outputs=["stress"])), "at most one"),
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


@pytest.mark.parametrize("relation", ["physical_contributions", "normalized_copies"])
def test_cdesc_never_drops_output_corrections(tmp_path, relation):
    model = _model()
    model.output_modules[-1] = GlobalRescaleShift(
        heads=model.output_modules[-1].heads,
        **{relation: [dict(source="qeq_energy", destination="energy", scale_like="energy")]},
    )
    path = tmp_path / "invalid.cdesc"
    with pytest.raises(ValueError, match="physical contributions or normalized copies"):
        export_cdesc(model, path)
    assert not path.exists()


def test_cdesc_rejects_incompatible_mtp_basis(tmp_path):
    with pytest.raises(ValueError, match="Bessel"):
        export_cdesc(_model("mtp", radial_basis="sine"), tmp_path / "sine.cdesc")
    model = _model("mtp")
    model.representation.basis_moment_0.fill_(-1)
    with pytest.raises(ValueError, match="basis channel"):
        export_cdesc(model, tmp_path / "invalid.cdesc")


@pytest.fixture(scope="module")
def cdesc_reader(tmp_path_factory):
    compiler = shutil.which("c++")
    if compiler is None:
        pytest.skip("Native CDESC tests require a C++ compiler")
    interface = Path(__file__).resolve().parents[2] / "interface" / "native"
    binary = tmp_path_factory.mktemp("cdesc") / "reader"
    probe = """
    #include "curator_cdesc.h"
    #include <iostream>
    int main(int, char **argv) {
      using namespace curator::cdesc;
      try {
        const auto file = read_cdesc(argv[1]);
        std::cout << file.model_kind << " " << file.parameter_sha256 << " "
                  << file.species[0] << " " << scalar_field<float>(file.fields, 1, 1)
                  << " " << required_field(file.fields, 9).data.size();
        return 0;
      } catch (const std::runtime_error &error) {
        std::cerr << error.what();
        return 1;
      }
    }
    """
    build = subprocess.run(
        [compiler, "-std=c++17", "-I", interface, interface / "curator_cdesc.cpp",
         "-x", "c++", "-", "-lcrypto", "-o", binary],
        input=probe, capture_output=True, text=True,
    )
    if "openssl/evp.h: No such file" in build.stderr or "cannot find -lcrypto" in build.stderr:
        pytest.skip("Native CDESC tests require the OpenSSL development package")
    assert build.returncode == 0, build.stderr
    return binary


@pytest.mark.parametrize("kind,config", [
    ("mtp", {}), ("nep", {"typewise_network": True}), ("nep", {"include_q_222": False}),
    ("ace", {}), ("ace", {"correlation": 4}), ("cace", {}), ("cace", {"correlation": 1}),
    ("dpa4c", {}),
])
def test_native_reader_accepts_exported_model(cdesc_reader, tmp_path, kind, config):
    path = tmp_path / "model.cdesc"
    digest = export_cdesc(_model(kind, **config), path)
    result = subprocess.run([cdesc_reader, path], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert result.stdout == f"{_LAYOUT[kind][0]} {digest} H 4 8"


@pytest.mark.parametrize("kind", _LAYOUT)
def test_raw_round_trip_preserves_export_bytes_and_digest(tmp_path, kind):
    path = tmp_path / "model.cdesc"
    digest = export_cdesc(_model(kind), path)
    source = path.read_bytes()
    expected = _decode(source, kind, digest)
    artifact = read_cdesc(path)
    fields = artifact.pop("fields")
    assert artifact == {"version": 1, "model_kind": kind, "species": ["H", "O"], "parameter_sha256": digest}
    ids = {**COMMON_FIELD_IDS, **MODEL_FIELD_IDS[kind]}
    assert {ids[name] for name in fields} == expected.keys()
    for name, value in fields.items():
        assert value.device.type == "cpu"
        assert value.numpy().dtype == expected[ids[name]].dtype
        np.testing.assert_array_equal(value.numpy(), expected[ids[name]])
    assert bytes(fields.pop("parameter_sha256").tolist()).hex() == digest
    # The writer computes the digest and sorts by numeric field ID, independent
    # of insertion order and whether callers supply names or numbers.
    numbered = {ids[k]: v for k, v in reversed(fields.items())}
    for values in (fields, numbered):
        assert write_cdesc(path, kind, artifact["species"], values) == digest
        assert path.read_bytes() == source


def test_dpa4c_raw_pair_modulation_requires_two_species_axes(tmp_path):
    path = tmp_path / "model.cdesc"
    export_cdesc(_dpa4c_model(), path)
    fields = read_cdesc(path)["fields"]
    del fields["parameter_sha256"]
    fields["pair_scale"] = torch.ones(2, 8)
    with pytest.raises(ValueError, match="pair modulation"):
        write_cdesc(path, "dpa4c", ["H", "O"], fields)


def _records(data):
    """Locate the record headers and data slices for controlled corruptions."""
    pos = 40 + 2 * 16  # the H/O fixture uses two one-byte symbols
    records = {}
    while pos < len(data):
        key, _, rank, _, size, _ = struct.unpack_from("<IBBHQQ", data, pos)
        payload = pos + 24 + 8 * rank
        records[key] = (pos, payload, payload + size)
        pos = (payload + size + 7) // 8 * 8
    return records


@pytest.mark.parametrize("kind", _LAYOUT)
@pytest.mark.parametrize("reader", ["python", "cpp"])
def test_native_reader_rejects_invalid_payloads(request, tmp_path, kind, reader):
    # The Python cases run even on hosts without a compiler or libcrypto.
    cdesc_reader = request.getfixturevalue("cdesc_reader") if reader == "cpp" else None
    path = tmp_path / "model.cdesc"
    export_cdesc(_model(kind), path)
    original = path.read_bytes()
    fields = _records(original)

    def reject(data, reason):
        path.write_bytes(data)
        if cdesc_reader is None:
            with pytest.raises(ValueError, match=f"(?i){reason}"):
                read_cdesc(path)
            return
        result = subprocess.run([cdesc_reader, path], capture_output=True, text=True)
        assert result.returncode == 1 and reason in result.stderr, result

    def change(offset, dtype, value, reason, *, rehash=False):
        data = bytearray(original)
        struct.pack_into("<" + dtype, data, offset, value)
        if rehash:
            # Shape, finiteness and index checks must work even with a valid digest.
            digest = hashlib.sha256()
            for key, (start, _, end) in fields.items():
                if key >= 100:
                    digest.update(data[start:end])
            _, start, end = fields[10]
            data[start:end] = digest.digest()
        reject(data, reason)

    reject(original[:16], "truncated")
    reject(original[:-8], "file size")
    trailing = bytearray(original + bytes(8))
    struct.pack_into("<Q", trailing, 32, len(trailing))
    reject(trailing, "trailing")
    change(12, "I", 0x04030201, "endian")
    change(16, "I", 99, "model kind")
    change(20, "I", 2**32 - 1, "species count")
    change(24, "I", len(fields) + 1, "field count")
    change(49, "B", 1, "padding")
    change(64, "B", ord("H"), "species")
    change(fields[1][0] + 4, "B", 9, "invalid or duplicate")
    change(fields[1][0] + 5, "B", 5, "invalid or duplicate")
    change(fields[1][0] + 6, "H", 1, "invalid or duplicate")
    change(fields[1][0] + 16, "Q", 1, "invalid or duplicate")
    change(fields[1][2], "B", 3, "padding")
    change(fields[3][0], "I", 1, "duplicate")
    change(fields[8][0], "I", 999, "missing required")
    change(fields[9][0] + 8, "Q", 2**64 - 1, "byte count")
    change(fields[9][0] + 24, "Q", 2**64 - 1, "shape")
    change(fields[9][1], "f", float("nan"), "non-finite")
    change(fields[10][1], "B", original[fields[10][1]] ^ 1, "parameter_sha256")
    floats = {"nep": 100, "ace": 200, "cace": 300, "mtp": 400, "dpa4c": 503}
    first = fields[floats[kind]][1]
    change(first, "B", original[first] ^ 1, "parameter_sha256")
    change(first, "f", float("inf"), "non-finite", rehash=True)
    if kind == "mtp":
        change(fields[403][1], "i", 17, "family", rehash=True)
        change(fields[404][1], "i", -1, "basis index", rehash=True)
        change(fields[404][1], "i", 4, "basis index", rehash=True)
        change(fields[404][1] + 4, "i", 0, "basis index", rehash=True)
        change(fields[405][1], "i", 33, "radial metadata", rehash=True)
    elif kind == "ace":
        change(fields[203][1], "i", -1, "channel index", rehash=True)
        change(fields[204][1] + 4, "i", -1, "offsets", rehash=True)
        change(fields[205][1], "i", 100, "angular index", rehash=True)
        change(fields[205][1] + 16, "i", -1, "path index", rehash=True)
        change(fields[208][1], "i", 0, "path counts", rehash=True)
    elif kind == "cace":
        change(fields[303][1], "i", 9, "exponent", rehash=True)
        change(fields[304][1], "i", 10, "angular degree", rehash=True)
        change(fields[305][1], "i", -1, "term index", rehash=True)
        change(fields[308][1], "i", 5, "angular term", rehash=True)
        change(fields[317][1], "i", 0, "readout width", rehash=True)
    elif kind == "dpa4c":
        change(fields[500][1], "i", 16, "profile", rehash=True)
        change(fields[502][1], "f", 0.0, "radial table", rehash=True)
        change(fields[512][1], "i", -1, "bispectrum index", rehash=True)
        change(fields[515][1], "f", 0.0, "calibration", rehash=True)
        change(fields[518][1], "i", 71, "readout width", rehash=True)
    else:
        change(fields[4][1], "i", 5, "angular metadata")
        change(fields[5][1], "B", 2, "boolean")
        change(fields[7][1], "B", 1, "shape")
        change(fields[102][0] + 4, "B", 2, "shape or dtype", rehash=True)
