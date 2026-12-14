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
])
def test_native_reader_accepts_exported_model(cdesc_reader, tmp_path, kind, config):
    path = tmp_path / "model.cdesc"
    digest = export_cdesc(_model(kind, **config), path)
    result = subprocess.run([cdesc_reader, path], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert result.stdout == f"{4 if kind == 'mtp' else 1} {digest} H 4 8"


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


@pytest.mark.parametrize("kind", ["mtp", "nep", "ace", "cace", "dpa4c"])
def test_native_reader_rejects_invalid_payloads(cdesc_reader, tmp_path, kind):
    path = tmp_path / "model.cdesc"
    export_cdesc(_model(kind), path)
    original = path.read_bytes()
    fields = _records(original)

    def reject(data, reason):
        path.write_bytes(data)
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
    change(12, "I", 0x04030201, "endian")
    change(16, "I", 99, "model kind")
    change(20, "I", 2**32 - 1, "species count")
    change(24, "I", len(fields) + 1, "field count")
    change(49, "B", 1, "padding")
    change(64, "B", ord("H"), "species")
    change(fields[1][0] + 4, "B", 9, "invalid or duplicate")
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
