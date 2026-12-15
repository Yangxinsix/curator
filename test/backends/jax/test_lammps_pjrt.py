"""Compile the deployed StableHLO bytes directly on CPU, with no model arguments."""

import hashlib
from pathlib import Path

import numpy as np
import pytest

jax = pytest.importorskip("jax")
pytest.importorskip("jax.export")

from curator.backends.jax.lammps.kernel import make_kernel
from curator.backends.jax.lammps.pjrt import export_stablehlo, validate_capacity
from curator.backends.jax.models import enable_x64
from curator.backends.jax.registry import TARGETS
from test_lammps_payload import _spec, _write


def _compile(data, device):
    client = device.client
    if hasattr(client, "compile_and_load"):
        return client.compile_and_load(data, [device])
    return client.compile(data)


@pytest.mark.parametrize("family,dtype,platform", [
    *((name, "float32", "cuda") for name in TARGETS.values()),
    ("painn", "float64", "cpu"),
])
def test_pjrt_packed_kernel_matches_calibrated_ema(tmp_path, family, dtype, platform):
    device = jax.devices("cpu")[0]
    spec = _spec(family)
    if dtype == "float64":
        spec.update(finetune="lora", wrapper=dict(lora_rank=2, lora_alpha=3.))
    source = tmp_path / "run" / "checkpoints" / "best.npz"
    with jax.default_device(device), enable_x64(dtype == "float64"):
        model, ema, calibration = _write(source, spec, dtype=dtype)

    path = tmp_path / "package" / "model.mlirbc"
    with enable_x64(dtype != "float64"), jax.default_matmul_precision("default"):
        info = export_stablehlo(tmp_path / "run", path, max_atoms=4, max_edges=8,
                                species=["O", "H"], platform=platform)
        assert jax.config.jax_default_matmul_precision == "default"
    assert list(path.parent.iterdir()) == [path]
    assert (info["family"], info["dtype"], info["platform"]) == (family, dtype, platform)
    assert info["species"] == ["O", "H"] and info["model_species"] == ["H", "O"]
    assert (info["max_atoms"], info["max_edges"]) == (4, 8)
    source.unlink()

    # Run the very same CUDA-targeted artifact on CPU. These kernels contain
    # only portable operations, with no Python callbacks or extra weight inputs.
    data = path.read_bytes()
    assert hashlib.sha256(data).hexdigest() == info["sha256"]
    assert b"custom_call" not in data and str(Path(__file__).resolve()).encode() not in data
    if family == "painn" and dtype == "float32":
        from jaxlib.mlir import ir
        from jaxlib.mlir.dialects import stablehlo

        with ir.Context() as context:
            stablehlo.register_dialect(context)
            module = stablehlo.deserialize_portable_artifact(context, data)
            dots = [line for line in str(module).splitlines() if "stablehlo.dot_general" in line]
            assert dots and all("HIGHEST, HIGHEST" in line for line in dots)
    executable = _compile(data, device)

    z = np.array([1, 8, 1, -200], np.int32)
    edges = np.array([[2, 1], [1, 2], [0, 2], [2, 0], [1, 0], [0, 1], [0, 2], [-1, 90]], np.int32)
    pos = np.array([[.2, .3, .5], [1.15, .45, .36], [1.45, 1.52, .47]], dtype)
    dr = np.full((8, 3), np.nan, dtype)
    i, j = edges[:6].T
    dr[:6] = pos[j] - pos[i]
    tolerance = 3e-5 if dtype == "float32" else 1e-11
    reference = make_kernel(model, calibration)
    with jax.default_device(device), enable_x64(dtype == "float64"), jax.default_matmul_precision("highest"):
        for n, m in ((3, 6), (3, 2), (1, 0), (0, 0)):
            packed = np.concatenate((np.array([n, m], np.int32), z, edges.ravel()))
            result, = executable.execute([jax.device_put(packed, device), jax.device_put(dr, device)])
            output = np.asarray(result)
            assert output.shape == (4 + 3 * 8,) and output.dtype == dtype
            atomic, gradient = reference(ema, z, edges, dr, np.int32(n), np.int32(m))
            expected = np.concatenate((atomic, gradient.ravel()))
            np.testing.assert_allclose(output, expected, atol=tolerance, rtol=tolerance, equal_nan=False)
            np.testing.assert_array_equal(output[n:4], 0)
            np.testing.assert_array_equal(output[4 + 3 * m:], 0)


def test_geometry_independent_model_keeps_the_displacement_input(tmp_path):
    device = jax.devices("cpu")[0]
    spec = _spec("painn")
    spec["representation"]["num_interactions"] = 0
    source, path = tmp_path / "isolated.npz", tmp_path / "model.mlirbc"
    with jax.default_device(device):
        _write(source, spec)
    export_stablehlo(source, path, max_atoms=2, max_edges=2)
    executable = _compile(path.read_bytes(), device)
    graph = np.array([2, 2, 8, 1, 0, 1, 1, 0], np.int32)
    dr = np.array([[1., 0., 0.], [-1., 0., 0.]], np.float32)
    output, = executable.execute([jax.device_put(graph, device), jax.device_put(dr, device)])
    np.testing.assert_array_equal(output[2:], 0)


@pytest.mark.parametrize("n,m", [(0, 1), (1, -1), (2., 1), (1, True), (None, 3)])
def test_invalid_pjrt_capacity_rejected_before_reading_weights(tmp_path, n, m):
    with pytest.raises(ValueError, match="positive integers"):
        export_stablehlo(tmp_path, tmp_path / "model.mlirbc", max_atoms=n, max_edges=m)


def test_pjrt_atom_indices_and_flat_buffer_lengths_must_fit_lammps():
    mask, limit = 2**29 - 1, 2**31 - 1
    validate_capacity(mask, (limit - mask) // 3)
    validate_capacity(1, limit // 3)  # Edge counts can exceed NEIGHMASK.
    with pytest.raises(ValueError, match="NEIGHMASK"):
        validate_capacity(mask + 1, 1)
    with pytest.raises(ValueError, match="int32"):
        validate_capacity(limit - 3, 1)  # Only 2 + N + 2*M exceeds INT_MAX.
    with pytest.raises(ValueError, match="int32"):
        validate_capacity(1, limit // 3 + 1)  # Only N + 3*M exceeds INT_MAX.


def test_invalid_export_preserves_existing_program_and_source(tmp_path):
    source = tmp_path / "bad.npz"
    with jax.default_device(jax.devices("cpu")[0]):
        _write(source, _spec("painn"), model={"name": "qeq"})
    path = tmp_path / "model.mlirbc"
    path.write_bytes(b"prior program")
    with pytest.raises(ValueError, match="separate"):
        export_stablehlo(source, source, max_atoms=2, max_edges=2)
    with pytest.raises(ValueError, match="QEq"):
        export_stablehlo(source, path, max_atoms=2, max_edges=2)
    assert path.read_bytes() == b"prior program"
