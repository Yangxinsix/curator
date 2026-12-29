"""The deployment archive contains only effective, calibrated EMA weights."""

from dataclasses import asdict
import json
import subprocess
import sys

import numpy as np
import pytest

jax = pytest.importorskip("jax")

from curator.backends.jax import checkpoint
from curator.backends.jax.lammps.payload import export_payload, read_payload
from curator.backends.jax.models import enable_x64, load_model, model_from_spec, save_weights
from curator.backends.jax.models.painn import PaiNN
from curator.backends.jax.registry import TARGETS
from curator.backends.jax.tasks.calibration import Calibration


@pytest.fixture(autouse=True)
def cpu():
    with jax.default_device(jax.devices("cpu")[0]):
        yield


def _spec(family):
    if family in ("mace", "nep", "nequip", "allegro", "dpa4c"):
        pytest.importorskip("e3nn_jax")
    options = {
        "painn": dict(num_features=6, num_basis=3, num_interactions=1),
        "nep": dict(angular_cutoff=4., typewise_network=True),
        "dpa4c": dict(channels=8, n_radial=4, readout_hidden_features=[8]),
        "mtp": dict(n_max=2, max_level=8),
        "mace": dict(num_features=3, num_interactions=1, lmax=1, correlation=2),
        "nequip": dict(num_features=4, num_interactions=2),
        "allegro": dict(feature_dim=8, num_features=4, num_interactions=1),
        "esen": dict(feature_dim=8, num_interactions=1),
    }
    return dict(name=family, representation=dict(cutoff=3., **options[family]), domains=["dataset-name"],
                species=[1, 8], avg_num_neighbors=3.)


def _write(path, spec, *, dtype="float32", **overrides):
    model = model_from_spec(spec)
    ema = model.initialize(37, dtype)
    for key in ema:
        if key.endswith(".lora_B"):
            ema[key] += .02
    raw = {k: np.zeros_like(v) for k, v in ema.items()}
    cal = Calibration(shift=-.4, scale=1.5, atomic_energies=np.arange(119) * .03)
    info = dict(format=checkpoint.FORMAT, model=spec, dtype=dtype, calibration=asdict(cal),
                topology={"cutoff": 5., "max_neighbors": None}, statistics={"species": [1, 8]},
                progress={"step": 1}, splits={"train": [3, 7]}, last_model_path="private-run-path")
    path.parent.mkdir(parents=True, exist_ok=True)
    checkpoint.save(path, {**info, **overrides}, raw, ema, [np.int32(1)])
    return model, ema, cal


@pytest.mark.parametrize("family", TARGETS.values())
def test_deploy_ema_only_and_preserve_species_order(tmp_path, family):
    source = tmp_path / "run" / "checkpoints" / "best.npz"
    model, ema, cal = _write(source, _spec(family))
    path = tmp_path / "output" / "model.npz"
    result = export_payload(tmp_path / "run", path, species=["O", "H"])
    assert result == read_payload(path)
    assert result["family"] == family and result["dtype"] == "float32"
    assert result["model_species"] == ["H", "O"] and result["species"] == ["O", "H"]
    assert result["cutoff"] == (4. if family == "nep" else 3.)
    assert result["cutoffs"] == {"radial": 3., "angular": result["cutoff"]}
    restored, params, calibration, metadata = load_model(path)
    assert restored == model and calibration == cal and metadata["weights_only"]
    if family == "mace":
        assert "backend" not in metadata["model"]["representation"]
    assert not {"statistics", "splits", "progress", "last_model_path"}.intersection(metadata)
    assert "dataset-name" not in json.dumps(metadata)
    with np.load(path, allow_pickle=False) as archive:
        assert set(archive.files) == {"metadata", *("ema." + name for name in ema)}
    for name in ema:
        np.testing.assert_array_equal(params[name], ema[name])
    with pytest.raises(ValueError, match="training checkpoint"):
        read_payload(source)


def test_fp64_lora_folds_into_effective_ema_without_losing_calibration(tmp_path):
    source, path = tmp_path / "source.npz", tmp_path / "model.npz"
    spec = dict(_spec("painn"), finetune="lora", wrapper=dict(lora_rank=2, lora_alpha=3.))
    with enable_x64(True):
        model, params, cal = _write(source, spec, dtype="float64")
        expected = model.effective_params(params)
        assert any(not np.array_equal(expected[k], params[k]) for k in expected)
    with enable_x64(False):
        assert export_payload(source, path)["dtype"] == "float64"
        restored, weights, calibration, _ = load_model(path)
    assert restored == model.base and calibration == cal
    assert set(weights) == set(expected)
    for name, value in expected.items():
        assert weights[name].dtype == np.float64
        np.testing.assert_array_equal(weights[name], value)


def test_painn_infers_training_species_or_requires_explicit_symbols(tmp_path):
    source, path = tmp_path / "source.npz", tmp_path / "model.npz"
    model, params, cal = _write(source, asdict(PaiNN(6, 1, 3, 3.)))
    assert export_payload(source, path)["species"] == ["H", "O"]
    save_weights(source, model, params, cal, "float32")
    with pytest.raises(ValueError, match="element-types"):
        export_payload(source, path)
    assert export_payload(source, path, ["O", "H"])["model_species"] == ["O", "H"]
    # The embedded LAMMPS process can inspect the archive before selecting a device.
    subprocess.run([sys.executable, "-c", """
import sys
from curator.backends.jax.lammps.payload import read_payload
assert read_payload(sys.argv[1])["species"] == ["O", "H"]
assert "jax" not in sys.modules and "torch" not in sys.modules
""", str(path)], check=True)


@pytest.mark.parametrize("species", [[], "HO", ["H"], ["H", "H"], ["H", "X"], ["C", "O"], [1, 8]])
def test_invalid_lammps_species(tmp_path, species):
    source = tmp_path / "source.npz"
    _write(source, _spec("painn"))
    with pytest.raises(ValueError, match="species"):
        export_payload(source, tmp_path / "model.npz", species=species)


@pytest.mark.parametrize("change, message", [
    ({"model": {"name": "qeq"}}, "QEq"),
    ({"force_output_strategy": "direct"}, "direct force"),
    ({"model": {"output_modules": {"forces": {"_target_": "curator.layer.DirectForceOutput"}}}}, "Direct"),
    ({"model": {"domains": ["first", "second"]}}, "Multi-domain"),
    ({"calibration": {"version": 1, "shift": [0., 1.]}}, "Multi-domain"),
    ({"topology": {"cutoff": 4., "max_neighbors": 8}}, "capped JAX"),
    ({"topology": {"cutoff": 4., "bidirectional": False}}, "full, directed"),
    ({"topology": {"cutoff": 2.}}, "cutoff"),
    ({"dtype": "float16"}, "float32 or float64"),
])
def test_reject_incompatible_models_before_publish(tmp_path, change, message):
    source, path = tmp_path / "source.npz", tmp_path / "model.npz"
    _write(source, _spec("painn"), **change)
    with pytest.raises(ValueError, match=message):
        export_payload(source, path)
    assert not path.exists()


def test_corrupt_or_pickled_arrays_never_replace_a_working_payload(tmp_path):
    source, path = tmp_path / "source.npz", tmp_path / "model.npz"
    _write(source, _spec("painn"))
    result = export_payload(source, path)
    with np.load(source, allow_pickle=False) as archive:
        arrays = dict(archive)
    key = "ema.atom_embedding.weight"
    for bad in [np.full_like(arrays[key], np.nan), arrays[key][:-1], np.array([object()])]:
        np.savez(source, **{**arrays, key: bad})
        with pytest.raises(ValueError, match="finite|Incompatible|allow_pickle=False"):
            export_payload(source, path)
        assert read_payload(path) == result

    with np.load(path, allow_pickle=False) as archive:
        clean = dict(archive)
    np.savez(path, **{**clean, key: clean[key] + .125})
    with pytest.raises(ValueError, match="checksum"):
        read_payload(path)
    np.savez(path, **clean, **{"raw.extra": np.ones(1)})
    with pytest.raises(ValueError, match="only metadata"):
        read_payload(path)


def test_repack_checks_payload_integrity_and_preserves_lammps_order(tmp_path):
    source, path = tmp_path / "source.npz", tmp_path / "model.npz"
    copy = tmp_path / "copy.npz"
    _write(source, _spec("painn"))
    with pytest.raises(ValueError, match="separate"):
        export_payload(source, source)
    result = export_payload(source, path, ["O", "H"])
    assert export_payload(path, copy) == result
    assert read_payload(copy)["species"] == ["O", "H"]
    with np.load(path, allow_pickle=False) as archive:
        arrays = dict(archive)
    arrays["ema.atom_embedding.weight"] += .125
    np.savez(path, **arrays)
    with pytest.raises(ValueError, match="checksum"):
        export_payload(path, copy)
    assert read_payload(copy) == result


def test_reject_unrelated_npz(tmp_path):
    path = tmp_path / "data.npz"
    np.savez(path, positions=np.ones((2, 3)))
    with pytest.raises(ValueError, match="checkpoint metadata"):
        read_payload(path)
    with pytest.raises(ValueError, match="checkpoint metadata"):
        export_payload(path, tmp_path / "model.npz")
