"""Physical round trips through the standard single-domain PaiNN exporter."""
import numpy as np
import pytest

jax = pytest.importorskip("jax")
pytest.importorskip("optax")
torch = pytest.importorskip("torch")
try:
    from jax import enable_x64
except ImportError:
    from jax.experimental import enable_x64

from curator.backends.jax.models.finetune import prepare_model
from curator.backends.jax.interop import export_torch, from_torch, to_torch
from curator.backends.jax.models.painn import PaiNN
from curator.backends.jax.tasks.calibration import Calibration
from curator.backends.jax.tasks.observables import physical, predict


def _batch(dtype):
    return {
        "positions": np.array([[0., 0., 0.], [1., 0., 0.], [0., 1.25, 0.]], dtype=dtype),
        "_image_index": np.array([0, 0, 0], np.int32),
        "_edge_index": np.array([[0, 1], [1, 0], [1, 2], [2, 1]], np.int32),
        "_cell_shift": np.zeros((4, 3), np.int32),
        "cell": np.eye(3, dtype=dtype)[None] * 6.,
        "atomic_numbers": np.array([1, 1, 8], np.int32),
        "n_atoms": np.array([3], np.int32),
        "graph_mask": np.ones(1, bool), "node_mask": np.ones(3, bool), "edge_mask": np.ones(4, bool),
    }


def _torch_predict(converted, batch):
    data = {name: torch.from_numpy(value.copy()) for name, value in batch.items()}
    data = {name: t.long() if t.dtype == torch.int32 else t for name, t in data.items()}
    edges = data["_edge_index"]
    data["_edge_difference"] = data["positions"][edges[:, 1]] - data["positions"][edges[:, 0]]
    return converted(data)


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_energy_and_force_export_with_merged_lora(tmp_path, dtype):
    with enable_x64(dtype == "float64"):
        model = prepare_model(PaiNN(6, 1, 4, 3.5), {"finetune": "lora"})
        params = model.initialize(37, dtype)
        for name in params:
            if name.endswith(".lora_B"):
                params[name] += 0.02
        calibration = Calibration(-0.73215, 1.72341)
        batch = _batch(dtype)
        e, f = calibration.physical(model.predict(params, batch), batch)
        torch_model = to_torch(model, params, calibration)
        outputs = _torch_predict(torch_model, batch)
        tol = 1e-6 if dtype == "float32" else 1e-11
        np.testing.assert_allclose(outputs["energy"].detach(), e, atol=tol, rtol=tol)
        np.testing.assert_allclose(outputs["forces"].detach(), f, atol=tol, rtol=tol)
        dest = tmp_path / "weights.pt"
        export_torch(model, params, calibration, dest)
        restored, weights, cal = from_torch(dest)
        assert restored == model.base
        e2, f2 = cal.physical(restored.predict(weights, batch), batch)
        np.testing.assert_allclose(e, e2, rtol=tol, atol=tol)
        np.testing.assert_allclose(f, f2, rtol=tol, atol=tol)


def test_only_explicit_trust_loads_python_models(tmp_path):
    model = PaiNN(4, 1, 3, 3.)
    params = model.initialize(7, "float32")
    nnp = to_torch(model, params, Calibration())
    path = tmp_path / "full.ckpt"
    torch.save({"model": nnp}, path)
    with pytest.raises(ValueError, match="trusted"):
        from_torch(path)
    converted, restored, _ = from_torch(path, trusted=True)
    assert converted == model
    for key, value in params.items():
        np.testing.assert_array_equal(restored[key], value)
    with pytest.raises(ValueError, match="cutoff"):
        from_torch(path, trusted=True, cutoff=10.)
    nnp.representation.message_layers[0].resnet = False
    with pytest.raises(ValueError, match="standard PaiNN"):
        from_torch(nnp)


def test_bare_weights_and_invalid_states():
    model = PaiNN(4, 1, 3, 3.)
    nnp = to_torch(model, model.initialize(0, "float32"), Calibration())
    bare = nnp.representation.state_dict()
    with pytest.raises(ValueError, match="cutoff"):
        from_torch(bare)
    restored, params, _ = from_torch(bare, cutoff=3.)
    assert restored == model
    assert set(params) == set(model.shapes())
    with pytest.raises(ValueError, match="version 1"):
        from_torch({"energy_derivative_scaling_version": 0, "state_dict": bare}, cutoff=3.)
    prefixed = {"model." + key: value for key, value in nnp.state_dict().items()}
    assert from_torch({"state_dict": prefixed}, cutoff=3.)[0] == model
    with pytest.raises(ValueError, match="Unsupported"):
        from_torch({**bare, "surplus": torch.zeros(1)}, cutoff=3.)
    with pytest.raises(ValueError, match="Nonfinite"):
        from_torch({**bare, "atom_embedding.weight": torch.full_like(bare["atom_embedding.weight"], torch.nan)}, cutoff=3.)


def test_jax_to_torchscript_and_mliap(tmp_path):
    model = PaiNN(4, 1, 3, 3.)
    params, cal = model.initialize(7, "float32"), Calibration(-0.2, 1.3)
    scripted = tmp_path / "compiled.pt"
    export_torch(model, params, cal, scripted, format="torchscript")
    metadata = {"cutoff": b""}
    loaded = torch.jit.load(str(scripted), map_location="cpu", _extra_files=metadata)
    assert float(metadata["cutoff"]) == model.cutoff
    batch = _batch("float32")
    # The last two edges cross an inclined cell boundary in opposite directions.
    batch["cell"][0, 0] = [2., .3, -.4]
    batch["_cell_shift"][2:, 0] = [1, -1]
    expected = physical(predict(model, params, batch, ("energy", "forces", "virial")), batch, cal)
    assert np.min(np.abs(expected["virial"])) > 1e-8
    src, dst = batch["_edge_index"].T
    vectors = batch["positions"][dst] - batch["positions"][src]
    vectors += batch["_cell_shift"] @ batch["cell"][0]
    outputs = loaded({
        "n_atoms": torch.tensor([len(batch["positions"])]),
        "atomic_numbers": torch.as_tensor(batch["atomic_numbers"]).long(),
        "_n_pairs": torch.tensor([len(src)]),
        "_edge_index": torch.as_tensor(batch["_edge_index"]).long(),
        "_edge_difference": torch.from_numpy(vectors),
    })
    for key, value in expected.items():
        np.testing.assert_allclose(outputs[key].detach(), value, atol=1e-6, rtol=1e-6)
    target = tmp_path / "lammps.pt"
    export_torch(model, params, cal, target, format="mliap", element_types=["H", "O"])
    artifact = torch.load(target, map_location="cpu", weights_only=False)
    assert artifact.__class__.__name__ == "LAMMPS_MLIAP"


def test_command_round_trip_without_optimizer_or_unsafe_deserialization(tmp_path):
    from curator.backends.jax.interop import main
    from curator.backends.jax.models import load_model

    model = PaiNN(4, 1, 3, 3.)
    params = model.initialize(9, "float32")
    weights = tmp_path / "input.pt"
    export_torch(model, params, Calibration(-0.25, 1.5), weights)
    npz = tmp_path / "converted.npz"
    main(["from-torch", str(weights), str(npz)])
    _, _, calibration, metadata = load_model(npz)
    assert metadata["weights_only"]
    assert calibration == Calibration(-0.25, 1.5)
    dest = tmp_path / "recovered.pt"
    main(["to-torch", str(npz), str(dest)])
    _, recovered, _ = from_torch(dest)
    for key, value in params.items():
        np.testing.assert_array_equal(value, recovered[key])
    with pytest.raises(SystemExit):
        main(["to-torch", str(npz), str(dest)])


def test_element_references_survive_physical_conversion():
    model = PaiNN(4, 1, 3, 3.)
    params = model.initialize(17, "float32")
    references = np.zeros(119)
    references[[1, 8]] = [-0.125, -1.75]
    calibration = Calibration(-0.25, 1.25, atomic_energies=references)
    converted = to_torch(model, params, calibration)
    batch = _batch("float32")
    actual = _torch_predict(converted, batch)
    expected = calibration.physical(model.predict(params, batch), batch)
    for key, value in zip(("energy", "forces"), expected):
        np.testing.assert_allclose(actual[key].detach(), value, rtol=1e-6, atol=1e-6)
    _, _, recovered = from_torch(converted)
    assert recovered == calibration
    with pytest.raises(ValueError, match="single domain"):
        to_torch(model, params, Calibration(shift=(1., 2.), scale=(1., 2.)))


def test_deploy_single_domain_jax_run_uses_ema_and_rejects_capped_graph(tmp_path):
    from curator.commands.deploy import deploy_main
    from curator.backends.jax import checkpoint
    from curator.backends.jax.models import save_weights
    from curator.simulate.lammps_package import read_manifest

    model = PaiNN(6, 1, 4, 3.5)
    ema = model.initialize(37, "float32")
    raw = model.initialize(91, "float32")
    calibration = Calibration(-0.45, 1.67)
    run = tmp_path / "jax"
    path = save_weights(run / "checkpoints" / "best.npz", model, raw, calibration, "float32")
    info = checkpoint.metadata(path)
    checkpoint.save(path, info, raw, ema, None)
    flags = ["--target", "lammps", "--backend", "torchscript", "--target-path",
             str(tmp_path / "out"), "--element-types", "O", "H"]
    manifest = deploy_main([str(run), *flags])
    metadata = read_manifest(manifest)
    saved = torch.jit.load(str(manifest.parent / metadata["payload"]["path"]))
    actual = _torch_predict(saved, _batch(np.float32))
    expected = _torch_predict(to_torch(model, ema, calibration), _batch(np.float32))
    for name in ("energy", "forces"):
        torch.testing.assert_close(actual[name], expected[name])
    info["topology"]["max_neighbors"] = 8
    checkpoint.save(path, info, raw, ema, None)
    with pytest.raises(ValueError, match="capped JAX"):
        deploy_main([str(path), *flags])

    from curator.backends.jax.interop import main

    target = tmp_path / "legacy.pt"
    for fmt in ("mliap", "torchscript"):
        with pytest.raises(ValueError, match="capped JAX"):
            main(["to-torch", str(path), str(target), "--format", fmt, "--element-types", "O", "H"])
        assert not target.exists()
    # Weight conversion alone does not select an external neighbor list.
    main(["to-torch", str(path), str(target), "--format", "weights"])
    assert target.is_file()


@pytest.mark.parametrize("kwargs", [
    {"message_residual_scale": 0.5},
    {"atomic_number_offset": 1},
    {"state_vector_scale": 2.0},
    {"inner_product_scale": 0.75},
    {"norm_eps": 1e-6},
    {"layer_scales": [0.8]},
    {"cutoff_before_filter": True},
])
def test_unsupported_painn_options_are_not_silently_dropped(kwargs):
    from curator.model import Painn

    with pytest.raises(ValueError, match="standard PaiNN"):
        from_torch(Painn(1, 8, 4., **kwargs))
