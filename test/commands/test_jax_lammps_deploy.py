"""Exercise the JAX package contract without starting LAMMPS or using a GPU."""

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from typing import get_args, get_type_hints

import pytest

from curator.api import deploy, inspect_model
from curator.commands.deploy import deploy_main
from curator.simulate.lammps_package import export_lammps_package, read_manifest, validate_capabilities


@pytest.fixture
def weights(tmp_path):
    jax = pytest.importorskip("jax")
    from curator.backends.jax.models import save_weights
    from curator.backends.jax.models.painn import PaiNN
    from curator.backends.jax.tasks.calibration import Calibration

    with jax.default_device(jax.devices("cpu")[0]):
        model = PaiNN(4, 2, 3, 3.5)
        params = model.initialize(7, "float32")
        source = tmp_path / "run" / "checkpoints" / "best.npz"
        return save_weights(source, model, params, Calibration(-.45, 1.67), "float32")


def test_cli_publishes_portable_jax_run(weights, tmp_path):
    from curator.backends.jax.lammps import load_unified
    from curator.backends.jax.lammps.payload import read_payload

    out = tmp_path / "out"
    path = deploy_main([str(weights.parents[1]), "--target", "lammps", "--backend", "jax",
                        "--element-types", "O", "H", "--target-path", str(out)])
    assert path == out / "model.json"
    weights.unlink()
    info = read_manifest(path)
    assert info["backend"] == "jax" and info["family"] == "painn"
    assert info["species"] == ["O", "H"] and info["units"] == "metal"
    assert info["head"] is None and info["ensemble_size"] == 1 and "fallback" not in info
    assert info["payload"]["format"] == "npz"
    payload = out / info["payload"]["path"]
    digest = hashlib.sha256(payload.read_bytes()).hexdigest()
    assert digest == info["payload"]["sha256"] and payload.name == f"model-{digest}.npz"
    assert read_payload(payload).items() <= info.items()
    assert inspect_model(out)["parameter_sha256"] == info["parameter_sha256"]
    adapter = load_unified(payload)
    assert adapter.element_types == info["species"] and 2 * adapter.rcutfac == info["cutoff"] == 3.5

    runtime = info["runtime"]
    assert runtime["newton"] == "on" and runtime["mpi"] and not runtime["kokkos_required"]
    assert runtime["mpi_host_only"] and runtime["mpi_ghost_semantics"] == "owned_energy_ghost_reverse"
    assert runtime["python_required"] and not runtime["libtorch_required"]
    assert runtime["required_lammps_packages"] == ["CURATOR", "ML-IAP", "PYTHON"]
    assert runtime["jax"] and runtime["jaxlib"] and "pytorch" not in runtime
    outputs = {"energy", "forces", "atomic_energy", "virial", "atomic_virial"}
    assert set(info["capabilities"]["outputs"]) == outputs
    for kokkos in (True, False):
        validate_capabilities(info, required_outputs=outputs, kokkos=kokkos)
    validate_capabilities(info, mpi_ranks=2, kokkos=False)
    with pytest.raises(ValueError, match="host brick"):
        validate_capabilities(info, mpi_ranks=2, kokkos=True)
    with pytest.raises(ValueError, match="type order"):
        validate_capabilities(info, species=["H", "O"])
    with pytest.raises(ValueError, match="units metal"):
        validate_capabilities(info, units="real")
    payload.write_bytes(b"damaged")
    with pytest.raises(ValueError, match="checksum"):
        read_manifest(path)


@pytest.mark.parametrize("backend", ["jax", "pjrt"])
def test_cli_npz_and_config_do_not_import_torch(weights, tmp_path, backend):
    capacities = {}
    flags = []
    if backend == "pjrt":
        pytest.importorskip("jax.export")
        capacities = {"max_atoms": 4, "max_edges": 8}
        flags = ["--max-atoms", "4", "--max-edges", "8"]
    cfg = tmp_path / "deploy.yaml"
    cfg.write_text("deploy:\n  uncertainty:\n    method: none\n")
    out = tmp_path / "custom.json"
    command = [
        sys.executable, "-c",
        "import sys\nfrom curator.commands.deploy import deploy_cli\n"
        "status = deploy_cli()\nassert 'torch' not in sys.modules\nsys.exit(status)",
        str(weights), "--format", "lammps", "--backend", backend, *flags, "--cfg-path", str(cfg),
        "--element-types", "H", "O", "-o", str(out), "--json",
    ]
    result = subprocess.run(command, text=True, capture_output=True,
                            env={**os.environ, "CUDA_VISIBLE_DEVICES": "", "JAX_PLATFORMS": "cpu"})
    assert result.returncode == 0, result.stderr + result.stdout
    response = json.loads(result.stdout)
    assert response["artifacts"]["model"] == str(out) and not response["reference_fallback"]
    assert response["backend"] == backend and capacities.items() <= response.items()
    before = out.read_bytes()
    with pytest.raises(FileExistsError):
        deploy(weights, format="lammps", backend=backend, element_types=["H", "O"], out=out, **capacities)
    assert out.read_bytes() == before and read_manifest(out)["species"] == ["H", "O"]


def test_redeployment_failure_preserves_published_package(weights, tmp_path):
    from curator.backends.jax.lammps import payload

    out = tmp_path / "out"
    path = export_lammps_package(weights, out, backend="jax", species=["H", "O"])
    original = read_manifest(path)
    before = {file.name: file.read_bytes() for file in out.iterdir()}
    # A wrong mapping must leave both the manifest and its payload available.
    with pytest.raises(ValueError, match="species"):
        export_lammps_package(weights, out, backend="jax", species=["O", "O"])
    assert {file.name: file.read_bytes() for file in out.iterdir()} == before
    assert payload.read_payload(out / original["payload"]["path"])["species"] == ["H", "O"]


def test_auto_still_converts_jax_painn_to_torch(weights, tmp_path):
    pytest.importorskip("torch")
    result = deploy(weights, format="lammps", element_types=["H", "O"], out=tmp_path / "auto")
    info = read_manifest(result["artifacts"]["model"])
    assert info["backend"] == "mliap" and info["payload"]["format"] == "python"


@pytest.mark.parametrize("backend", ["jax", "pjrt"])
def test_mcp_jax_package(weights, tmp_path, monkeypatch, backend):
    from curator_mcp import server

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    monkeypatch.setenv("JAX_PLATFORMS", "cpu")
    assert backend in get_args(get_type_hints(server.deploy_model)["backend"])
    capacities = {}
    if backend == "pjrt":
        pytest.importorskip("jax.export")
        capacities = {"max_atoms": 4, "max_edges": 8}
    out = tmp_path / "mcp"
    result = server.deploy_model(str(weights), format="lammps", out=str(out), backend=backend,
                                 element_types=["H", "O"], **capacities)
    assert result["ok"], result
    info = read_manifest(result["model_path"])
    assert result["capabilities"]["backend"] == info["backend"] == backend
    assert capacities.items() <= info["runtime"].items()
    assert result["capabilities"]["runtime"] == info["runtime"]
    assert Path(result["artifacts"]["payload"]) == out / info["payload"]["path"]


def test_preview_and_rejections_without_loading_checkpoint(tmp_path, capsys):
    target = tmp_path / "preview"
    args = ["future.npz", "--target", "lammps", "--backend", "jax", "--target-path", str(target),
            "--element-types", "H", "O", "--json", "--dry-run"]
    assert deploy_main(args) == 0
    assert json.loads(capsys.readouterr().out) == deploy(
        "future.npz", format="lammps", out=target, backend="jax", element_types=["H", "O"], dry_run=True,
    )
    for options in (["--load-weights-only"], ["--head", "0"], ["--uncertainty", "ensemble"],
                    ["--uncertainty", "mahalanobis", "--dataset", "test.traj"]):
        assert deploy_main([*args, *options]) != 0
        assert not json.loads(capsys.readouterr().out)["ok"]
    for source in ("torch.ckpt", ["a.npz", "b.npz"]):
        with pytest.raises(ValueError, match="JAX"):
            deploy(source, format="lammps", backend="jax", out=target, dry_run=True)
    assert not target.exists()


@pytest.mark.parametrize("backend,capacities", [("jax", {}), ("pjrt", dict(max_atoms=2, max_edges=8))])
def test_missing_jax_only_blocks_real_export(tmp_path, monkeypatch, backend, capacities):
    monkeypatch.setitem(sys.modules, "jax", None)
    options = dict(format="lammps", backend=backend, out=tmp_path, **capacities)
    assert deploy("future.npz", dry_run=True, **options)["status"] == "preview"
    with pytest.raises(ImportError, match=r"curator-torch\[jax\]"):
        deploy("future.npz", **options)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("source,options", [
    (["a.npz", "b.npz"], {}), ("a.npz", {"uncertainty_spec": {"method": "ensemble"}}),
    ("a.npz", {"head": 0}),
])
def test_package_writer_rejects_unsupported_models(tmp_path, source, options):
    with pytest.raises(ValueError, match="JAX"):
        export_lammps_package(source, tmp_path, backend="jax", **options)
    assert not list(tmp_path.iterdir())


@pytest.fixture
def manifest(tmp_path):
    (tmp_path / "model.npz").write_bytes(b"test")
    return dict(schema="curator.lammps.model", version=1, backend="jax", units="metal",
                species=["H"], cutoff=4., capabilities={"outputs": ["energy", "forces"]},
                runtime={"mpi": False}, payload=dict(format="npz", path="model.npz",
                                                      sha256=hashlib.sha256(b"test").hexdigest()))


@pytest.mark.parametrize("key,value", [
    ("head", 0), ("ensemble_size", 2), ("runtime.mpi", True), ("runtime.newton", "off"),
    ("runtime.uncertainty_bridge_required", True), ("capabilities.charges", True),
    ("capabilities.force_closure", False), ("capabilities.uncertainty", "ensemble"),
    ("capabilities.scalar_uncertainty", ["energy"]), ("capabilities.per_atom_uncertainty", ["forces"]),
    ("capabilities.outputs", ["energy", "forces", "energy_sd"]), ("payload.format", "python"),
])
def test_manifest_rejects_unsupported_jax_capabilities(tmp_path, manifest, key, value):
    section, _, field = key.rpartition(".")
    manifest.get(section, manifest)[field] = value
    (tmp_path / "model.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError):
        read_manifest(tmp_path)


@pytest.mark.parametrize("backend,fmt,name,resolved", [
    ("jax", "npz", "weights.NPZ", "model.npz"), ("jax", "npz", "weights.npz", "model.pt"),
    ("mliap", "python", "weights.npz", "model.pt"), ("torchscript", "torchscript", "weights.pt", "model.npz"),
])
def test_payload_symlinks_cannot_change_the_loader(tmp_path, manifest, backend, fmt, name, resolved):
    (tmp_path / resolved).write_bytes(b"test")
    (tmp_path / name).symlink_to(resolved)
    manifest["backend"] = backend
    manifest["payload"].update(format=fmt, path=name)
    (tmp_path / "model.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="npz"):
        read_manifest(tmp_path)


def test_pjrt_run_exports_single_rank_and_halo_programs(weights, tmp_path):
    pytest.importorskip("jax.export")
    out = tmp_path / "package"
    path = deploy_main([str(weights.parents[1]), "--target", "lammps", "--backend", "pjrt",
                        "--max-atoms", "4", "--max-edges", "8", "--element-types", "O", "H",
                        "--target-path", str(out)])
    weights.unlink()
    info = read_manifest(path)
    assert info["backend"] == "pjrt" and info["species"] == ["O", "H"]
    assert info["dtype"] == "float32" and info["family"] == "painn" and info["cutoff"] == 3.5
    inspection = inspect_model(path)
    assert inspection["parameter_sha256"] == info["parameter_sha256"] and inspection["runtime"] == info["runtime"]
    payload = out / info["payload"]["path"]
    with pytest.raises(ValueError, match="model.json"):
        inspect_model(payload)
    halo = out / info["halo_payload"]["path"]
    assert set(out.iterdir()) == {path, payload, halo}
    halo_hash = hashlib.sha256(halo.read_bytes()).hexdigest()
    # The two layers exchange four scalar and twelve vector channels.
    assert info["halo_payload"] == dict(format="stablehlo", path=f"halo-{halo_hash}.mlirbc",
                                        sha256=halo_hash, max_width=16)
    data = payload.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    assert b"StableHLO" in data[:32]
    assert info["payload"] == dict(format="stablehlo", path=f"model-{digest}.mlirbc", sha256=digest)
    runtime = info["runtime"]
    assert runtime["pjrt_abi"] == 1 and runtime["platform"] == "cuda"
    assert runtime["max_atoms"] == 4 and runtime["max_edges"] == 8
    assert runtime["newton"] == "on" and runtime["required_lammps_packages"] == ["CURATOR"]
    assert runtime["mpi"] and runtime["mpi_ghost_semantics"] == "owned_energy_ghost_reverse"
    assert not any(runtime[key] for key in ("mpi_host_only", "kokkos_required", "python_required", "libtorch_required"))
    validate_capabilities(info, kokkos=False, required_outputs=[
        "energy", "forces", "atomic_energy", "virial", "atomic_virial",
    ])
    with pytest.raises(ValueError, match="Kokkos"):
        validate_capabilities(info, kokkos=True)
    validate_capabilities(info, mpi_ranks=2, kokkos=False)
    halo.write_bytes(b"damaged")
    with pytest.raises(ValueError, match="checksum"):
        read_manifest(path)


@pytest.mark.parametrize("backend,flags", [
    ("pjrt", []), ("pjrt", ["--max-atoms", "1"]), ("pjrt", ["--max-edges", "8"]),
    ("pjrt", ["--max-atoms", "4", "--max-edges", "0"]),
    ("pjrt", ["--max-atoms", "-1", "--max-edges", "8"]),
    ("jax", ["--max-atoms", "1"]), ("auto", ["--max-edges", "8"]),
])
def test_cli_rejects_missing_or_misplaced_pjrt_capacity(tmp_path, capsys, backend, flags):
    args = ["future.npz", "--target", "lammps", "--backend", backend, *flags,
            "--target-path", str(tmp_path / "out"), "--json", "--dry-run"]
    assert deploy_main(args) != 0
    assert "--max-" in json.loads(capsys.readouterr().out)["error"]["message"]
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("atoms,edges", [(True, 8), (4, 1.5), ("4", 8), (2**29, 1), (1, 2**30)])
def test_invalid_pjrt_capacity_never_stages_a_package(tmp_path, atoms, edges):
    options = dict(backend="pjrt", max_atoms=atoms, max_edges=edges)
    with pytest.raises(ValueError, match="positive integers|int32|NEIGHMASK"):
        deploy("future.npz", format="lammps", dry_run=True, out=tmp_path, **options)
    with pytest.raises(ValueError, match="positive integers|int32|NEIGHMASK"):
        export_lammps_package("future.npz", tmp_path, **options)
    assert not list(tmp_path.iterdir())


def test_pjrt_preview_preserves_capacity_and_rejects_unsupported_options(tmp_path, capsys):
    target = tmp_path / "preview"
    options = dict(format="lammps", backend="pjrt", out=target, max_atoms=4, max_edges=8, dry_run=True)
    assert deploy_main(["future.npz", "--target", "lammps", "--backend", "pjrt", "--max-atoms", "4",
                        "--max-edges", "8", "--target-path", str(target), "--json", "--dry-run"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result == deploy("future.npz", **options)
    assert result["max_atoms"] == 4 and result["max_edges"] == 8
    config = tmp_path / "empty.yaml"
    config.write_text("deploy: null\n")
    assert deploy("future.npz", cfg_path=config, **options)["status"] == "preview"
    for extra in (dict(head=0), dict(uncertainty="ensemble"), dict(load_weights_only=True)):
        with pytest.raises(ValueError):
            deploy("future.npz", **options, **extra)
    with pytest.raises(ValueError, match="one JAX"):
        deploy(["a.npz", "b.npz"], **options)
    assert not target.exists()
