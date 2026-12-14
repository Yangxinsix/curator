"""Offline MCP adapter and train command contract tests."""
import json
import sys

import pytest

from curator_mcp import server
from curator_mcp.runners import train


def test_config_and_optional_server(tmp_path):
    opts = {"out": str(tmp_path), "data": {"datapath": "sample.traj"}, "training": {"batch_size": 2}}
    cfg = train.build_train_config({**opts, "config_patch": {"training_backend": "jax"}})
    assert cfg.training_backend == "jax" and cfg.device == "cpu" and not cfg.deploy_model
    assert cfg.data.batch_size == 2
    assert cfg.run_path == str(tmp_path)
    assert train.build_train_config(opts).training_backend == "torch"
    pytest.importorskip("mcp")
    import asyncio
    tools = asyncio.run(server.build_server().list_tools())
    names = [tool.name for tool in tools]
    assert len(names) == len(set(names))
    assert {"curator_evaluate", "start_train_model", "deploy_model", "predict_model", "inspect_dataset", "select"} <= set(names)


def test_evaluate_dispatch(monkeypatch):
    monkeypatch.setattr(server, "_run_command", lambda cmd, **kwargs: cmd)
    cmd = server.curator_evaluate(["a.traj"], ["best.npz"], training_backend="jax")
    assert cmd[cmd.index("--training-backend")+1] == "jax"


def test_no_cross_job_cancellation(tmp_path, monkeypatch):
    psutil = pytest.importorskip("psutil")
    (tmp_path / "training_job.json").write_text(json.dumps({"pid": 1203, "status": "running"}))
    monkeypatch.setattr(train, "_is_process_alive", lambda pid: True)
    class ForeignProcess:
        def cmdline(self):
            return [sys.executable, "-m", "something_else"]
    monkeypatch.setattr(psutil, "Process", lambda pid: ForeignProcess())
    assert train.cancel_train_job(str(tmp_path))["error_info"]["type"] == "JobMismatch"


@pytest.mark.parametrize(
    ("filename", "submit"),
    [
        ("training_manifest.json", lambda out: train.start_train_model(out=out)),
        ("training_job.json", lambda out: train.start_train_model(out=out)),
        ("manifest.json", lambda out: train.start_train_model(out=out)),
        ("train_model_request.json", lambda out: train.start_train_model(out=out)),
        ("train_workflow_manifest.json", lambda out: train.start_train_workflow({"stages": [{}]}, out=out)),
        ("deploy_manifest.json", lambda out: server.deploy_model("model.ckpt", out=out)),
        ("torchscript_model.pt", lambda out: server.deploy_model("model.ckpt", out=out)),
        ("uncertainty_model.pth", lambda out: server.inject_uncertainty_model(
            "model.ckpt", reference_dataset="reference.traj", out=out
        )),
        ("result.json", lambda out: server.run_backend_runtime(task="predict", backend="orb", out=out)),
    ],
)
def test_occupied_destination_preserves_previous_artifacts(filename, submit, tmp_path, monkeypatch):
    import subprocess

    monkeypatch.setattr(subprocess, "Popen", lambda *a, **kw: pytest.fail("unexpected subprocess"))
    old = tmp_path / filename
    old.write_text('{"ok": true}')
    result = submit(str(tmp_path))
    assert not result["ok"]
    assert result["error_info"]["type"] == "OutputDirectoryInUse"
    assert old.read_text() == '{"ok": true}'


def test_request_reservation_allows_only_one_writer(tmp_path):
    from concurrent.futures import ThreadPoolExecutor
    from curator_mcp.runners.artifacts import reserve_request

    request = tmp_path / "request.json"
    with ThreadPoolExecutor(max_workers=2) as workers:
        results = list(workers.map(lambda i: reserve_request(request, {"index": i}), range(2)))
    assert results.count(None) == 1
    assert json.loads(request.read_text())["index"] == results.index(None)


def test_train_rejects_output_redirection_and_selects_cpu():
    config = train.build_train_config({"device": "cpu"})
    assert config.trainer.accelerator == "cpu"
    with pytest.raises(ValueError, match="run_path"):
        train.build_train_config({"out": "one", "config_patch": {"run_path": "two"}})


def test_worker_requires_a_current_checkpoint(tmp_path, monkeypatch):
    from curator.commands import train as commands

    monkeypatch.setattr(commands, "run_train_config", lambda config: None)
    request = tmp_path / "train_model_request.json"
    request.write_text(json.dumps({"out": str(tmp_path), "device": "cpu"}))
    old = tmp_path / "training_manifest.json"
    old.write_text('{"ok": true, "best_checkpoint": "old.ckpt"}')
    assert train._run_worker(str(request)) == 1
    result = train.collect_train_result(str(tmp_path))
    assert not result["ok"]
    assert result["error_info"]["type"] == "FileNotFoundError"


@pytest.mark.parametrize("operation", ["deploy", "inject", "evaluate"])
def test_timeout_preserves_partial_output_as_text(operation, tmp_path, monkeypatch):
    import subprocess
    from pathlib import Path

    def timeout(*args, **kwargs):
        raise subprocess.TimeoutExpired("run", 2, output=b"partial\xff", stderr=b"diagnostic")

    monkeypatch.setattr(subprocess, "run", timeout)
    if operation == "evaluate":
        result = server._run_command(["unused"], timeout_sec=2)
        assert result["stdout"] == "partial\ufffd" and result["stderr"] == "diagnostic"
    else:
        if operation == "deploy":
            result = server.deploy_model("source.ckpt", out=str(tmp_path))
        else:
            result = server.inject_uncertainty_model(
                "source.ckpt", reference_dataset="reference.traj", out=str(tmp_path),
            )
        assert result["error_info"]["type"] == "Timeout"
        assert Path(result["artifacts"]["stdout"]).read_text() == "partial\ufffd"
        assert Path(result["artifacts"]["stderr"]).read_text() == "diagnostic"
    assert not result["ok"]
    json.dumps(result)


@pytest.mark.parametrize("operation", ["deploy", "inject"])
def test_deploy_and_injection_default_to_cpu(operation, tmp_path, monkeypatch):
    import subprocess
    from pathlib import Path

    def run(command, **kwargs):
        request = json.loads(Path(command[-1]).read_text())
        assert request["device"] == "cpu"
        Path(request["target_path"]).write_bytes(b"model")
        return subprocess.CompletedProcess(command, 0, "", "")

    monkeypatch.setattr(subprocess, "run", run)
    if operation == "deploy":
        result = server.deploy_model("source.ckpt", out=str(tmp_path))
    else:
        result = server.inject_uncertainty_model(
            "source.ckpt", reference_dataset="reference.traj", out=str(tmp_path),
        )
    assert result["ok"]


def test_deployment_uses_only_the_matching_uncertainty_manifest(tmp_path):
    from curator_mcp.runners.deploy import _source_uncertainty_manifest

    model = tmp_path / "injected.pth"
    path = tmp_path / "uncertainty_manifest.json"
    manifest = {"ok": True, "model_path": str(model)}
    path.write_text(json.dumps(manifest))
    assert _source_uncertainty_manifest(str(tmp_path / "other.pth")) is None
    assert _source_uncertainty_manifest(str(model)) == manifest
    path.write_text(json.dumps({**manifest, "ok": False}))
    assert _source_uncertainty_manifest(str(model)) is None


@pytest.mark.parametrize("returncode", [0, 1])
def test_backend_honors_callers_relative_paths_and_exit_code(tmp_path, monkeypatch, returncode):
    import subprocess
    from pathlib import Path
    from curator_mcp.runners import backend_runtime

    monkeypatch.chdir(tmp_path)
    (tmp_path / "input.traj").touch()
    spec = backend_runtime.BackendRuntimeSpec(
        runtime="orb", project_dir=str(tmp_path / "provider"), backends=["orb"],
        command=["python"], execution_mode="host", python="python", required_modules=[],
        host_modules={}, host_usable=True, host_diagnostics={}, exists=True,
        pyproject_exists=True, venv_exists=False,
    )
    monkeypatch.setattr(backend_runtime, "runtime_spec", lambda *a, **kw: spec)

    def run(command, *, cwd, **kwargs):
        request = json.loads(Path(command[command.index("--request") + 1]).read_text())
        assert (Path(cwd) / request["atoms_path"]).is_file()
        assert (Path(cwd) / request["model_cache"]) == tmp_path / "cache"
        (Path(request["output_dir"]) / "result.json").write_text('{"ok": true}')
        return subprocess.CompletedProcess(command, returncode, "", "")

    monkeypatch.setattr(subprocess, "run", run)
    result = backend_runtime.run_backend_runtime(
        task="predict", backend="orb", out="prediction", atoms_path="input.traj", model_cache="cache",
    )
    assert result["ok"] == (returncode == 0)
    assert json.loads((tmp_path / "prediction" / "result.json").read_text())["ok"] == result["ok"]


def test_declared_runners_import_lazily_and_deploy_accepts_device():
    from curator.commands.deploy import _parse_args
    from curator_mcp import runners

    assert all(callable(getattr(runners, name)) for name in runners.__all__)
    assert _parse_args(["source.ckpt", "--device", "cpu"]).device == "cpu"
    assert _parse_args(["source.ckpt"]).device is None


@pytest.mark.parametrize("status", ["running", "timeout", "cancel_requested"])
def test_unfinished_job_cannot_report_success_from_partial_checkpoint(tmp_path, status):
    (tmp_path / "training_job.json").write_text(json.dumps({"status": status}))
    models = tmp_path / "model_path"
    models.mkdir()
    partial = models / "last.ckpt"
    partial.touch()
    result = train.collect_train_result(str(tmp_path))
    assert result["status"] == status
    assert result["best_checkpoint"] == str(partial)
    assert not result["ok"]
