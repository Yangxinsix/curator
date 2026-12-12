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
    assert server.build_server() is not None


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
