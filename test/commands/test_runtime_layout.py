"""Runtime discovery must also work outside the source checkout."""
import sys
from pathlib import Path, PurePosixPath, PureWindowsPath

from curator_mcp.runners import backend_runtime as backend


def test_runtime_interpreter_follows_virtual_environment_layout():
    windows = PureWindowsPath("C:/Curator/mace")
    posix = PurePosixPath("/opt/curator/mace")
    assert backend._venv_python(windows) == windows / ".venv/Scripts/python.exe"
    assert backend._venv_python(posix) == posix / ".venv/bin/python"


def test_wheel_uses_writable_cache_without_installing(tmp_path, monkeypatch):
    monkeypatch.setattr(backend, "_repo_root", lambda: tmp_path / "site-packages")
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    monkeypatch.setattr(backend, "_host_runtime_diagnostics", lambda _: {"usable": False})
    spec = backend.runtime_spec("orb")
    project = Path(spec.project_dir)
    assert project.is_relative_to(tmp_path / "cache" / "curator" / "runtimes")
    assert not project.exists()
    monkeypatch.setattr(sys, "prefix", str(tmp_path / "different-python"))
    assert backend.runtime_spec("orb").project_dir != spec.project_dir
    root = tmp_path / "override"
    assert backend._runtime_root(str(root)) == root
    assert not root.exists()


def test_host_does_not_require_uv_project(tmp_path, monkeypatch):
    monkeypatch.setattr(backend, "_host_runtime_diagnostics", lambda _: {"usable": True})
    # A real subprocess, with a missing project directory and no model download.
    root = tmp_path / "missing"
    result = backend.run_backend_runtime(
        task="health", runtime="mace", runtime_root=str(root), out=str(tmp_path / "out")
    )
    assert result["task"] == "health"
    assert result["dependency"]["runtime"] == "mace"
    assert not root.exists()
    assert (tmp_path / "out" / "stdout.log").exists()
