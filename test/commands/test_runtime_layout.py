"""Runtime discovery must also work outside the source checkout."""
import subprocess
import sys
import venv
from pathlib import Path, PurePosixPath, PureWindowsPath

import pytest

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
    module = tmp_path / "host-modules"
    module.mkdir()
    (module / "mace.py").touch()
    monkeypatch.syspath_prepend(str(module))
    monkeypatch.setenv("PYTHONPATH", str(module))
    # A real subprocess, with a missing project directory and no model download.
    root = tmp_path / "missing"
    result = backend.run_backend_runtime(
        task="health", runtime="mace", runtime_root=str(root), out=str(tmp_path / "out")
    )
    assert result["task"] == "health"
    assert result["dependency"]["runtime"] == "mace"
    assert result["dependency"]["modules"]["mace"]
    assert not root.exists()
    assert (tmp_path / "out" / "stdout.log").exists()


def test_child_uses_trusted_runner_and_its_own_dependencies(tmp_path, monkeypatch):
    project = tmp_path / "runtimes" / "mace"
    venv.create(project / ".venv", with_pip=False)
    python = str(backend._venv_python(project))
    child = Path(subprocess.check_output(
        [python, "-IB", "-c", "import sysconfig; print(sysconfig.get_path('purelib'))"], text=True,
    ).strip())
    (child / "mace.py").touch()
    (child / "torch.py").touch()
    (child / "omegaconf.py").write_text("DictConfig = ListConfig = OmegaConf = object\n")
    host = tmp_path / "site-packages"
    host.mkdir()
    (host / "omegaconf.py").write_text("raise AssertionError('host dependency')\n")
    monkeypatch.setattr(backend, "_repo_root", lambda: host)
    monkeypatch.setattr(backend, "_host_runtime_diagnostics", lambda _: {"usable": False})

    # Neither the working directory, inherited PYTHONPATH nor the backend
    # venv should supply the Curator entry point.
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PYTHONPATH", str(host))
    for root in (tmp_path, host, child):
        (root / "curator_mcp.py").write_text("raise AssertionError('wrong runner')\n")
    (host / "external_only.py").touch()
    assert not backend._python_module_status(python, ["external_only"])["external_only"]
    result = backend.run_backend_runtime(
        task="health", runtime="mace", runtime_root=str(project.parent), out="out",
    )
    assert result["ok"], (tmp_path / "out" / "stderr.log").read_text()
    assert result["dependency"]["modules"] == {"mace": True}


@pytest.mark.parametrize("mode,host", [("shared-torch", False), ("isolated", False), ("isolated", True)])
def test_sync_requires_usable_target_even_if_uv_succeeds(tmp_path, monkeypatch, mode, host):
    (tmp_path / "mace").mkdir()
    (tmp_path / "mace" / "pyproject.toml").touch()
    monkeypatch.setattr(backend, "_host_runtime_diagnostics", lambda _: {"usable": host})
    monkeypatch.setattr(backend, "_python_module_status", lambda *a: {"torch": True})
    monkeypatch.setattr(backend, "_python_package_versions", lambda *a: {})
    monkeypatch.setattr(
        subprocess, "run", lambda cmd, **kw: subprocess.CompletedProcess(cmd, 0, "", ""),
    )
    result = backend.sync_backend_runtime(
        "mace", runtime_root=str(tmp_path), out=str(tmp_path / "sync"), mode=mode,
        uv_executable=sys.executable,
    )
    assert result["returncode"] == 0
    assert result["status"] == "failed" and not result["ok"]
    assert result["error_info"]["type"] == "RuntimeUnavailable"
