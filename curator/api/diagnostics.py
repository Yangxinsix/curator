"""Diagnose environment selection without initializing a compute backend."""
from importlib import metadata, util
from pathlib import Path
import shutil
import sys

import curator
from ..core.artifacts import git_revision


def _available(module):
    try:
        return util.find_spec(module) is not None
    except (ImportError, OSError):
        # A submodule lookup imports its parent, including native bindings.
        return False


def doctor() -> dict:
    """Describe this interpreter and flag PATH launchers from other environments."""
    try:
        version = metadata.version("curator-torch")
    except metadata.PackageNotFoundError:
        version = None
    executable_dir = Path(sys.executable).absolute().parent
    commands = {}
    warnings = []
    for name in ("doctor", "inspect", "predict", "train", "tmptrain", "evaluate",
                 "select", "simulate", "label", "convert", "deploy", "mcp", "mcp-direct"):
        name = f"curator-{name}"
        launcher = commands[name] = shutil.which(name)
        if launcher is None:
            warnings.append(f"{name} missing from PATH")
        elif Path(launcher).resolve().parent != executable_dir.resolve():
            warnings.append(f"{name} is outside {executable_dir}")
    return {
        "ok": True, "status": "completed", "python": sys.executable,
        "package": str(Path(curator.__file__).resolve()), "version": version,
        "commit": git_revision(), "cwd": str(Path.cwd()), "commands": commands,
        "available": {key: _available(key) for key in
                      ("torch", "jax", "optax", "e3nn_jax", "mcp", "ase", "sklearn",
                       "curator.native._neighbors")},
        "warnings": warnings,
    }
