from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any, Mapping

from curator.core.artifacts import (
    ensure_dir,
    error_result,
    path_status,
    read_json,
    to_jsonable,
    utc_now,
    write_json as _write_json,
    write_text as _write_text,
)


def write_json(path: str | Path, payload: Mapping[str, Any]) -> str:
    return str(_write_json(path, payload, sort_keys=True, atomic=True))


def reserve_request(path: Path, payload: Mapping[str, Any], *outputs: Path) -> dict | None:
    """Use the immutable request file to reserve one invocation per destination."""
    contents = json.dumps(to_jsonable(payload), indent=2, sort_keys=True) + "\n"
    try:
        for output in outputs:
            if output.exists():
                raise FileExistsError(str(output))
        with path.open("x", encoding="utf-8") as stream:
            stream.write(contents)
    except FileExistsError:
        return error_result(
            "OutputDirectoryInUse",
            f"Existing request or artifacts in {path.parent}. Choose a new output directory.",
            run_path=str(path.parent),
        )
    return None


def process_text(value: str | bytes | None) -> str:
    """TimeoutExpired can carry bytes even when subprocess.run uses text=True."""
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return value or ""


def write_text(path: str | Path, text: str | bytes | None) -> str:
    return str(_write_text(path, process_text(text)))


def run_export(
    command: list[str],
    *,
    run_dir: Path,
    timeout_sec: int,
    stdout_name: str,
    stderr_name: str,
) -> tuple[subprocess.CompletedProcess[str], dict[str, str]]:
    """Run model export or injection with the caller's relative paths."""
    completed = subprocess.run(
        command, capture_output=True, text=True, timeout=timeout_sec, check=False,
    )
    return completed, {
        "stdout": write_text(run_dir / stdout_name, completed.stdout),
        "stderr": write_text(run_dir / stderr_name, completed.stderr),
    }


__all__ = [
    "ensure_dir",
    "error_result",
    "path_status",
    "process_text",
    "read_json",
    "reserve_request",
    "run_export",
    "to_jsonable",
    "utc_now",
    "write_json",
    "write_text",
]
