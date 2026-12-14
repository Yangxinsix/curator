"""Resource caching and manifest files for foundation model resolution."""

from __future__ import annotations

import datetime as _dt
from dataclasses import asdict, dataclass
import hashlib
import json
import os
from pathlib import Path
import re
from typing import Any, Dict, Mapping, Optional
from urllib.parse import urlparse


@dataclass
class ErrorInfo:
    type: str
    message: str
    recoverable: bool = True
    log_path: Optional[str] = None


@dataclass
class ResourceInfo:
    kind: str
    original: str
    resolved: str
    cache_hit: bool = False
    sha256: Optional[str] = None


def _utc_now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).isoformat()


def _safe_name(value: str, limit: int = 80) -> str:
    safe = re.sub(r"[^A-Za-z0-9_.-]+", "-", value).strip("-")
    return (safe or "model")[:limit]


def _work_dir(model_id: str, adapter_hint: str, out: str) -> Path:
    digest = hashlib.sha256(adapter_hint.encode("utf-8")).hexdigest()[:12]
    return Path(out).expanduser() / f"{_safe_name(model_id)}-{digest}"


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{id(payload)}.tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _is_url(resource: str) -> bool:
    return urlparse(resource).scheme in {"http", "https"}


def _looks_like_path(resource: str) -> bool:
    if resource.startswith(("/", "./", "../", "~")):
        return True
    if "/" in resource or "\\" in resource:
        return True
    return Path(resource).suffix.lower() in {".pt", ".pth", ".ckpt", ".model", ".zip", ".tar", ".gz"}


def _download_to_cache(resource: str, cache_dir: Path, timeout_sec: int) -> tuple[Path, bool]:
    from . import urlopen

    parsed = urlparse(resource)
    name = Path(parsed.path).name or "model"
    target_dir = cache_dir / hashlib.sha256(resource.encode("utf-8")).hexdigest()[:16]
    target = target_dir / name
    if target.exists():
        return target, True
    target_dir.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f".{target.name}.{os.getpid()}.{id(resource)}.download")
    with urlopen(resource, timeout=timeout_sec) as response, tmp.open("wb") as handle:
        while True:
            chunk = response.read(1024 * 1024)
            if not chunk:
                break
            handle.write(chunk)
    os.replace(tmp, target)
    return target, False


def _base_result(
    *,
    ok: bool,
    status: str,
    model_id: str,
    adapter_spec: Optional[str],
    manifest_path: Path,
    work_dir: Path,
    error: Optional[ErrorInfo] = None,
) -> Dict[str, Any]:
    result: Dict[str, Any] = {
        "ok": ok,
        "status": status,
        "model_id": model_id,
        "adapter_spec": adapter_spec,
        "artifacts": {
            "work_dir": str(work_dir),
            "manifest": str(manifest_path),
        },
    }
    if error is not None:
        result["error"] = asdict(error)
    return result
