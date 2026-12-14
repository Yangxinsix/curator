"""Shared path, serialization and status helpers for CLI and MCP callers."""
import datetime as _dt
import importlib.util
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Union

from omegaconf import DictConfig, ListConfig, OmegaConf


def ensure_dir(path: Union[str, Path]) -> Path:
    path = Path(path).expanduser().resolve()
    path.mkdir(parents=True, exist_ok=True)
    return path


def training_paths(root, *, training_log, best, last=None, metrics_json=None, log_dir=None):
    """Prefer portable run-relative paths, preserving external log/checkpoint directories."""
    root = Path(root).resolve()

    def local(path):
        if not path:
            return None
        path = Path(path).expanduser().resolve()
        return str(path.relative_to(root) if path.is_relative_to(root) else path)

    metrics_csv = Path(log_dir) / "metrics.csv" if log_dir else None
    if metrics_csv and not metrics_csv.is_file():
        metrics_csv = None
    return dict(config="config.yaml", training_log=training_log,
                metrics_json=metrics_json, metrics_csv=local(metrics_csv),
                best_checkpoint=local(best), last_checkpoint=local(last))


def training_section(metadata, *, backend=None):
    """Read a supported training record without guessing a schema for older runs."""
    if not isinstance(metadata, Mapping) or metadata.get("backend") not in ("torch", "jax"):
        return {}
    if backend is not None and metadata["backend"] != backend:
        return {}
    training = metadata.get("training")
    if not isinstance(training, Mapping) or type(training.get("schema")) is not int or training["schema"] != 1:
        return {}
    return training


def single_or_list(values: List[Any]) -> Any:
    return values[0] if len(values) == 1 else values


def as_dict(value: Optional[Mapping[str, Any]], *, name: str = "value") -> Dict[str, Any]:
    if value is None:
        return {}
    if isinstance(value, DictConfig):
        value = OmegaConf.to_container(value, resolve=False)
    if not isinstance(value, Mapping):
        raise TypeError(f"{name} must be a mapping.")
    return dict(value)


def as_list(value: Any, default: Optional[Sequence[Any]] = None) -> List[Any]:
    if value is None:
        return list(default or [])
    if isinstance(value, ListConfig):
        return list(value)
    if isinstance(value, (list, tuple)):
        return list(value)
    return [value]


def normalize_string_list(value: Any, default: Sequence[str]) -> List[str]:
    return [str(item).strip().lower() for item in as_list(value, default) if str(item).strip()]


def safe_label(value: Any) -> str:
    text = str(value).strip().replace(".", "p")
    return "".join(ch if ch.isalnum() or ch in {"-", "_"} else "_" for ch in text) or "item"


def module_available(module_name: str) -> bool:
    return importlib.util.find_spec(module_name) is not None


def normalize_model_paths(model_path: Any) -> List[str]:
    paths = [str(path) for path in as_list(model_path)]
    if not paths:
        raise ValueError("model_path must contain at least one model path or adapter spec.")
    return paths


def utc_now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).isoformat()


def to_jsonable(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(k): to_jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_jsonable(v) for v in value]
    if isinstance(value, Path):
        return str(value)
    if hasattr(value, "item") and callable(value.item):
        try:
            return value.item()
        except Exception:
            pass
    return value


def write_json(
    path: Union[str, Path],
    payload: Any,
    indent: int = 2,
    *,
    sort_keys: bool = False,
    atomic: bool = False,
) -> Path:
    path = Path(path).expanduser()
    path.parent.mkdir(parents=True, exist_ok=True)
    data = json.dumps(to_jsonable(payload), indent=indent, sort_keys=sort_keys) + "\n"
    if atomic:
        tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
        tmp.write_text(data, encoding="utf-8")
        os.replace(tmp, path)
        return path
    path.write_text(data, encoding="utf-8")
    return path


def read_json(path: Union[str, Path]) -> Any:
    return json.loads(Path(path).expanduser().read_text(encoding="utf-8"))


def write_text(path: Union[str, Path], text: str) -> Path:
    path = Path(path).expanduser()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text or "", encoding="utf-8")
    return path


def path_status(path: Optional[Union[str, Path, list, tuple]]) -> Dict[str, Any]:
    if path is None:
        return {"path": None, "exists": False}
    if isinstance(path, (list, tuple)):
        items = [path_status(item) for item in path]
        return {"paths": items, "exists": all(bool(item.get("exists")) for item in items)}
    target = Path(path).expanduser()
    info: Dict[str, Any] = {"path": str(target), "exists": target.exists()}
    if target.exists() and target.is_file():
        info["size_bytes"] = target.stat().st_size
    return info


def error_result(
    error_type: str,
    message: str,
    *,
    recoverable: bool = True,
    log_path: Optional[str] = None,
    artifacts: Optional[Mapping[str, Any]] = None,
    **extra: Any,
) -> Dict[str, Any]:
    payload: Dict[str, Any] = {
        "ok": False,
        "status": "failed",
        "error_info": {
            "type": error_type,
            "message": message,
            "recoverable": recoverable,
            "log_path": log_path,
        },
        "artifacts": dict(artifacts or {}),
    }
    payload.update(extra)
    return payload


def git_revision() -> str | None:
    """Identify the source checkout, or an explicitly recorded wheel revision."""
    import subprocess

    checkout = Path(__file__).resolve().parents[2]
    if (checkout / ".git").exists():
        try:
            return subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=checkout, text=True,
                stderr=subprocess.DEVNULL, timeout=3,
            ).strip()
        except (OSError, subprocess.SubprocessError):
            pass
    packaged = Path(__file__).resolve().parents[1] / "_revision.txt"
    revision = packaged.read_text(encoding="utf-8").strip() if packaged.is_file() else None
    return revision or os.environ.get("CURATOR_GIT_COMMIT")
