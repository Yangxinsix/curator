from __future__ import annotations

import inspect
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any

_safe_globals_registered = False
_safe_globals_lock = threading.Lock()


def ensure_torch_safe_globals() -> None:
    """Register safe globals needed by third-party torch.load callsites.

    PyTorch 2.6+ defaults ``torch.load(..., weights_only=True)`` when the
    callsite does not pass ``weights_only`` explicitly. e3nn currently loads
    its packaged constants via a bare ``torch.load(...)`` and requires
    ``slice`` to be allow-listed. Registering it here keeps the fix local to
    CURATOR without forcing global environment variables.
    """

    global _safe_globals_registered
    if _safe_globals_registered:
        return
    try:
        import torch
    except Exception:
        return

    add_safe_globals = getattr(getattr(torch, "serialization", None), "add_safe_globals", None)
    if add_safe_globals is None:
        _safe_globals_registered = True
        return

    with _safe_globals_lock:
        if _safe_globals_registered:
            return
        add_safe_globals([slice])
        _safe_globals_registered = True


def trusted_checkpoint_kwargs(method: Callable[..., Any], ckpt_path: str | Path | None) -> dict[str, Any]:
    """Restore a trusted Curator training checkpoint with Lightning 2.5 or 2.6+.

    These checkpoints contain Python objects such as output modules and Hydra
    configs. Lightning 2.6 added a per-call weights_only option. Leave its
    default untouched for fresh runs and only opt out for explicit restores.
    """
    kwargs: dict[str, Any] = {"ckpt_path": ckpt_path}
    if ckpt_path and "weights_only" in inspect.signature(method).parameters:
        kwargs["weights_only"] = False
    return kwargs
