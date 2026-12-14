"""Scope JAX's process-wide persistent compilation cache to a Curator run."""

import math
from contextlib import contextmanager
from pathlib import Path
from threading import RLock


# This also guards runs inheriting the process defaults from a concurrent override.
_run_lock = RLock()


def validate_cache_options(options):
    """Normalize the copied config without importing JAX or creating directories."""
    directory = options.get("compilation_cache_dir")
    if directory is not None:
        if not isinstance(directory, (str, Path)) or not str(directory).strip() or "://" in str(directory):
            raise ValueError("jax.compilation_cache_dir requires a nonempty local directory or null")
        path = Path(directory).expanduser().resolve()
        if path.exists() and not path.is_dir():
            raise ValueError(f"jax.compilation_cache_dir is not a directory: {path}")
        options["compilation_cache_dir"] = str(path)

    seconds = options.get("compilation_cache_min_compile_time_secs")
    if seconds is not None:
        if type(seconds) not in (int, float) or not math.isfinite(seconds) or seconds < 0:
            raise ValueError("jax.compilation_cache_min_compile_time_secs must be finite and nonnegative")
        options["compilation_cache_min_compile_time_secs"] = float(seconds)


def cache_info():
    """Report the active settings, independently of the number of cache hits."""
    from jax import config

    directory = config.jax_compilation_cache_dir
    return {
        "enabled": bool(directory and config.jax_enable_compilation_cache
                        and config.jax_compilation_cache_max_size != 0),
        "directory": str(directory) if directory else None,
        "min_compile_time_secs": config.jax_persistent_cache_min_compile_time_secs,
    }


@contextmanager
def run_context(options, platform):
    """Set options before device discovery, then restore the caller's JAX state."""
    from jax import config

    with _run_lock:
        updates = {}
        if not config.jax_platforms:
            updates["jax_platforms"] = platform
        directory = options.get("compilation_cache_dir")
        if directory is not None:
            # Compiled executables must only be shared with trusted writers.
            Path(directory).mkdir(mode=0o700, parents=True, exist_ok=True)
            updates["jax_enable_compilation_cache"] = True
            updates["jax_compilation_cache_dir"] = directory
        elif config.jax_compilation_cache_dir:
            inherited = str(config.jax_compilation_cache_dir)
            if "://" not in inherited:
                updates["jax_compilation_cache_dir"] = str(Path(inherited).expanduser().resolve())
        seconds = options.get("compilation_cache_min_compile_time_secs")
        if seconds is not None:
            updates["jax_persistent_cache_min_compile_time_secs"] = seconds

        previous = {key: getattr(config, key) for key, value in updates.items()
                    if getattr(config, key) != value}
        switch_cache = "jax_compilation_cache_dir" in previous or "jax_enable_compilation_cache" in previous
        if switch_cache:
            from jax.experimental.compilation_cache import compilation_cache

            # JAX memoizes the file cache on first use, even across config updates.
            # Reset the open handle only. Preserve compiled files and in-memory JITs.
            compilation_cache.reset_cache()
        try:
            for key in previous:
                config.update(key, updates[key])
            yield
        finally:
            if switch_cache:
                compilation_cache.reset_cache()
            for key, value in previous.items():
                config.update(key, value)
