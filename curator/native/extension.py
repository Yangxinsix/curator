"""Lazy, process-local CUDA builds shared by the Torch descriptor adapters."""
from pathlib import Path
from threading import Lock
from types import ModuleType


_build_lock = Lock()
_modules: dict[tuple[str, int], ModuleType] = {}
_failures: dict[tuple[str, int], str] = {}


def _build(name: str, version: int) -> ModuleType:
    from torch.utils.cpp_extension import load

    path = Path(__file__).parent / name
    if name == "dpa4c_small":
        # This profile has a separate translation unit including its own binding.
        sources = [path.parent / "dpa4c" / "dpa4c_small.cu"]
    else:
        sources = [path / f"{name}.cpp", path / f"{name}_cuda.cu"]
    return load(
        name=f"curator_{name}_cuda_v{version}",
        sources=[str(source) for source in sources],
        extra_cflags=["-O3"], extra_cuda_cflags=["-O3"],
        with_cuda=True, verbose=False,
    )


def load_cuda_extension(name: str, *, version: int) -> ModuleType:
    """Build once per ABI. Keep failed optional builds out of the step loop.

    Only compilation or import errors are cached. A kernel exception must
    always reach the caller, including when the backend is set to auto.
    """
    names = ("mtp", "nep", "ace", "cace", "dpa4c", "dpa4c_small")
    if name not in names or type(version) is not int or version < 1:
        raise ValueError("Expected a native descriptor name and positive ABI version")
    key = (name, version)
    if key in _modules:
        return _modules[key]
    with _build_lock:
        if key in _failures:
            raise RuntimeError(_failures[key])
        if key not in _modules:
            try:
                _modules[key] = _build(name, version)
            except (ImportError, OSError, RuntimeError) as exc:
                _failures[key] = str(exc)
                raise
        return _modules[key]
