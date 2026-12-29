"""Lazy build of the framework-neutral CUDA kernels and optional XLA binding."""
from __future__ import annotations

import ctypes as ct
from functools import lru_cache
from hashlib import sha256
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Lock


_LOCK = Lock()


def _nvcc():
    candidates = [Path(os.environ[key]) / "bin" / "nvcc" for key in ("CUDA_HOME", "CUDA_PATH")
                  if os.environ.get(key)]
    candidates += [Path(sys.prefix) / "cuda" / "bin" / "nvcc", shutil.which("nvcc"),
                   "/usr/local/cuda/bin/nvcc"]
    for candidate in candidates:
        if candidate and os.access(candidate, os.X_OK):
            return str(Path(candidate).resolve())
    raise RuntimeError("Native CUDA operators require nvcc. Set CUDA_HOME to the CUDA toolkit directory.")


def available():
    """Check whether this host can build native CUDA operators, without compiling."""
    if not sys.platform.startswith("linux"):
        return False
    try:
        _nvcc()
    except RuntimeError:
        return False
    return True


def _compile(directory, command, name):
    # Competing jobs may share a cache. Publish only a complete binary and
    # leave a failed build retryable after the toolkit or the sources change.
    import fcntl

    directory.mkdir(parents=True, exist_ok=True, mode=0o700)
    output = directory / f"{name}.so"
    with (directory / "build.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not output.is_file():
            with TemporaryDirectory(dir=directory) as build:
                tmp = Path(build) / output.name
                result = subprocess.run([*command, "-o", str(tmp)], cwd=build,
                                        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
                if result.returncode:
                    raise RuntimeError(f"Failed to compile native CUDA {name}:\n{result.stdout}")
                tmp.replace(output)
    return ct.CDLL(str(output))


@lru_cache(maxsize=None)
def cuda_library(name, sources, headers, arch, *, jax=False, device_kind="", extra_options=()):
    """Build for one SM, optionally with the typed XLA FFI entry point."""
    if not sys.platform.startswith("linux"):
        raise RuntimeError("Native CUDA operators currently require Linux")
    nvcc = _nvcc()
    arch = os.environ.get("CURATOR_CUDA_ARCH", arch).replace("sm_", "").replace(".", "")
    if arch != "native" and not arch.isdecimal():
        raise ValueError("CURATOR_CUDA_ARCH must be an SM number or 'native'")
    target = "native" if arch == "native" else "sm_" + arch
    options = ["-shared", "-std=c++17", "-O3", "--fmad=false",
               "-Xcompiler=-fPIC,-ffp-contract=off", f"-arch={target}"]
    here = Path(__file__).resolve().parent / name
    inputs = [here / path for path in sources]
    digest = sha256(subprocess.check_output([nvcc, "--version"]))
    if arch == "native":
        digest.update(device_kind.encode())
    if jax:
        import jaxlib
        from jax import ffi

        options.append("-I" + ffi.include_dir())
        digest.update(jaxlib.__version__.encode())
        inputs.append(here / "ffi.cpp")
    for source in (*inputs, *(here / path for path in headers)):
        digest.update(source.read_bytes())
    digest.update(repr((nvcc, options, os.environ.get("NVCC_CCBIN"))).encode())
    if extra_options:
        digest.update(repr(extra_options).encode())
    cache = os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache"
    directory = Path(cache).expanduser().resolve() / "curator" / name / digest.hexdigest()
    return _compile(directory, [nvcc, *options, *map(str, inputs), *extra_options], name)


@lru_cache(maxsize=None)
def torch_library(name, sources, headers, device, *, extra_options=()):
    import torch

    capability = torch.cuda.get_device_capability(device)
    return cuda_library(name, sources, headers, "".join(map(str, capability)), extra_options=extra_options)


@lru_cache(maxsize=None)
def _jax_library(name, sources, headers, extra_options):
    import jax
    from jax import ffi

    devices = jax.local_devices(backend="gpu")
    capabilities = {str(getattr(device, "compute_capability", "")) for device in devices}
    capability = next(iter(capabilities)).replace(".", "")
    arch = capability if len(capabilities) == 1 and capability.isdecimal() else "native"
    kind = ",".join(sorted({device.device_kind for device in devices}))
    library = cuda_library(name, sources, headers, arch, jax=True, device_kind=kind, extra_options=extra_options)
    target = f"curator_{name}_" + Path(library._name).parent.name
    handler = getattr(library, f"curator_{name}_ffi")
    ffi.register_ffi_target(target, ffi.pycapsule(handler), platform="CUDA", api_version=1)
    return library, target


def jax_library(name, sources, headers, *, extra_options=()):
    # functools.lru_cache alone can execute the wrapped function twice if
    # two worker threads first trace the operation at the same time.
    with _LOCK:
        return _jax_library(name, sources, headers, extra_options)


def jax_cuda_array(x):
    """Respect CPU-scoped tracing even when a CUDA backend is installed."""
    import jax

    if isinstance(x, jax.core.Tracer):
        # CPU-scoped tracing (including the portable export path) must not
        # capture a process-local CUDA FFI target even on a GPU workstation.
        device = jax.config.jax_default_device
        if device is not None:
            return getattr(device, "platform", device) in ("gpu", "cuda")
        return jax.default_backend() == "gpu"
    return isinstance(x, jax.Array) and all(d.platform == "gpu" for d in x.devices())
