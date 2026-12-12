"""Safety checks for the two explicitly enabled, single-device CUDA suites."""
import gc
import os
import subprocess

import pytest


def _gpu_status():
    def query(kind, fields):
        return subprocess.check_output(
            ["nvidia-smi", f"--query-{kind}={fields}", "--format=csv,noheader,nounits"],
            text=True,
        ).strip()

    processes = query("compute-apps", "pid")
    if any(pid.strip() != str(os.getpid()) for pid in processes.splitlines()):
        pytest.exit("CUDA verification needs an idle GPU", returncode=1)
    rows = query("gpu", "memory.total,memory.used").splitlines()
    # Use a conservative bound on a host with multiple GPUs.
    devices = [tuple(map(int, row.split(","))) for row in rows]
    if not devices or any(used >= 17 * 1024 for _, used in devices):
        pytest.exit("Insufficient GPU headroom", returncode=1)
    return min(min(0.55, (17 * 1024 - used) / total, (total - used - 8192) / total)
               for total, used in devices)


@pytest.fixture
def cuda_guard():
    """Refuse an occupied host before initializing CUDA and bound allocations."""
    fraction = _gpu_status()
    if fraction <= 0:
        pytest.exit("Insufficient free GPU memory", returncode=1)
    import torch

    assert torch.cuda.device_count() == 1, "Expose exactly one CUDA device"
    torch.cuda.set_per_process_memory_fraction(fraction)
    yield
    gc.collect()
    torch.cuda.empty_cache()
    _gpu_status()
