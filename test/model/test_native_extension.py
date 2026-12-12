from concurrent.futures import ThreadPoolExecutor
from types import ModuleType

import pytest

from curator.native import extension


def test_concurrent_loads_and_build_failure_are_cached_by_abi(monkeypatch):
    calls = []

    def build(name, version):
        calls.append((name, version))
        if version == 1:
            raise RuntimeError("compiler unavailable")
        return ModuleType(name)

    monkeypatch.setattr(extension, "_build", build)
    monkeypatch.setattr(extension, "_modules", {})
    monkeypatch.setattr(extension, "_failures", {})
    with ThreadPoolExecutor(max_workers=4) as pool:
        modules = list(pool.map(lambda _: extension.load_cuda_extension("mtp", version=3), range(12)))
    assert all(module is modules[0] for module in modules)
    for _ in range(2):
        with pytest.raises(RuntimeError, match="compiler unavailable"):
            extension.load_cuda_extension("nep", version=1)
    assert extension.load_cuda_extension("nep", version=2) is not modules[0]
    assert calls == [("mtp", 3), ("nep", 1), ("nep", 2)]
    with pytest.raises(ValueError):
        extension.load_cuda_extension("../anything", version=1)
