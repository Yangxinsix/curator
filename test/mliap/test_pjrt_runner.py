"""Exercise the native PJRT ABI without JAX, LAMMPS or a GPU."""

import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest


# The mock plugin exports these six functions too. No CUDA library is linked.
_CUDA_RUNTIME = """
#pragma once
#include <cstddef>
using cudaStream_t = struct MockStream *;
using cudaError_t = int;
constexpr cudaError_t cudaSuccess = 0;
enum cudaMemcpyKind { cudaMemcpyHostToDevice, cudaMemcpyDeviceToHost };
cudaError_t cudaGetDevice(int *);
const char *cudaGetErrorString(cudaError_t);
cudaError_t cudaMalloc(void **, std::size_t);
cudaError_t cudaFree(void *);
cudaError_t cudaMemcpyAsync(void *, const void *, std::size_t, cudaMemcpyKind, cudaStream_t);
cudaError_t cudaStreamSynchronize(cudaStream_t);
"""

_DRIVER = r"""
#include "curator_pjrt.h"
#include <cassert>
#include <iostream>
#include <string_view>

template<class T>
void frames(const char *path, std::string_view mode) {
  curator::PjrtRunner runner(path, 2, mode == "zero" ? 0 : 2, sizeof(T) == 8);
  std::int32_t graph[] = {2, 2, 1, 8, 0, 1, 1, 0};
  T dr[] = {1, 2, 3, -1, -2, -3};
  T result[8]{};
  if (mode == "overflow") graph[1] = 3;
  for (int step = 0; step < 3; ++step) {
    runner.run(graph, mode == "null" ? nullptr : dr, result);
    assert(result[0] == graph[2] && result[1] == graph[3]);
    for (int i = 0; i < 6; ++i) assert(result[2 + i] == dr[i]);
    graph[1] = 0;  // Zero live edges is valid with positive capacity.
    ++graph[2];
    dr[1] += T(0.25);
  }
}
int main(int, char **argv) {
  std::string_view mode(argv[2]);
  try {
    for (int i = 0; i < 2; ++i) {
      if (mode == "fp64") frames<double>(argv[1], mode);
      else frames<float>(argv[1], mode);
    }
  } catch (const std::exception &error) {
    std::cerr << error.what();
    return 1;
  }
}
"""


def _build(tmp_path_factory, cuda):
    compiler = shutil.which("g++")
    if not compiler or not sys.platform.startswith("linux"):
        pytest.skip("Native PJRT loader tests require Linux and g++")
    base = tmp_path_factory.mktemp("pjrt")
    source = Path(__file__).resolve()
    native = source.parents[2] / "interface" / "pjrt"
    plugin, binary = base / "mock.so", base / "driver"
    model = base / "model.mlirbc"
    model.write_bytes(b"ML\xefR\0test")
    flags = [compiler, "-std=c++17", "-Wall", "-Wextra", "-Werror", "-I", native]
    if cuda:
        (base / "cuda_runtime_api.h").write_text(_CUDA_RUNTIME)
        flags.extend(["-DCURATOR_PJRT_CUDA", "-I", base])
    subprocess.run([*flags, "-shared", "-fPIC", source.with_name("mock_pjrt.cpp"), "-o", plugin], check=True)
    runtime = ["-x", "none", plugin] if cuda else []
    subprocess.run(
        [*flags, native / "curator_pjrt.cpp", "-x", "c++", "-", *runtime, "-ldl", "-o", binary],
        input=_DRIVER, text=True, check=True,
    )

    def invoke(case):
        env = dict(os.environ, CURATOR_PJRT_PLUGIN=str(plugin), PJRT_TEST_CASE=case, CUDA_VISIBLE_DEVICES="")
        env.pop("XLA_CLIENT_MEM_FRACTION", None)
        if case in {"fp64", "fraction"}:
            env["XLA_CLIENT_MEM_FRACTION"] = "0.05" if case == "fp64" else "nan"
        if case == "relative":
            env["CURATOR_PJRT_PLUGIN"] = plugin.name
        return subprocess.run([binary, model, case], env=env, text=True, capture_output=True, timeout=10)

    return invoke


@pytest.fixture(scope="module")
def host(tmp_path_factory):
    return _build(tmp_path_factory, cuda=False)


@pytest.fixture(scope="module")
def accelerated(tmp_path_factory):
    return _build(tmp_path_factory, cuda=True)


@pytest.fixture(scope="module", params=["host", "accelerated"])
def runner(request):
    return request.getfixturevalue(request.param)


@pytest.mark.parametrize("case", ["fp32", "fp64", "cleanup"])
def test_repeated_frames_and_resource_cleanup(runner, case):
    result = runner(case)
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("case,expected", [
    ("old", "plugin ABI"), ("truncated", "plugin ABI"), ("missing", "Incomplete PJRT"),
    ("relative", "absolute path"), ("fraction", "XLA_CLIENT_MEM_FRACTION"),
    ("zero", "graph capacities"), ("overflow", "graph counts"), ("null", "Null PJRT"),
    ("devices", "single-device"), ("shape", "output shape"), ("dtype", "precision"),
    ("outputs", "one PJRT output"), ("compile", "PJRT_Client_Compile: injected"),
    ("platform", "requires a CUDA PJRT plugin"),
    ("execute", "PJRT_LoadedExecutable_Execute: injected"),
    ("wait", "PJRT_Event_Await: injected"),
])
def test_native_error_paths(runner, case, expected):
    result = runner(case)
    # The mock asserts no leaked handles at exit, including on exceptions.
    assert result.returncode == 1, result.stderr
    assert expected in result.stderr and "injected failure" not in result.stderr


@pytest.mark.parametrize("case,expected", [
    ("upload", "PJRT_Client_BufferFromHostBuffer"), ("download", "PJRT_Buffer_ToHostBuffer"),
])
def test_host_transfer_errors(host, case, expected):
    result = host(case)
    assert result.returncode == 1 and expected in result.stderr, result.stderr


@pytest.mark.parametrize("case,expected", [
    ("missing_view", "Incomplete PJRT CUDA"), ("no_extension", "stream extension"),
    ("short_header", "Truncated PJRT extension header"), ("extension_cycle", "Cyclic PJRT extension chain"),
    ("short_extension", "stream extension"), ("device", "CUDA device zero"),
    ("get_stream", "PJRT_Get_Stream_For_External_Ready_Events: injected"),
    ("empty_stream", "Missing PJRT CUDA stream"), ("malloc", "cudaMalloc: mock CUDA error"),
    ("upload", "cudaMemcpyAsync H2D"), ("view", "PJRT_Client_CreateViewOfDeviceBuffer: injected"),
    ("acquire", "PJRT_Buffer_IncreaseExternalReferenceCount: injected"),
    ("pointer", "PJRT_Buffer_OpaqueDeviceMemoryDataPointer: injected"),
    ("empty_pointer", "Missing PJRT CUDA output pointer"),
    ("wait_stream", "PJRT_Wait_Until_Buffer_Ready_On_Stream: injected"),
    ("download", "cudaMemcpyAsync D2H"), ("sync", "cudaStreamSynchronize"),
])
def test_cuda_transfer_errors(accelerated, case, expected):
    result = accelerated(case)
    assert result.returncode == 1 and expected in result.stderr, result.stderr
