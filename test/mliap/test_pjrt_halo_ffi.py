"""Exercise the native halo callback via CPU XLA, without LAMMPS or a GPU."""

from importlib.util import find_spec
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest


_COMM = r"""
#pragma once
#include <thread>

namespace LAMMPS_NS {
struct Pair {};
struct Comm {
  enum { BRICK };
  int style = BRICK;
  bool fail = false;
  std::thread::id main = std::this_thread::get_id();
  void forward_comm(Pair *, int);
  void reverse_comm(Pair *, int);
};
}
"""


_HARNESS = r"""
#include "curator_pjrt_mpi.h"
#include <cassert>

using namespace LAMMPS_NS;

// Simulate two owners, two periodic copies and one padding row. The worker
// drives CPU XLA, but both CommBrick swaps must run on the calling thread.
void Comm::forward_comm(Pair *pair, int width) {
  assert(main == std::this_thread::get_id());
  if (fail) throw std::runtime_error("Injected halo failure");
  int ids[] = {0, 1};
  std::vector<double> buffer(2 * width);
  assert(curator::halo::pack_forward(pair, 2, ids, buffer.data()) == 2 * width);
  curator::halo::unpack_forward(pair, 2, 2, buffer.data());
}

void Comm::reverse_comm(Pair *pair, int width) {
  assert(main == std::this_thread::get_id());
  int ids[] = {0, 1};
  std::vector<double> buffer(2 * width);
  assert(curator::halo::pack_reverse(pair, 2, 2, buffer.data()) == 2 * width);
  curator::halo::unpack_reverse(pair, 2, ids, buffer.data());
}

static Pair pair;
static Comm comm;
static Atom atom{2, 2};

extern "C" void dispatch(int fail, void (*evaluate)()) {
  static curator::PjrtHalo halo(&pair, &comm, &atom, 5, 3);
  comm.fail = fail;
  halo.run(evaluate);
}
extern "C" XLA_FFI_Error *forward(XLA_FFI_CallFrame *frame) { return curator::halo_forward_ffi(frame); }
extern "C" XLA_FFI_Error *reverse(XLA_FFI_CallFrame *frame) { return curator::halo_reverse_ffi(frame); }

extern "C" void check_binding() {
  curator::PjrtHalo halo(&pair, &comm, &atom, 5, 3);
  curator::HaloScope owner(halo);
  try { curator::HaloScope nested(halo); assert(false); } catch (const std::runtime_error &) {}
  std::thread worker([] {
    float x[4]{}, y[4]{};
    try { curator::HaloScope::invoke(false, x, y, 4, 1, false); assert(false); }
    catch (const std::runtime_error &err) {
      assert(std::string(err.what()).find("unauthorized") != std::string::npos);
    }
  });
  worker.join();
}
"""


def _exercise(library):
    import ctypes

    import jax
    import jax.numpy as jnp
    import numpy as np

    lib = ctypes.CDLL(library)
    callback = ctypes.CFUNCTYPE(None)
    lib.dispatch.argtypes = [ctypes.c_int, callback]
    lib.dispatch.restype = lib.check_binding.restype = None
    lib.check_binding()
    for name in ("forward", "reverse"):
        jax.ffi.register_ffi_target(
            f"curator_halo_{name}", jax.ffi.pycapsule(getattr(lib, name)), platform="cpu", api_version=1,
        )

    def call(x, direction, result=None):
        shape = result or jax.ShapeDtypeStruct(x.shape, x.dtype)
        return jax.ffi.ffi_call(f"curator_halo_{direction}", shape, has_side_effect=True)(x)

    from curator.backends.jax.lammps.halo import native_exchange as halo

    def run(evaluate, fail=False):
        errors = []

        @callback
        def checked():
            try:
                evaluate()
            except BaseException as error:
                errors.append(error)

        lib.dispatch(fail, checked)
        if errors:
            raise errors[0]

    apply = jax.jit(halo)
    value_grad = jax.jit(jax.value_and_grad(lambda x: jnp.sum(halo(x) ** 2)))
    x = jnp.arange(15, dtype=jnp.float32).reshape(5, 3)

    with pytest.raises(Exception, match="Missing Curator halo exchange"):
        apply(x).block_until_ready()

    @jax.jit
    def discard_result(values):
        halo(values)  # Other ranks still need this exchange.
        return values

    with pytest.raises(Exception, match="Injected halo failure"):
        run(lambda: discard_result(x).block_until_ready(), fail=True)

    def check_frame():
        for dtype in (jnp.float32, jnp.float64):
            values = x.astype(dtype)
            expected = np.zeros_like(values)
            expected[:2] = expected[2:4] = np.asarray(values[:2])
            np.testing.assert_array_equal(apply(values), expected)
            value, grad = value_grad(values)
            assert float(value) == np.sum(expected**2)
            expected[:2] *= 4
            expected[2:] = 0
            np.testing.assert_array_equal(grad, expected)
        for invalid in (x.astype(jnp.int32), x.reshape(-1), x[:, :0]):
            with pytest.raises(Exception, match="matching"):
                call(invalid, "forward").block_until_ready()
        with pytest.raises(Exception, match="matching"):
            call(x, "reverse", jax.ShapeDtypeStruct((3, 5), x.dtype)).block_until_ready()
        with pytest.raises(Exception, match="Invalid PJRT halo dimensions"):
            apply(jnp.zeros((5, 4))).block_until_ready()

    run(check_frame)
    with pytest.raises(Exception, match="Missing Curator halo exchange"):
        apply(x).block_until_ready()


def test_halo_ffi(tmp_path):
    compiler, spec = shutil.which("c++"), find_spec("jaxlib")
    if not compiler or not spec or not find_spec("jax") or not sys.platform.startswith("linux"):
        pytest.skip("Requires Linux, JAX and a C++17 compiler")
    include = Path(spec.origin).parent / "include"
    if not (include / "xla/ffi/api/ffi.h").exists() or not find_spec("jax.ffi"):
        pytest.skip("JAX FFI headers or Python API unavailable")
    native = Path(__file__).resolve().parents[2] / "interface" / "pjrt"
    (tmp_path / "comm.h").write_text(_COMM)
    (tmp_path / "atom.h").write_text("namespace LAMMPS_NS { struct Atom { int nlocal, nghost; }; }")
    library = tmp_path / "halo.so"
    subprocess.run(
        [compiler, "-std=c++17", "-DCURATOR_PJRT_HALO", "-pthread", "-shared", "-fPIC",
         "-I", tmp_path, "-I", native, "-I", native.parent / "distributed", "-isystem", include, "-x", "c++", "-", "-o", library],
        input=_HARNESS, text=True, check=True,
    )
    # Keep JAX's process-global registrations and the callback DSO together.
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", JAX_PLATFORMS="cpu", JAX_PLATFORM_NAME="cpu",
               JAX_ENABLE_X64="true", PYTHONPATH=os.pathsep.join(sys.path))
    subprocess.run([sys.executable, __file__, library], env=env, check=True, timeout=60)


if __name__ == "__main__":
    _exercise(sys.argv[1])
