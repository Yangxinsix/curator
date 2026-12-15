"""Exercise ordered JAX host callbacks without an MPI installation."""

from concurrent.futures import ThreadPoolExecutor
import gc
import threading
import weakref

import numpy as np
import pytest

jax = pytest.importorskip("jax")

from curator.backends.jax.lammps import host_exchange, load_unified
from curator.backends.jax.lammps.host_exchange import HostExchange
from curator.backends.jax.lammps.payload import export_payload
from curator.backends.jax.models import enable_x64, save_weights
from curator.backends.jax.models.painn import PaiNN
from curator.backends.jax.tasks.calibration import Calibration


class Frame:
    """Use periodic images as ghosts with known owners on this test rank."""

    nprocs = 2
    host_exchange = zero_based_types = True
    eflag = 3
    elems = np.array([0, 1, 1, 0])
    single_rank_owner_map = np.array([0, 1, 1, 0])
    iatoms = np.array([1, 0])
    pair_i = np.array([0, 1])
    pair_j = np.array([2, 3])
    rij = np.array([[1., .2, -.1], [-1., -.2, .1]])

    def __init__(self, empty=False):
        self.nlocal = self.nlistatoms = self.natomneigh = self.npairs = 0 if empty else 2
        self.ntotal = 2 * self.nlocal
        self.calls = []

    def _check(self, src, dst, width, reverse):
        assert threading.current_thread() is threading.main_thread()
        assert isinstance(src, np.ndarray) and isinstance(dst, np.ndarray)
        assert src.shape == dst.shape == (self.ntotal, width)
        assert src.dtype == dst.dtype and dst.flags.writeable
        self.calls.append(reverse)
        return self.single_rank_owner_map[:self.ntotal]

    def forward_exchange(self, src, dst, width):
        owners = self._check(src, dst, width, False)
        dst[:] = src[owners]

    def reverse_exchange(self, src, dst, width):
        owners = self._check(src, dst, width, True)
        np.add.at(dst, owners, src)

    def update_pair_forces(self, forces):
        self.forces = forces.copy()


def test_painn_host_mpi_matches_folded_periodic_images(tmp_path):
    with jax.default_device(jax.devices("cpu")[0]), enable_x64():
        model = PaiNN(4, 3, 3, 3.5)
        raw = save_weights(tmp_path / "source.npz", model, model.initialize(31, "float64"),
                           Calibration(shift=-.4, scale=1.6), "float64")
        path = tmp_path / "model.npz"
        export_payload(raw, path, species=["O", "H"])
    reference = Frame()
    reference.nprocs = 1
    load_unified(path).compute_forces(reference)
    assert not reference.calls

    adapter = load_unified(path)
    for empty in (True, False, True, False):
        frame = Frame(empty)
        adapter.compute_forces(frame)
        assert frame.calls == [False, False, True, True]
        if empty:
            assert frame.energy == 0. and not hasattr(frame, "forces")
        else:
            for field in ("energy", "eatoms", "forces"):
                np.testing.assert_allclose(getattr(frame, field), getattr(reference, field), atol=1e-12, rtol=1e-12)
        ref = weakref.ref(frame)
        del frame
        gc.collect()
        assert ref() is None

    frame = Frame()
    frame.is_cuda = True
    with pytest.raises(ValueError, match="single MPI"):
        adapter.compute_forces(frame)


def test_callback_threads_without_x64_preserve_double_precision(monkeypatch):
    # XLA may choose a thread outside the JAX worker's enable_x64 scope.
    def io_callback(callback, shape, rows, *, ordered):
        def external(x):
            with enable_x64(False):
                return jax.device_put(callback(jax.device_put(np.asarray(x))))

        return jax.experimental.io_callback(external, shape, rows, ordered=ordered)

    monkeypatch.setattr(host_exchange, "io_callback", io_callback)
    bridge = HostExchange()

    @jax.jit
    def apply(x):
        out, transpose = jax.vjp(bridge.exchange, x)
        return out, transpose(x)[0]

    frame = Frame()
    x = 1. + np.arange(15).reshape(5, 3) * 2.**-48
    with enable_x64():
        out, grad = bridge.evaluate(frame, apply, x)
    np.testing.assert_array_equal(out[:4], x[frame.single_rank_owner_map])
    expected = np.zeros_like(x)
    np.add.at(expected, frame.single_rank_owner_map, x[:4])
    np.testing.assert_array_equal(grad, expected)


def test_callback_and_worker_failures_release_the_frame():
    bridge = HostExchange()
    apply = jax.jit(jax.grad(lambda x: (bridge.exchange(x) ** 2).sum()))
    values = np.arange(10, dtype=np.float32).reshape(5, 2)

    def fail(*args):
        raise ValueError("exchange failed")

    bad = Frame()
    bad.forward_exchange = fail
    for frame, fn in [(bad, apply), (Frame(), fail)]:
        with pytest.raises(ValueError, match="exchange failed"):
            bridge.evaluate(frame, fn, values)
    bad.forward_exchange = lambda *_: HostExchange().evaluate(Frame(), apply, values)
    with pytest.raises(RuntimeError, match="single active frame"):
        bridge.evaluate(bad, apply, values)
    with ThreadPoolExecutor(max_workers=1) as pool:
        with pytest.raises(RuntimeError, match="main thread"):
            pool.submit(bridge.evaluate, Frame(), apply, values).result()
    result = bridge.evaluate(Frame(), apply, values)
    np.testing.assert_array_equal(result[:2], values[:2] * 4)
    np.testing.assert_array_equal(result[2:], 0.)
