"""Run ordered JAX halo callbacks on the LAMMPS thread that owns MPI."""

from concurrent.futures import Future, ThreadPoolExecutor
from functools import partial
from queue import SimpleQueue
import threading

import jax
from jax.experimental import io_callback
import numpy as np

from ..models import enable_x64
from .halo import make_exchange


# MPI_Init may only permit calls on the main thread. Move JAX execution to
# one worker per process, keeping all borrowed LAMMPS data on the caller.
_worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="curator-jax")
_active = threading.Lock()


def _run(apply, args, x64):
    with jax.default_device(jax.devices("cpu")[0]), enable_x64(x64):
        try:
            return jax.device_get(apply(*args))
        finally:
            # Ordered effects can outlive the last array used by the caller.
            jax.effects_barrier()


class HostExchange:
    def __init__(self):
        self._requests = None
        # Keep the effect behind a jit boundary. Older JAX versions otherwise
        # try to differentiate io_callback inside the custom VJP's forward pass.
        self.exchange = make_exchange(jax.jit(self._call, static_argnums=0))

    def _call(self, reverse, rows):
        # XLA callback threads can canonicalize float64 to float32 outside
        # the caller's enable_x64 scope. Preserve both directions bit for bit.
        bits = rows.view(np.uint32)
        shape = jax.ShapeDtypeStruct(bits.shape, bits.dtype)
        request = partial(self._request, reverse, rows.dtype)
        return io_callback(request, shape, bits, ordered=True).view(rows.dtype)

    def _request(self, reverse, dtype, bits):
        reply = Future()
        self._requests.put((reverse, np.asarray(bits).view(dtype), reply))
        return reply.result().view(np.uint32)

    def evaluate(self, data, apply, *args):
        # Nested evaluations, even on another adapter, would block the same worker.
        if threading.current_thread() is not threading.main_thread() or not _active.acquire(False):
            raise RuntimeError("ML-IAP host exchange requires the main thread and a single active frame")
        try:
            requests = self._requests = SimpleQueue()
            error = None
            job = _worker.submit(_run, apply, args, jax.config.x64_enabled)
            job.add_done_callback(lambda _: requests.put(None))
            while True:
                try:
                    request = requests.get()
                except BaseException as exc:
                    error = exc
                    continue
                if request is None:
                    break
                reverse, rows, reply = request
                result = rows
                try:
                    if error is None:
                        total = data.ntotal
                        result = np.zeros_like(rows)
                        swap = data.reverse_exchange if reverse else data.forward_exchange
                        swap(rows[:total], result[:total], rows.shape[1])
                except BaseException as exc:
                    error = exc
                finally:
                    # Always release XLA, including subsequent callbacks on a
                    # failed frame. Its outputs are discarded before writeback.
                    reply.set_result(result)
            if error is not None:
                raise error
            return job.result()
        finally:
            self._requests = None
            _active.release()
