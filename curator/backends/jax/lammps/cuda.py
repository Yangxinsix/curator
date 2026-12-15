"""Single-GPU ML-IAP transport using borrowed Kokkos views and DLPack."""

from collections import deque
import os

import jax
import numpy as np

from .graph import GraphBuffers


class _StreamHandle:
    """CUDA stream protocol for CuPy 14+. Kokkos owns the actual stream."""

    def __init__(self, ptr):
        self.ptr = ptr

    def __cuda_stream__(self):
        return 0, self.ptr


def _stream(cp, data):
    ptr = getattr(data, "kokkos_cuda_stream", None)
    if ptr is None:
        raise RuntimeError("Rebuild LAMMPS with Curator's Kokkos CUDA stream bridge")
    if ptr == 0:
        if os.getenv("CUPY_CUDA_PER_THREAD_DEFAULT_STREAM") == "1":
            raise RuntimeError("Kokkos uses the legacy default stream. Disable CuPy's per-thread default stream")
        return cp.cuda.Stream.null
    if hasattr(cp.cuda.Stream, "from_external"):
        return cp.cuda.Stream.from_external(_StreamHandle(ptr))
    return cp.cuda.ExternalStream(ptr, device_id=cp.cuda.runtime.getDevice())


class _Slot:
    """Prevent reuse of shared memory until native force scatter has finished."""

    def __init__(self, cp, species, dtype):
        self.graph = GraphBuffers(cp, species, dtype)
        self.event = cp.cuda.Event(disable_timing=True)
        self.aliases = None
        self.checked_capacity = None

    def release(self):
        if self.aliases is not None:
            self.event.synchronize()
            self.aliases = None

    def __del__(self):
        # LAMMPS can discard the pair style immediately after a force-only step.
        if getattr(self, "aliases", None) is not None:
            self.release()


def _check_aliases(jax_arrays, cupy_arrays):
    for x, y in zip(jax_arrays, cupy_arrays, strict=True):
        if (x.dtype != y.dtype or x.shape != y.shape
                or x.device.local_hardware_id != y.device.id
                or x.unsafe_buffer_pointer() != y.data.ptr):
            raise RuntimeError("JAX ML-IAP requires shared, aligned DLPack buffers without dtype conversion")


def _write_cuda(cp, data, atomic, forces):
    # Only a requested global energy needs to cross to the host. Atomic
    # energies use ilist order. Edge derivatives retain native neighbor order.
    n, m = data.nlocal, data.npairs
    if data.eflag & 1:
        # Validate before writing anything back. Reuse the global reduction's
        # host synchronization and keep force-only steps asynchronous.
        energy = atomic[:n].sum(dtype=np.float64)
        if m:
            energy = cp.where(cp.isfinite(forces[:m]).all(), energy, np.nan)
        energy = energy.item()
        if not np.isfinite(energy):
            raise FloatingPointError("JAX ML-IAP returned nonfinite energies or forces")
        data.energy = energy
    if data.eflag & 2:
        data.eatoms[:] = atomic[data.iatoms[:n]]
    if m:
        if forces.dtype == np.float32:
            data.update_pair_forces_float32(forces[:m])
        else:
            data.update_pair_forces(forces[:m])


class CudaBridge:
    """Pack on the Kokkos stream and share contiguous device arrays with XLA."""

    def __init__(self, species, dtype):
        try:
            import cupy as cp
        except ImportError as exc:
            raise ImportError("JAX ML-IAP on CUDA needs CuPy >= 13.6 for the installed CUDA version") from exc
        self.cp = cp
        self.ordinal = cp.cuda.runtime.getDevice()
        devices = jax.local_devices(backend="gpu")
        self.device = next((dev for dev in devices if dev.local_hardware_id == self.ordinal), None)
        if self.device is None:
            raise RuntimeError("Kokkos and JAX must use the same visible CUDA device")
        self.species, self.dtype = species, dtype
        self.pending = deque()

    def evaluate(self, data, capacity, apply, params):
        cp = self.cp
        if cp.cuda.runtime.getDevice() != self.ordinal:
            raise RuntimeError("ML-IAP changed the active CUDA device")
        with cp.cuda.Device(self.ordinal), _stream(cp, data) as stream:
            # Avoid an unconditional host fence on force-only steps, with at
            # most two frames in flight. Construct on the producer's stream.
            if self.pending and (self.pending[0].event.done or len(self.pending) == 2):
                slot = self.pending.popleft()
                slot.release()
            else:
                slot = _Slot(cp, self.species, self.dtype)
            try:
                packed = slot.graph.pack(data, capacity)
                # Pass protocol objects, not capsules. Both consumers then
                # establish the dependency on the producing framework's stream.
                inputs = tuple(jax.dlpack.from_dlpack(a, copy=False) for a in packed)
                outputs = apply(params, *inputs, np.int32(data.nlocal), np.int32(data.npairs))
                views = tuple(cp.from_dlpack(a, copy=False) for a in outputs)
                if slot.checked_capacity != capacity:
                    _check_aliases(inputs, packed)
                    _check_aliases(outputs, views)
                    slot.checked_capacity = capacity
                _write_cuda(cp, data, *views)
                slot.event.record(stream)
                slot.aliases = inputs, outputs, views
                self.pending.append(slot)
            except BaseException:
                # Keep the input and output owners alive during error handling,
                # even if one of the cross-stream dependencies was never set.
                cp.cuda.runtime.deviceSynchronize()
                raise
