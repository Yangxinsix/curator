"""ML-IAP Unified adapter for host partitions and single-device Kokkos."""

import numpy as np

from .graph import GraphBuffers, _check_indices, _grow
from .payload import load_payload


class JAXUnified:
    """ML-IAP's Python protocol, also usable without importing the LAMMPS library."""

    interface = None
    ndescriptors = 1
    nparams = 1

    def __init__(self, path):
        info, self._spec, self._weights, self._calibration = load_payload(path)
        self.element_types = info["species"]
        self.rcutfac = info["cutoff"] / 2
        self.dtype = np.dtype(info["dtype"])
        self.capacity = (0, 1)
        self._device = None
        self._cuda = None
        self._halo = None

    def compute_descriptors(self, data):
        pass  # Unified computes both the representation and its derivative in compute_forces.

    def compute_gradients(self, data):
        pass

    def _initialize(self, cuda, distributed):
        import jax
        from ..models import enable_x64, model_from_spec
        from .kernel import make_kernel

        if cuda:
            from .cuda import CudaBridge

            self._cuda = CudaBridge(self.element_types, self.dtype)
            device = self._cuda.device
        else:
            device = jax.devices("cpu")[0]
            self._host = GraphBuffers(np, self.element_types, self.dtype)
            if distributed:
                from .host_exchange import HostExchange

                self._halo = HostExchange()
        with jax.default_device(device), enable_x64(self.dtype == np.float64):
            model = model_from_spec(self._spec)
            if {k: v.shape for k, v in self._weights.items()} != model.shapes():
                raise ValueError("JAX ML-IAP parameter shapes disagree with the model")
            self._params = jax.device_put(self._weights, device)
            exchange = self._halo.exchange if distributed else None
            self._apply = make_kernel(model, self._calibration, cuda=cuda, exchange=exchange)
        del self._weights
        self._device = device

    def compute_forces(self, data):
        n, m, ranks = int(data.nlocal), int(data.npairs), data.nprocs
        cuda = bool(getattr(data, "is_cuda", False))
        distributed = ranks > 1
        if distributed and (cuda or not getattr(data, "host_exchange", False)
                            or not callable(getattr(data, "forward_exchange", None))
                            or not callable(getattr(data, "reverse_exchange", None))):
            raise ValueError("JAX ML-IAP needs host exchange for multiple ranks. "
                             "Use a single MPI rank with Kokkos or use PJRT for GPU MPI.")
        if not data.zero_based_types or data.nlistatoms != n or data.natomneigh != n:
            raise ValueError("JAX ML-IAP needs all owned atoms, zero-based types and ghostneigh=0")
        if ranks < 1 or n < 0 or m < 0 or data.ntotal < n or (not n and m):
            raise ValueError("Invalid ML-IAP atom or pair counts")
        if not n and not distributed:
            if data.eflag & 1:
                data.energy = 0.
            return

        import jax
        from ..models import enable_x64

        if self._device is None:
            self._initialize(cuda, distributed)
        elif cuda != (self._cuda is not None):
            raise ValueError("ML-IAP changed device type during a simulation")
        elif distributed != (self._halo is not None):
            raise ValueError("ML-IAP changed MPI mode during a simulation")
        nodes = data.ntotal if distributed else n
        self.capacity = max(1, _grow(self.capacity[0], nodes)), _grow(self.capacity[1], m)
        with jax.default_device(self._device), enable_x64(self.dtype == np.float64):
            if cuda:
                self._cuda.evaluate(data, self.capacity, self._apply, self._params)
            else:
                graph = self._host.pack(data, self.capacity, distributed=distributed)
                args = (self._params, *graph, np.int32(n), np.int32(m))
                result = (self._halo.evaluate(data, self._apply, *args) if distributed
                          else jax.device_get(self._apply(*args)))
                _write_host(data, *result)


def _write_host(data, atomic, forces):
    n, m = data.nlocal, data.npairs
    if not np.isfinite(atomic[:n]).all() or not np.isfinite(forces[:m]).all():
        raise FloatingPointError("JAX ML-IAP returned nonfinite energies or forces")
    if data.eflag & 1:
        data.energy = float(atomic[:n].sum(dtype=np.float64))
    if n and data.eflag & 2:
        indices = data.iatoms[:n]
        _check_indices(indices, n, "ilist")
        values = np.ascontiguousarray(atomic[indices], dtype=np.float64)
        # Host ML-IAP has a write-only setter. Host Kokkos exposes a view.
        target = getattr(data, "eatoms", None)
        if target is None:
            data.eatoms = values
        else:
            target[:] = values
    if m:
        # JAX can return read-only FP64 views. The Cython host ABI requires
        # a writable C-contiguous buffer even though it only reads fij.
        data.update_pair_forces(np.require(forces[:m], dtype=np.float64, requirements=["C", "W"]))
