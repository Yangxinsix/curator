"""Device-resident multi-cutoff neighbors on the calling Torch or XLA stream.

The kernel returns discrete topology. Reconstruct differentiable vectors from
live positions, the cell and the integer shifts in the consumer. A distance
requested here is a diagnostic of the selection step, not an autograd tensor.
"""
from __future__ import annotations

import ctypes as ct
from functools import lru_cache
from math import ceil, isfinite, pi

import numpy as np

from ._cuda_build import jax_library, torch_library
from .api import NeighborGraph, validate_capacities, validate_requests


_I32_MAX = int(np.iinfo(np.int32).max)
_POINTERS = ("edges", "shifts", "pair_id", "unique", "row_ptr", "distances")


class _Request(ct.Structure):
    # Host-only call descriptor. Keep these fields aligned with neighbor_cuda.h.
    _fields_ = [
        ("cutoff", ct.c_double), ("capacity", ct.c_int), ("directed", ct.c_int),
        ("group_images", ct.c_int), ("csr", ct.c_int), ("max_neighbors", ct.c_int),
        ("return_distances", ct.c_int), ("include_coincident", ct.c_int), ("strict_cutoff", ct.c_int),
        *((field, ct.c_void_p) for field in _POINTERS), ("counts", ct.c_void_p),
    ]


@lru_cache(maxsize=None)
def _configure(lib):
    lib.curator_neighbors_workspace.argtypes = [ct.c_int, ct.c_int, ct.POINTER(_Request)]
    lib.curator_neighbors_workspace.restype = ct.c_size_t
    lib.curator_neighbors_cuda.argtypes = [
        ct.c_void_p, ct.c_int, ct.c_int, ct.c_int, ct.c_void_p, ct.c_void_p, ct.c_int,
        ct.c_int, ct.POINTER(_Request), ct.c_void_p, ct.c_size_t,
    ]
    lib.curator_neighbors_cuda.restype = ct.c_int
    return lib


def _options(request, capacity):
    return (capacity, int(request.directed), int(request.group_images), int(request.csr),
            int(request.max_neighbors or 0), int(request.distance), int(request.include_coincident),
            int(request.strict_cutoff))


@lru_cache(maxsize=128)
def _plan_template(lib, n, requests, capacities):
    native = (_Request * len(requests))(*(
        _Request(request.cutoff, *_options(request, capacity))
        for request, capacity in zip(requests, capacities)
    ))
    size = _configure(lib).curator_neighbors_workspace(n, len(native), native)
    if size == ct.c_size_t(-1).value:
        raise ValueError("Invalid CUDA neighbor capacity, flags or workspace size")
    return native, size


def _plan(lib, n, requests, capacities):
    # Cache scalar launch parameters and scratch sizes, never live tensor
    # pointers. Each invocation gets private slots even across concurrent streams.
    spec, size = _plan_template(lib, n, requests, capacities)
    return type(spec).from_buffer_copy(spec), size


def _outputs(n, requests, capacities, allocate):
    for request, capacity in zip(requests, capacities):
        yield (
            allocate((capacity, 2), np.int32),
            allocate((capacity, 3), np.int32),
            allocate((capacity,), np.int32) if request.group_images else None,
            allocate((capacity, 2), np.int32) if request.group_images else None,
            allocate((n + 1,), np.int32) if request.csr else None,
            allocate((capacity,), np.float64) if request.distance else None,
        )


@lru_cache(maxsize=None)
def _image_group_kernel(lib):
    kernel = lib.curator_image_groups_cuda
    kernel.argtypes = [ct.c_void_p, ct.c_int] + [ct.c_void_p] * 5
    kernel.restype = ct.c_int
    return kernel


def group_pairs(edges):
    """Group ordered pairs in an existing Torch CUDA list, without sorting.

    Returns one int32 group id per input row and a compact table of pairs.
    Only the output length is read on the host. Fused searches should request
    group_images directly to avoid this extra pass over existing edges.
    """
    import torch

    if (not edges.is_cuda or edges.dtype != torch.int32 or edges.ndim != 2
            or edges.shape[1] != 2 or not edges.is_contiguous() or edges.data_ptr() % 8):
        raise ValueError("Expected 8-byte aligned contiguous CUDA int32 edges of shape (E, 2)")
    n = len(edges)
    if n > _I32_MAX:
        raise OverflowError("CUDA edge count must fit int32")
    if not n:
        return edges.new_empty(0), edges
    with torch.cuda.device(edges.device):
        kernel = _image_group_kernel(torch_library(edges.device))
        stream = torch.cuda.current_stream(edges.device)
        edges.record_stream(stream)
        ids = edges.new_empty(n)
        pairs = torch.empty_like(edges)
        count = edges.new_empty(1)
        table = edges.new_empty(2 * n + 1)
        status = kernel(stream.cuda_stream, n, edges.data_ptr(), ids.data_ptr(),
                        pairs.data_ptr(), count.data_ptr(), table.data_ptr())
        if status:
            raise RuntimeError(f"CUDA image grouping failed with CUDA error {status}")
        return ids, pairs[:count.item()]


def _torch_search(positions, cell, pbc, requests, capacities):
    import torch

    if not positions.is_cuda or positions.dtype not in (torch.float32, torch.float64):
        raise TypeError("Expected float32 or float64 positions on CUDA")
    device = positions.device
    n = len(positions)
    with torch.cuda.device(device):
        lib = torch_library(device)
        spec, size = _plan(lib, n, requests, capacities)
        stream = torch.cuda.current_stream(device)
        # Contiguous device inputs go directly to the kernel as raw pointers.
        # Only a copy or conversion would build an autograd edge.
        xyz = positions if positions.is_contiguous() else positions.detach().contiguous()
        lattice = None
        if cell is not None:
            # Keep FP64 input cell vectors even for a float32 coordinate tensor.
            # A rounded lattice can change membership exactly at a cutoff.
            if (isinstance(cell, torch.Tensor) and cell.device == device
                    and cell.dtype in (torch.float32, torch.float64) and cell.is_contiguous()):
                lattice = cell
            else:
                cell = cell.detach() if isinstance(cell, torch.Tensor) else np.asarray(cell)
                dtype = torch.float32 if cell.dtype in (torch.float32, np.float32) else torch.float64
                lattice = torch.as_tensor(cell, device=device, dtype=dtype).contiguous()
        xyz.record_stream(stream)
        if lattice is not None:
            lattice.record_stream(stream)

        def allocate(shape, dtype):
            return torch.empty(shape, dtype=torch.int32 if dtype == np.int32 else torch.float64,
                               device=device)

        counts = allocate((len(requests), 3), np.int32)
        scratch = torch.empty(max(1, size), dtype=torch.uint8, device=device)
        graphs = []
        for i, tensors in enumerate(_outputs(n, requests, capacities, allocate)):
            for name, tensor in zip(_POINTERS, tensors):
                if tensor is not None:
                    setattr(spec[i], name, tensor.data_ptr())
            graph = NeighborGraph(*tensors, counts[i])
            spec[i].counts = graph.counts.data_ptr()
            graphs.append(graph)
        status = lib.curator_neighbors_cuda(
            stream.cuda_stream, n, xyz.element_size() * 8,
            (xyz if lattice is None else lattice).element_size() * 8, xyz.data_ptr(),
            None if lattice is None else lattice.data_ptr(), pbc, len(spec), spec,
            scratch.data_ptr(), size,
        )
        if status:
            raise RuntimeError(f"Native CUDA neighbor launch failed with CUDA error {status}")
        return tuple(graphs), counts


@lru_cache(maxsize=128)
def _jax_operation(n, pbc, requests, capacities):
    import jax
    from jax import ffi

    lib, target = jax_library()
    _, size = _plan(lib, n, requests, capacities)
    shapes = tuple(_outputs(n, requests, capacities, jax.ShapeDtypeStruct))
    outputs = (jax.ShapeDtypeStruct((max(1, size),), np.uint8),
               jax.ShapeDtypeStruct((len(requests), 3), np.int32),
               *(x for row in shapes for x in row if x is not None))
    call = ffi.ffi_call(target, outputs, vmap_method="sequential")
    cutoffs = np.asarray([r.cutoff for r in requests], np.float64)
    options = np.asarray([_options(r, cap) for r, cap in zip(requests, capacities)], np.int32).ravel()

    @jax.jit
    def search(xyz, cell):
        _, counts, *buffers = call(jax.lax.stop_gradient(xyz), jax.lax.stop_gradient(cell),
                                   cutoffs=cutoffs, options=options, pbc=np.int32(pbc))
        data = iter(buffers)
        graphs = tuple(NeighborGraph(*(next(data) if x is not None else None for x in row), counts[i])
                       for i, row in enumerate(shapes))
        return graphs, counts

    return search


def _jax_search(positions, cell, pbc, requests, capacities):
    import jax
    import jax.numpy as jnp

    if positions.dtype not in (jnp.float32, jnp.float64):
        raise TypeError("Expected float32 or float64 positions on CUDA")
    if not isinstance(positions, jax.core.Tracer) and any(d.platform != "gpu" for d in positions.devices()):
        raise TypeError("Native JAX CUDA neighbors require positions on a CUDA device")
    if any(r.distance for r in requests) and not jax.config.x64_enabled:
        raise ValueError("CUDA neighbor distance output requires jax_enable_x64")
    if not jax.config.x64_enabled and getattr(cell, "dtype", None) == np.float64:
        raise ValueError("Float64 CUDA neighbor cell requires jax_enable_x64 to preserve cutoff membership")
    if cell is None:
        lattice = jnp.zeros((3, 3), positions.dtype)
    elif isinstance(cell, (jax.Array, jax.core.Tracer)):
        lattice = cell
    else:
        lattice = jnp.asarray(cell)
    if lattice.dtype not in (jnp.float32, jnp.float64):
        lattice = lattice.astype(jnp.float64 if jax.config.x64_enabled else jnp.float32)
    return _jax_operation(len(positions), pbc, requests, capacities)(positions, lattice)


def _arguments(positions, requests, cell, pbc, capacities, *, checked):
    if positions.ndim != 2 or positions.shape[1] != 3 or len(positions) > _I32_MAX:
        raise ValueError("CUDA neighbor positions must have shape (N, 3) with N fitting int32")
    if cell is not None and np.shape(cell) != (3, 3):
        raise ValueError("CUDA neighbor cell must have shape (3, 3)")
    if pbc is None:
        pbc = (False, False, False)
    if hasattr(pbc, "device") and not isinstance(pbc, np.ndarray):
        raise TypeError("CUDA neighbor pbc must be static host flags, e.g. a tuple of bool")
    axes = np.asarray(pbc, dtype=bool)
    if axes.shape != (3,) or (axes.any() and cell is None):
        raise ValueError("Pass three pbc flags and a cell for periodic geometry")
    flags = sum(1 << i for i, periodic in enumerate(axes) if periodic)
    requests = validate_requests(requests)
    capacities = initial_capacities(len(positions), requests, capacities, checked=checked,
                                    host_cell=cell if isinstance(cell, np.ndarray) else None, pbc=axes)
    search = _torch_search if hasattr(positions, "is_cuda") else _jax_search
    return search, flags, requests, capacities


def initial_capacities(n, requests, capacities=None, *, checked=True, host_cell=None, pbc=None):
    """Validate CUDA output sizes, or estimate them for a checked first pass."""
    if len(requests) > _I32_MAX:
        raise ValueError("Number of CUDA neighbor requests exceeds the int32 range")
    if capacities is None:
        if not checked:
            raise ValueError("Unchecked CUDA neighbors require explicit capacities")
        # A periodic host cell gives a cheap estimate before the first step.
        # Never fetch it from the device just for allocation. In vacuum/slabs
        # the volume need not describe the physical density.
        density = None
        if host_cell is not None and pbc is not None and all(pbc):
            volume = abs(float(np.linalg.det(np.asarray(host_cell, dtype=np.float64))))
            if volume > 0 and isfinite(volume):
                density = n / volume

        def estimate(request):
            degree = 32
            if density is not None:
                r = float(request.cutoff)
                expected = (4 * pi / 3) * r * r * r * density
                if not request.directed:
                    expected *= .5
                # Guard the speculative allocation for pathological cells.
                # Overflows report exact lengths and are retried, never capped.
                if isfinite(expected) and expected <= n:
                    degree = max(1, ceil(expected * (1 + 1 / 8)))
            if request.max_neighbors is not None:
                degree = min(degree, int(request.max_neighbors))
            return max(1, n * degree)

        capacities = tuple(estimate(r) for r in requests)
    return validate_capacities(requests, capacities)


def retry_capacities(counts, capacities, *, attempt):
    """Inspect host [edges, groups, status] rows and grow only overflowing outputs."""
    errors = int(np.bitwise_or.reduce(counts[:, 2]))
    if errors & 2:
        raise ValueError("Non-finite coordinates or invalid periodic lattice in CUDA neighbors")
    if errors & 4:
        raise OverflowError("CUDA neighbor image, coordinate or count exceeds the supported range")
    if errors == 0:
        return None
    if errors != 1 or attempt:
        raise RuntimeError(f"Unexpected CUDA neighbor status after capacity planning: {counts}")
    return tuple(cap if cap >= need else min(_I32_MAX, need + (need + 7) // 8)
                 for cap, need in zip(capacities, map(int, counts[:, 0]), strict=True))


def checked_graphs(positions, requests, *, cell=None, pbc=None, capacities=None):
    """Eager search plus a single host copy of the small [request, 3] status array.

    Reuse the resulting capacities across steps. Capacity is an allocation
    hint only. On overflow the kernel reports the exact required edge counts.
    """
    search, flags, requests, capacities = _arguments(positions, requests, cell, pbc, capacities, checked=True)
    if search is _jax_search:
        import jax
        if isinstance(positions, jax.core.Tracer) or isinstance(cell, jax.core.Tracer):
            raise ValueError("Inside jax.jit, use checked=False, static capacities and check counts[2]")
    for attempt in range(2):
        graphs, status = search(positions, cell, flags, requests, capacities)
        if hasattr(status, "is_cuda"):
            counts = status.cpu().numpy()
        else:
            counts = np.asarray(status)
        capacities = retry_capacities(counts, capacities, attempt=attempt)
        if capacities is None:
            return graphs, counts
        del graphs, status


def neighbor_list_cuda(positions, requests, *, cell=None, pbc=None, capacities=None, checked=True):
    """Search on-device. Results have static capacities; counts describe valid rows.

    With checked=False no device-to-host synchronization is introduced. The
    caller must supply capacities and reject *all* outputs if any counts[2]
    is nonzero, including before updating an integrator inside a jitted loop.
    """
    if checked:
        return checked_graphs(positions, requests, cell=cell, pbc=pbc, capacities=capacities)[0]
    search, flags, requests, capacities = _arguments(positions, requests, cell, pbc, capacities, checked=False)
    return search(positions, cell, flags, requests, capacities)[0]
