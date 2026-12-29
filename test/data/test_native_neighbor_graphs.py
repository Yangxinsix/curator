"""Geometry-only checks of fused neighbor requests on the host and on CUDA.

Run the optional CUDA suites separately with CURATOR_TEST_CUDA=1 and
`-k torch_cuda` or `-k jax_cuda` (JAX_ENABLE_X64=1).
"""
from collections import Counter
from itertools import product
import os

import numpy as np
import pytest

from curator.native.neighbors import NeighborRequest, neighbor_list


CUDA = ("torch_cuda", "jax_cuda")


@pytest.fixture(params=("numpy", *CUDA))
def backend(request):
    name = request.param
    if name == "numpy":
        return np.asarray
    if os.getenv("CURATOR_TEST_CUDA") != "1":
        pytest.skip("set CURATOR_TEST_CUDA=1 to exercise the native CUDA search")
    if name == "torch_cuda":
        import torch

        assert torch.cuda.device_count() == 1
        if not os.getenv("SLURM_JOB_ID"):
            request.getfixturevalue("cuda_guard")
        return lambda a: torch.as_tensor(a, device="cuda")
    import jax

    assert jax.config.x64_enabled, "set JAX_ENABLE_X64=1"
    device, = jax.devices("gpu")
    return lambda a: jax.device_put(a, device=device)


def _host(graph, x):
    """Verify residency before inspecting the result."""
    def array(a):
        if a is None:
            return None
        if isinstance(x, np.ndarray):
            assert isinstance(a, np.ndarray)
        elif hasattr(x, "detach"):
            assert a.device == x.device and a.is_cuda
            return a.detach().cpu().numpy()
        else:
            assert a.devices() == x.devices()
        return np.asarray(a)
    return type(graph)(*map(array, graph))


def _enumerate(x, cell, pbc, cutoff):
    """Brute force in the original frame, with no bins or wrapped coordinates.

    If an image displacement fits in the sphere, its projection on dual
    vector k has magnitude at most radius * norm(dual[k]). Center that box
    separately on each atom pair, so large integer translations cost little.
    """
    axes = np.flatnonzero(pbc)
    dual = np.linalg.pinv(cell[axes])
    extent = np.ceil(np.linalg.norm(dual, axis=0) * np.sqrt(cutoff**2 + 1e-12) + .5)
    translations = np.asarray(list(product(*(range(-int(n), int(n) + 1) for n in extent))))
    for i in range(len(x)):
        for j in range(len(x)):
            delta = x[j] - x[i]
            shifts = np.zeros((len(translations), 3), np.int64)
            shifts[:, axes] = translations - np.rint(delta @ dual)
            d2 = np.sum((delta + shifts @ cell)**2, axis=1)
            for k in np.flatnonzero((d2 > 1e-24) & (d2 <= cutoff**2 + 1e-12)):
                yield i, j, *shifts[k]


def _assert_graph(graph, n, request, expected, x, cell):
    m, u, status = graph.counts
    assert status == 0 and m == len(expected)
    assert graph.edges.dtype == np.int32
    assert graph.shifts.dtype.kind == "i"
    assert graph.edges.shape[1:] == (2,) and graph.shifts.shape == (len(graph.edges), 3)
    edges, shifts = graph.edges[:m], graph.shifts[:m]
    assert Counter(map(tuple, np.column_stack((edges, shifts)))) == Counter(expected)
    if request.distance:
        i, j = edges.T
        distance = np.linalg.norm(x[j] - x[i] + shifts @ cell, axis=1)
        np.testing.assert_allclose(graph.distances[:m], distance, atol=2e-12, rtol=2e-12)
    else:
        assert graph.distances is None
    if request.csr:
        row = graph.row_ptr
        assert row.shape == (n + 1,) and row[0] == 0 and row[-1] == m
        np.testing.assert_array_equal(np.repeat(np.arange(n), np.diff(row)), edges[:, 0])
    else:
        assert graph.row_ptr is None
    if request.group_images:
        groups, unique = graph.pair_id[:m], graph.unique[:u]
        assert u == len(set(map(tuple, edges))) == len(unique)
        assert np.all((groups >= 0) & (groups < u))
        np.testing.assert_array_equal(unique[groups], edges)
    else:
        assert graph.pair_id is None and graph.unique is None and u == 0


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("positions,cell,pbc", [
    pytest.param([], np.zeros((3, 3)), (False, False, False), id="empty"),
    pytest.param([[0, 0, 0], [1, 0, 0], [0, 1.00001, 0], [23, 8, 6]], np.zeros((3, 3)),
                 (False, False, False), id="cutoff-and-empty-row"),
    pytest.param([[-2**22, -2**22, -2**22], [-2**22 + .5, -2**22, -2**22],
                  [2**22, 2**22, 2**22], [2**22, 2**22, 2**22 - .5]], np.zeros((3, 3)),
                 (False, False, False), id="sparse-vacuum"),
    pytest.param([[0, 0, 0]], np.eye(3), (True, True, True), id="periodic-self"),
    pytest.param([[1, 0, 0], [0, 0, 0]], np.diag([2., 8., 8.]), (True, True, True),
                 id="two-images-at-half-box"),
    pytest.param([[0, 0, 0], [2.05, .2, -.15], [1.1, .42, .9]], np.diag([12., 11., 9.]),
                 (True, True, True), id="single-image"),
    pytest.param([[0, 3, .4], [1, -2, .3], [.2, .1, .2]],
                 [[2.1, .8, .1], [-.7, 1.7, .3], [.2, -.1, 1.9]],
                 (True, True, True), id="skew"),
    pytest.param([[0, .2, .3], [1.6, .4, 1.1], [.1, -1., .2]],
                 [[2., .2, .4], [0., 0., 0.], [.1, .2, 1.8]],
                 (True, False, True), id="slab"),
    pytest.param([[0, 0, 0], [.5, .2, 1.2]], [[0., 0., 0.], [.3, 1.4, -.2], [0., 0., 0.]],
                 (False, True, False), id="wire"),
])
def test_fused_views(backend, dtype, positions, cell, pbc):
    lattice = np.asarray(cell, dtype=dtype)
    xyz = np.array(positions, dtype=dtype).reshape(-1, 3)
    if len(xyz):
        xyz[0] += (np.asarray([174, -292, 4]) * pbc) @ lattice
    requests = (
        NeighborRequest(2.35, group_images=True, csr=True, distance=True),
        NeighborRequest(1., directed=True, csr=True, distance=True),
        NeighborRequest(2.35, directed=True),
        NeighborRequest(1.),
    )
    x = backend(xyz)
    results = neighbor_list(x, requests, cell=backend(lattice), pbc=pbc)
    host, cell = xyz.astype(float), lattice.astype(float)
    for req, graph in zip(requests, results, strict=True):
        expected = list(_enumerate(host, cell, pbc, req.cutoff))
        if not req.directed:
            expected = [r for r in expected if r[0] < r[1] or (r[0] == r[1] and r[2:] > (0, 0, 0))]
        _assert_graph(_host(graph, x), len(xyz), req, expected, host, cell)


def test_capped_ties_preserve_other_requests(backend):
    # The old Native order picks forward before reverse when distances tie.
    xyz = np.array([[-1., 0, 0], [0., 0, 0], [1., 0, 0], [1.8, 0, 0]])
    x = backend(xyz)
    requests = (NeighborRequest(3., directed=True, max_neighbors=1, csr=True, distance=True),
                NeighborRequest(3., directed=True))
    limited, full = neighbor_list(x, requests)
    cell = np.zeros((3, 3))
    selected = [(i, j, 0, 0, 0) for i, j in enumerate((1, 2, 3, 2))]
    _assert_graph(_host(limited, x), len(x), requests[0], selected, xyz, cell)
    _assert_graph(_host(full, x), len(x), requests[1],
                  list(_enumerate(xyz, cell, (False,) * 3, 3.)), xyz, cell)


def test_coincident_is_per_request_and_excludes_zero_self(backend):
    x = backend(np.zeros((3, 3)))
    requests = (NeighborRequest(.5), NeighborRequest(.5, include_coincident=True, distance=True))
    default, all_pairs = neighbor_list(x, requests)
    assert tuple(_host(default, x).counts) == (0, 0, 0)
    expected = [(0, 1, 0, 0, 0), (0, 2, 0, 0, 0), (1, 2, 0, 0, 0)]
    _assert_graph(_host(all_pairs, x), 3, requests[1], expected, np.zeros((3, 3)), np.zeros((3, 3)))


def test_strict_and_inclusive_cutoffs_are_independent(backend):
    x = backend(np.array([[0., 0., 0.], [0., 0., 0.], [1., 0., 0.], [1.5, 0., 0.]]))
    requests = (NeighborRequest(1., include_coincident=True, strict_cutoff=True),
                NeighborRequest(1.), NeighborRequest(1., strict_cutoff=True))
    inside, inclusive, strict = [_host(g, x) for g in neighbor_list(x, requests)]

    def pairs(graph):
        return set(map(tuple, graph.edges[:graph.counts[0]]))

    assert pairs(inside) == {(0, 1), (2, 3)}
    assert pairs(inclusive) == {(0, 2), (1, 2), (2, 3)}
    assert pairs(strict) == {(2, 3)}


def test_periodic_stencil_includes_the_same_tolerance_as_the_distance_test(backend):
    x = backend(np.zeros((1, 3)))
    cell = backend(np.diag([1. + 2e-13, 1. + 2e-12, 4.]))
    g, = neighbor_list(x, [NeighborRequest(1.)], cell=cell, pbc=(True,) * 3)
    graph = _host(g, x)
    assert tuple(graph.counts) == (1, 0, 0)
    np.testing.assert_array_equal(graph.shifts[0], [1, 0, 0])


@pytest.mark.parametrize("position_dtype,cell_dtype,shift", [
    (np.float32, np.float64, 0),
    (np.float64, np.float32, -1),
])
def test_mixed_precision_keeps_the_more_precise_input(backend, position_dtype, cell_dtype, shift):
    # The 2e-8 offset rounds away only on the float32 input. Downcasting the
    # other input would admit two images at radius 1 instead of exactly one.
    xyz = np.array([[0., 0, 0], [1. + 2e-8, 0, 0]], dtype=position_dtype)
    cell = np.diag([2. + 2e-8, 7., 7.]).astype(cell_dtype)
    req = NeighborRequest(1., group_images=True, distance=True)
    x = backend(xyz)
    g, = neighbor_list(x, [req], cell=backend(cell), pbc=(True, False, False))
    _assert_graph(_host(g, x), 2, req, [(0, 1, shift, 0, 0)], xyz.astype(float), cell.astype(float))


@pytest.mark.parametrize("kw", [
    {"cutoff": 0.}, {"cutoff": np.nan}, {"cutoff": np.inf},
    {"cutoff": 1., "directed": True, "group_images": True},
    {"cutoff": 1., "max_neighbors": 2},
    {"cutoff": 1., "directed": True, "max_neighbors": 0},
])
def test_invalid_request(kw):
    with pytest.raises(ValueError):
        neighbor_list(np.ones((1, 3)), [NeighborRequest(**kw)])


def test_elide_only_when_safe():
    req = NeighborRequest(1., group_images=True)
    x = np.array([[0., 0, 0], [1., 0, 0]])
    for length, repeated in [(4., False), (2., True)]:
        g, = neighbor_list(x, [req], cell=np.eye(3) * length, pbc=(True,) * 3, elide_identity=True)
        if repeated:
            assert len(g.edges) == 2 and len(g.unique) == 1
            np.testing.assert_array_equal(g.pair_id, [0, 0])
        else:
            assert len(g.edges) == 1 and g.pair_id is None and g.unique is None


def test_host_reserved_storage_is_not_a_physical_cap():
    xyz = np.array([[0., 0., 0.], [1., 0., .25]])
    cell, pbc = np.diag([2.5, 5., 5.]), (True, False, False)
    requests = (NeighborRequest(2., directed=True, distance=True, csr=True),
                NeighborRequest(3., group_images=True))
    reference = neighbor_list(xyz, requests, cell=cell, pbc=pbc)
    for sizes in ((1, 1), (120, 200)):
        graphs = neighbor_list(xyz, requests, cell=cell, pbc=pbc, capacities=sizes)
        for size, g, ref in zip(sizes, graphs, reference, strict=True):
            n = len(ref.edges)
            assert len(g.edges) == max(size, n)
            np.testing.assert_array_equal(g.counts, ref.counts)
            for name in ("edges", "shifts", "distances", "pair_id"):
                arr = getattr(g, name)
                if arr is not None:
                    np.testing.assert_array_equal(arr[:n], getattr(ref, name))
                    assert np.all(arr[n:] == (len(xyz) if name == "edges" else 0))
            for name in ("row_ptr", "unique"):
                np.testing.assert_array_equal(getattr(g, name), getattr(ref, name))
    for invalid in ((1,), (1., 2), (1, -1), (True, 3)):
        with pytest.raises(ValueError):
            neighbor_list(xyz, requests, capacities=invalid)


def test_periodic_capacity_hints_follow_volume_and_request_geometry():
    from curator.native.neighbors.gpu import initial_capacities

    requests = (NeighborRequest(3., directed=True), NeighborRequest(6.), NeighborRequest(3., True, max_neighbors=2))
    cell = np.diag([10., 12., 14.])
    n = 512
    a = initial_capacities(n, requests, host_cell=cell, pbc=(1, 1, 1))
    b = initial_capacities(2*n, requests, host_cell=cell * [1., 1., 2.], pbc=(1, 1, 1))
    assert a[0] < a[1] and a[2] == 2*n
    assert b == tuple(2 * size for size in a)
    assert initial_capacities(n, requests, host_cell=cell, pbc=(1, 1, 0)) == initial_capacities(n, requests)
    assert initial_capacities(n, requests, a, host_cell=2*cell, pbc=(1, 1, 1)) == a


def test_jax_cpu_rejects_shift_that_would_wrap_in_int32():
    jax = pytest.importorskip("jax")
    if os.getenv("JAX_PLATFORMS") and "cpu" not in os.environ["JAX_PLATFORMS"].split(","):
        pytest.skip("CPU backend disabled")
    try:
        from jax import enable_x64
    except ImportError:
        from jax.experimental import enable_x64
    x = np.array([[3., 0, 0], [2.**34, 0, 0]], dtype=np.float32)
    kwargs = dict(cell=np.eye(3) * 4., pbc=(True,) * 3)
    reqs = (NeighborRequest(1.2),)
    g, = neighbor_list(x, reqs, **kwargs)
    np.testing.assert_array_equal(g.shifts, [[1 - 2**32, 0, 0]])
    with enable_x64(False):
        x_device = jax.device_put(x, jax.devices("cpu")[0])
        with pytest.raises(OverflowError):
            neighbor_list(x_device, reqs, **kwargs)
        with pytest.raises(ValueError, match="x64"):
            neighbor_list(x_device[:1], [NeighborRequest(1., distance=True)])


def test_many_rows_match_complete_lattice_shells(backend):
    # Cross CPU work partitions, GPU blocks and the 32-neighbor boundary.
    side = 12
    points = np.indices((side,) * 3).reshape(3, -1).T.astype(float)
    np.random.default_rng(17).shuffle(points)
    x, cell = backend(points), np.eye(3) * side
    requests = (NeighborRequest(2.25), NeighborRequest(2.25, directed=True, max_neighbors=6),
                NeighborRequest(1.01, directed=True, csr=True))
    graphs = neighbor_list(x, requests, cell=backend(cell), pbc=(True,) * 3)
    shells = ((1, 6), (2, 12), (3, 8), (4, 6), (5, 24))
    for q, g in enumerate(graphs):
        graph = _host(g, x)
        m, _, status = graph.counts
        assert status == 0 and m == (28 if q == 0 else 6) * len(points)
        edges, shifts = graph.edges[:m], graph.shifts[:m]
        i, j = edges.T
        assert np.all((0 <= edges) & (edges < len(points)))
        if q == 0:
            assert np.all(i < j)
        else:
            np.testing.assert_array_equal(np.bincount(i, minlength=len(points)), 6)
        assert len(set(map(tuple, edges))) == m
        delta = points[j] - points[i] + shifts @ cell
        d2 = np.sum(delta**2, axis=1)
        want = {d: n * (len(points) // 2) for d, n in shells} if q == 0 else {1: m}
        assert Counter(d2) == want
        if q == 2:
            np.testing.assert_array_equal(graph.row_ptr, 6 * np.arange(len(points) + 1))
            np.testing.assert_array_equal(i, np.repeat(np.arange(len(points)), 6))


@pytest.mark.parametrize("n,pbc", [(31, (1, 0, 1)), (64, (1, 1, 1)), (97, (0, 0, 0))])
def test_changing_density_and_partial_warp_batches(backend, n, pbc):
    """Cross warp boundaries with sparse, dense and multiply imaged outputs."""
    rng = np.random.default_rng(101 * n)
    requests = (NeighborRequest(.83, directed=True, distance=True),
                NeighborRequest(2.46, group_images=True),
                NeighborRequest(1.9, directed=True, max_neighbors=3, csr=True))
    # Static capacities can be reused over different cells with the same N.
    hints = (n * 16, n * 96, n * 3)
    for scale in (1., 4., 1.4, .93):
        cell = scale * np.array([[3.6, 0., .1], [.4, 3., 0.], [-.3, .2, 3.1]])
        xyz = (rng.random((n, 3)) + np.asarray(pbc) * rng.integers(-16, 17, (n, 3))) @ cell
        ref = neighbor_list(xyz, requests, cell=cell, pbc=pbc, num_threads=1)
        x = backend(xyz)
        kw = dict(num_threads=3) if isinstance(x, np.ndarray) else dict(capacities=hints)
        actual = neighbor_list(x, requests, cell=backend(cell), pbc=pbc, **kw)
        for request, cpu, got in zip(requests, ref, actual, strict=True):
            expected = list(map(tuple, np.column_stack((cpu.edges, cpu.shifts))))
            _assert_graph(_host(got, x), n, request, expected, xyz, cell)


@pytest.mark.parametrize("backend", CUDA, indirect=True)
def test_device_input_errors_are_not_valid_empty_lists(backend):
    requests = (NeighborRequest(1., directed=True),)
    with pytest.raises(ValueError, match="Non-finite|invalid periodic"):
        neighbor_list(backend(np.array([[np.nan, 0., 0.]])), requests, capacities=(1,))
    with pytest.raises(ValueError, match="Non-finite|invalid periodic"):
        neighbor_list(backend(np.zeros((1, 3))), requests, cell=backend(np.zeros((3, 3))),
                      pbc=(True, True, True), capacities=(1,))


@pytest.mark.parametrize("backend", CUDA, indirect=True)
def test_capacity_status_and_retry(backend):
    xyz = np.array([[.2, 0, 0], [.4, .2, 0], [0., .1, .1]])
    x = backend(xyz)
    requests = (NeighborRequest(.6, directed=True, csr=True), NeighborRequest(.9, group_images=True))

    def raw(positions):
        return neighbor_list(positions, requests, capacities=(2, 1), checked=False)

    if not hasattr(x, "detach"):
        import jax
        raw = jax.jit(raw)
    for result, needed in zip(raw(x), (6, 3), strict=True):
        count, _, status = _host(result, x).counts
        assert status & 1 and count == needed
    graphs = neighbor_list(x, requests, capacities=(2, 1))
    for graph, req in zip(graphs, requests, strict=True):
        expected = list(_enumerate(xyz, np.zeros((3, 3)), (False,) * 3, req.cutoff))
        if not req.directed:
            expected = [edge for edge in expected if edge[0] < edge[1]]
        _assert_graph(_host(graph, x), len(x), req, expected, xyz, np.zeros((3, 3)))
    bad = xyz.copy()
    bad[0, 0] = np.nan
    assert all(_host(g, x).counts[2] & 2 for g in raw(backend(bad)))


@pytest.mark.parametrize("cap", [None, 3])
@pytest.mark.parametrize("periodic", [[False] * 3, [True, False, True], [True] * 3])
def test_host_graph_and_cache_replay_keep_legacy_stable_order(cap, periodic):
    from curator.core.topology import expand_half_edges, native_edges
    from curator.native import neighbor_pairs

    xyz = np.indices((4, 4, 4)).reshape(3, -1).T.astype(float)
    cell = np.eye(3) * 4
    pairs = neighbor_pairs(xyz, 1.5, cell=cell, pbc=periodic)
    half = np.stack((pairs.i, pairs.j), axis=1)
    edges = np.concatenate((half, half[:, ::-1]))
    shifts = np.concatenate((pairs.offsets, -pairs.offsets))
    order = np.argsort(edges[:, 0], kind="stable")
    if cap:
        vectors = xyz[edges[:, 1]] - xyz[edges[:, 0]] + shifts @ cell
        distance = np.linalg.norm(vectors, axis=1)
        groups = [order[edges[order, 0] == i] for i in range(len(xyz))]
        order = np.concatenate([g[np.argsort(distance[g], kind="stable")[:cap]] for g in groups])
    live = native_edges(xyz, cell, periodic, 1.5, cap)
    cached = expand_half_edges(pairs.i, pairs.j, pairs.offsets, xyz, cell, cap)
    for a, b in (live, cached):
        assert a.dtype == b.dtype == np.int64
        np.testing.assert_array_equal(a, edges[order])
        np.testing.assert_array_equal(b, shifts[order])
