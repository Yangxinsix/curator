"""Host MPI keeps ghost rows distinct from both owned atoms and padding."""

from types import SimpleNamespace

import numpy as np
import pytest

from curator.backends.jax.lammps.graph import GraphBuffers


def _frame(**kwargs):
    fields = dict(nlocal=1, ntotal=3, npairs=2, elems=np.array([0, 1, 1]),
                  pair_i=np.array([0, 0]), pair_j=np.array([1, 2]),
                  rij=np.array([[1., 0., 0.], [-1., 0., 0.]]))
    return SimpleNamespace(**dict(fields, **kwargs))


def test_distinct_ghost_indices_and_shrinking_partitions():
    buf = GraphBuffers(np, ["O", "H"], "float32")
    z, edges, dr = buf.pack(_frame(), (4, 3), distributed=True)
    np.testing.assert_array_equal(z, [8, 1, 1, 0])
    np.testing.assert_array_equal(edges[:2], [[0, 1], [0, 2]])
    assert dr.dtype == np.float32
    for total, expected in [(2, [8, 1, 0, 0]), (0, [0, 0, 0, 0])]:
        empty = _frame(nlocal=0, ntotal=total, npairs=0)
        buf.pack(empty, (4, 3), distributed=True)
        np.testing.assert_array_equal(z, expected)


@pytest.mark.parametrize("fields,match", [
    (dict(elems=np.array([0])), "species"),
    (dict(elems=np.array([0, 1, -1])), "species"),
    (dict(pair_i=np.array([0, 1])), "central"),
    (dict(pair_j=np.array([1, 3])), "neighbor"),
    (dict(ntotal=5), "capacity"),
])
def test_distributed_graph_rejects_invalid_ghost_data(fields, match):
    with pytest.raises(ValueError, match=match):
        GraphBuffers(np, ["O", "H"], "float32").pack(_frame(**fields), (4, 3), distributed=True)
