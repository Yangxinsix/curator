"""Keep integer topology in source coordinates until FP32 graph packing."""

import numpy as np
import pytest
from ase import Atoms
from ase.io import write

from curator.backends.jax.data import Frame, collate, read_frames
from curator.core.batching import Bucket


def _images(*, slab=False):
    cell = [[4.7, .12, .01], [.73, 6., .037], [.91, .22, 4.3]]
    atoms = Atoms("LiHO", scaled_positions=[[.115, .28, .167], [.924, .31, .854], [.263, .279, .365]],
                  cell=cell, pbc=[True, not slab, True])
    if slab:
        atoms.cell[1] = 0  # Unused cell vectors need not span three dimensions.
    images = np.array([[1000, -899, 30], [-994, 704, -951], [39, -550, 444]])
    images[:, ~atoms.pbc] = 0
    moved = atoms.copy()
    moved.positions += images @ atoms.cell.array
    return atoms, moved, images


def _pack(frame, dtype=np.float32):
    return collate([frame], [Bucket(2, 5, 8)], dtype)


def test_partial_periodic_images_with_cached_and_capped_topology(tmp_path, monkeypatch):
    import curator.native

    atoms, moved, images = _images(slab=True)
    path = tmp_path / "images.traj"
    write(path, moved)
    ref = Frame.from_atoms(atoms, 2.6, max_neighbors=1)
    direct = Frame.from_atoms(moved, 2.6, max_neighbors=1)

    def cached():
        frames, _ = read_frames(path, 2.6, max_neighbors=1, cache_dir=tmp_path, cache_topology=True)
        return frames["evaluation"][0]

    miss = cached()
    monkeypatch.setattr(curator.native, "neighbor_pairs", lambda *args, **kwargs: pytest.fail("cache miss"))
    hit = cached()
    expected = _pack(ref)
    assert len(ref.edges) == 3
    i, j = ref.edges.T
    for frame in (direct, miss, hit):
        packed = _pack(frame)
        for key in ("positions", "_cell_shift", "_edge_index", "edge_mask"):
            np.testing.assert_array_equal(packed[key], expected[key])
        # Teacher fingerprints and FP64 graph replays must retain the original images.
        np.testing.assert_array_equal(frame.positions, moved.positions)
        np.testing.assert_array_equal(frame.shifts, ref.shifts + images[i] - images[j])
        raw = _pack(frame, np.float64)
        np.testing.assert_array_equal(raw["positions"][:3], moved.positions)
        np.testing.assert_array_equal(raw["_cell_shift"][:3], frame.shifts)


def test_periodic_derivatives_and_reciprocal_kernel():
    jax = pytest.importorskip("jax")
    from curator.backends.jax.models.painn import PaiNN
    from curator.backends.jax.models.qeq import coulomb_kernel
    from curator.backends.jax.tasks.observables import predict

    model = PaiNN(num_features=3, num_interactions=1, num_basis=3, cutoff=2.6)
    params = model.initialize(42, np.float32)
    keys = ("energy", "forces", "virial", "stress", "energy_hessian")

    @jax.jit
    def evaluate(params, batch):
        result = predict(model, params, batch, keys)

        def force_loss(weights):
            forces = predict(model, weights, batch, "forces")["forces"]
            return (forces ** 2).sum()

        result["mixed"] = jax.grad(force_loss)(params)["message_layers.0.filter_layer.weight"]
        result["kernel"] = coulomb_kernel(batch, batch["positions"], sigma=.75, reciprocal_shell=2)
        return result

    atoms, moved, _ = _images()
    reference, actual = (
        evaluate(params, _pack(Frame.from_atoms(a, 2.6, max_neighbors=2))) for a in (atoms, moved)
    )
    for key, value in actual.items():
        assert np.isfinite(value).all()
        assert np.any(value)
        np.testing.assert_array_equal(value, reference[key], err_msg=key)


def test_nonperiodic_coordinates_are_not_folded():
    _, moved, _ = _images()
    moved.pbc = False
    batch = _pack(Frame.from_atoms(moved, 2.6))
    np.testing.assert_array_equal(batch["positions"][:3], moved.positions.astype(np.float32))


def test_wire_wraps_only_the_periodic_axis_and_keeps_cell_faces_stable():
    atoms = Atoms("H", positions=[[-1000 * 3.7, -20., 30.]], cell=[3.7, 5., 6.], pbc=[1, 0, 0])
    frame = Frame.from_atoms(atoms, 2.6)
    np.testing.assert_allclose(_pack(frame)["positions"][0], [0., -20., 30.], atol=1.e-10)
