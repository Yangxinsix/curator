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


@pytest.mark.parametrize("length", [50., 1000., 1.e8])
@pytest.mark.parametrize("center", [0., .5, -.5, .91])
def test_short_bond_across_cell_faces_and_half_cells(length, center):
    atoms = Atoms("HH", positions=[[center * length + x, 0., 0.] for x in (-.45, .45)],
                  cell=[length, 10., 10.], pbc=True)
    for moves in ([0, 0], [1, -1]):
        moved = atoms.copy()
        moved.positions[:, 0] += np.asarray(moves) * length
        frame = Frame.from_atoms(moved, 2.6)
        packed = _pack(frame)
        assert packed["edge_mask"].sum() == 2
        i, j = packed["_edge_index"][:2].T
        shifts = packed["_cell_shift"][:2].astype(np.float32)
        vectors = packed["positions"][j] - packed["positions"][i] + shifts @ packed["cell"][0]
        np.testing.assert_allclose(vectors, [[.9, 0., 0.], [-.9, 0., 0.]], atol=1.e-7, rtol=0)
        np.testing.assert_array_equal(frame.positions, moved.positions)


@pytest.mark.parametrize("length", [1.e6, 1.e8])
def test_unrepresentable_distant_clusters_require_higher_precision(length):
    # A distant FP32 bond can be distorted (0.875 instead of 0.9) or vanish.
    atoms = Atoms("H4", positions=[[c + x, 0., 0.] for c in (0., length / 2) for x in (-.45, .45)],
                  cell=[length, 10., 10.], pbc=True)
    frame = Frame.from_atoms(atoms, 2.6)
    np.testing.assert_array_equal(_pack(frame, np.float64)["positions"][:4], atoms.positions)
    with pytest.raises(ValueError, match="float64"):
        _pack(frame)


def test_compact_periodic_images_keep_isolated_bond_derivatives():
    jax = pytest.importorskip("jax")
    from curator.backends.jax.models.painn import PaiNN
    from curator.backends.jax.tasks.observables import predict

    model = PaiNN(num_features=3, num_interactions=1, num_basis=3, cutoff=2.6)
    params = model.initialize(42, np.float32)

    @jax.jit
    def evaluate(params, batch):
        return predict(model, params, batch, ("energy", "forces", "virial", "stress", "energy_hessian"))

    atoms = Atoms("HH", positions=[[-.45, 0., 0.], [.45, 0., 0.]], cell=[1.e8, 10., 10.])
    # Nonperiodic input preserves the original near-origin coordinates.
    reference = evaluate(params, _pack(Frame.from_atoms(atoms, 2.6)))
    atoms.pbc = True
    actual = evaluate(params, _pack(Frame.from_atoms(atoms, 2.6)))
    for key, value in actual.items():
        assert np.isfinite(value).all() and np.any(value)
        np.testing.assert_allclose(value, reference[key], rtol=2.e-6, atol=0, err_msg=key)


def test_sparse_partial_cell_preserves_nonperiodic_coordinates():
    atoms = Atoms("HH", positions=[[-.45, -30., 2.], [.45, -29.5, 2.]],
                  cell=[1.e8, 5., 7.], pbc=[True, False, True])
    moved = atoms.copy()
    moved.positions[1] += atoms.cell[0] - 7 * atoms.cell[2]
    for source in (atoms, moved):
        batch = _pack(Frame.from_atoms(source, 2.6))
        np.testing.assert_array_equal(batch["positions"][:2, 1], atoms.positions[:, 1])
        np.testing.assert_allclose(batch["positions"][1] - batch["positions"][0], [.9, .5, 0.])
        np.testing.assert_array_equal(batch["_cell_shift"][:2], 0)


def test_dense_axis_retains_conventional_cell_images():
    atoms = Atoms("H4", positions=[[x, 0., 0.] for x in (1., 3., 6., 9.)],
                  cell=[10., 10., 10.], pbc=True)
    moved = atoms.copy()
    moved.positions[:, 0] += [1000., -1000., 2000., 0.]
    batch = _pack(Frame.from_atoms(moved, 2.6))
    np.testing.assert_array_equal(batch["positions"][:4], atoms.positions)
