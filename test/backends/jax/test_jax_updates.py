"""One logical objective across domains, irregular microbatches and CPU replicas."""

import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

jax = pytest.importorskip("jax")
pytest.importorskip("optax")
try:
    from jax import enable_x64
except ImportError:
    from jax.experimental import enable_x64

from curator.backends.jax.tasks.objectives import Target
from curator.backends.jax.train.step import Calibration, make_step, optimizer
from curator.backends.jax.train.updates import make_update


class _Harmonic:
    """Exercise the mixed force derivative without compiling a full network."""

    def __init__(self, require_replicas=False):
        self.require_replicas = require_replicas

    def energy(self, params, batch, positions):
        atom = (positions ** 2).sum(axis=-1) * params["slope"] + params["bias"]
        if self.require_replicas:
            # The parallel test must actually run under an axis of size two.
            atom = atom * (jax.lax.psum(1, "replica") / 2.)
        return jax.ops.segment_sum(atom, batch["_image_index"], num_segments=len(batch["n_atoms"]))


def _batch(ids, capacity):
    """Each frame has one or two atoms. Padding, masks and domain weights vary."""
    g, n = capacity + 1, 2 * capacity + 1
    batch = dict(
        n_atoms=np.zeros(g, np.int32), _image_index=np.full(n, g - 1, np.int32),
        _domain=np.zeros(g, np.int32), weight=np.zeros(g), domain_weight=np.zeros(g),
        positions=np.zeros((n, 3)), atomic_numbers=np.zeros(n, np.int32),
        graph_mask=np.zeros(g, bool), node_mask=np.zeros(n, bool),
        targets=dict(energy=np.zeros(g), forces=np.zeros((n, 3)), teacher_forces=np.zeros((n, 3))),
        masks={key: np.zeros(g, bool) for key in ("energy", "forces", "teacher_forces")},
    )
    offset = 0
    for i, idx in enumerate(ids):
        count = 1 + idx % 2
        atoms = slice(offset, offset + count)
        batch["n_atoms"][i] = count
        batch["graph_mask"][i] = batch["node_mask"][atoms] = True
        batch["_image_index"][atoms] = i
        batch["_domain"][i] = idx % 2
        batch["weight"][i] = 1.2 - .1 * idx
        batch["domain_weight"][i] = 1. if idx % 2 else .3
        batch["positions"][atoms] = np.arange(count * 3).reshape(-1, 3) * .7 + .2 * idx
        batch["atomic_numbers"][atoms] = [1, 6][:count]
        batch["targets"]["energy"][i] = .6 * idx
        batch["targets"]["forces"][atoms] = .1 - .3 * idx
        batch["targets"]["teacher_forces"][atoms] = .2 + .4 * idx
        batch["masks"]["energy"][i] = idx not in (1, 3)
        batch["masks"]["forces"][i] = idx != 2
        batch["masks"]["teacher_forces"][i] = idx in (0, 5)
        if idx == 3:
            batch["targets"]["forces"][offset, 1] = np.nan
        offset += count
    return batch


def _calibration():
    refs = np.zeros((2, 119))
    refs[:, 1], refs[:, 6] = [.1, .25], [-.2, -.9]
    return Calibration(shift=[.2, .4], scale=[.7, 1.2], atomic_energies=refs)


def _check_window(devices):
    with enable_x64(True), jax.default_device(jax.local_devices()[0]):
        calibration = _calibration()
        targets = (
            Target("energy", per_atom=True), Target("forces", reduction="per_species"),
            Target("teacher", prediction="forces", label="teacher_forces",
                   loss="vector_huber", reduction="per_structure"),
        )
        weights = {"energy": .5, "forces": 3., "teacher": 2.}
        tx = optimizer(amsgrad=True, weight_decay=.03)
        params = ema = {"slope": np.array(.2), "bias": np.array(.4)}
        state = tx.init(params)
        options = dict(targets=targets, clip=.7, decay=.85, use_num_updates=False)
        step = make_step(_Harmonic(), calibration, weights, tx, **options)
        run = make_update(_Harmonic(devices == 2), calibration, weights, tx, devices=devices, **options)

        # Only three batches have one common bucket. Both buckets have a partial
        # final replica group, and repeated labels span different group sizes.
        parts = [_batch([0], 2), _batch([1, 2], 3), _batch([3, 4], 2), _batch([5], 2)]
        entire = _batch(range(6), 6)
        for index in range(2):
            reference = step(params, ema, state, entire, .01, index)
            result = run(params, ema, state, parts, .01, index)
            assert bool(result[-1])
            assert jax.tree.structure(result[:-1]) == jax.tree.structure(reference)
            for actual, expected in zip(jax.tree.leaves(result[:-1]), jax.tree.leaves(reference)):
                np.testing.assert_allclose(actual, expected, rtol=2e-12, atol=2e-12)
            params, ema, state = result[:3]
        assert int(state[0].count) == 2
        assert int(result[4]["energy_count"]) == 4
        assert int(result[4]["forces_count"].sum()) == 23
        assert int(result[4]["teacher_count"]) == 2

        # Labels in the first shard have zero weight. Others are missing.
        parts[0]["domain_weight"].fill(0.)
        for part in parts[1:]:
            for mask in part["masks"].values():
                mask.fill(False)
        no_op = run(params, ema, state, parts, .01, 2)
        assert not bool(no_op[-1])
        assert float(no_op[3]) == 0.
        for previous, actual in zip(jax.tree.leaves(result[:3]), jax.tree.leaves(no_op[:3])):
            np.testing.assert_array_equal(previous, actual)
        with pytest.raises(ValueError, match="microbatch"):
            run(params, ema, state, [], .01, 2)


def test_accumulate_irregular_microbatches():
    _check_window(1)


def test_two_logical_cpu_replicas():
    # Device discovery is process-global and may already have run in pytest.
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", JAX_PLATFORMS="cpu", JAX_NUM_CPU_DEVICES="2",
               XLA_FLAGS="--xla_force_host_platform_device_count=2")
    path = Path(__file__).resolve()
    env["PYTHONPATH"] = os.pathsep.join([str(path.parents[3]), env.get("PYTHONPATH", "")])
    subprocess.run([sys.executable, str(path)], check=True, env=env, timeout=120)


def test_domain_and_species_calibration():
    with enable_x64(True):
        cal = _calibration()
        batch = _batch([0, 1], 2)
        energy, forces = cal.physical((np.ones(3), np.ones((5, 3))), batch)
        np.testing.assert_allclose(energy, [1., 1.35, 0.])
        np.testing.assert_allclose(forces[:, 0], [.7, 1.2, 1.2, 0., 0.])
        with pytest.raises(ValueError, match="119"):
            Calibration(atomic_energies=[0., 1.])
        with pytest.raises(ValueError, match="domains"):
            Calibration(scale=[1., 2.], shift=[.1])
        with pytest.raises(ValueError, match="positive"):
            Calibration(scale=0.)


if __name__ == "__main__":
    _check_window(2)
