"""Minimal smoke test for an installed CURATOR binary wheel."""

from __future__ import annotations

import importlib
import importlib.machinery
from importlib.resources import files
import os
import sys

import numpy as np

from curator.native import NeighborRequest, neighbor_list, neighbor_pairs


# This smoke environment has only NumPy. Both optional backends must be
# discoverable without importing a training framework or plugin runtime.
for package in (
    "curator.api", "curator.core", "curator.backends.jax", "curator.backends.jax.lammps",
    "curator.native.painn", "curator.native.mace", "curator.simulate.lammps_package",
    "curator_mcp", "curator_mcp.direct",
):
    importlib.import_module(package)
assert not {"torch", "jax", "lightning", "mcp"}.intersection(sys.modules)
for resource in (
    "configs/train.yaml", "configs/evaluate.yaml", "_revision.txt",
    "configs/simulator/lammps.yaml", "configs/simulator/engine/lammps.yaml",
    "simulate/engines/lammps/templates/default.in",
    "native/_cuda_build.py", "native/neighbors/cpu_search.h", "native/neighbors/csr.h",
    "native/neighbors/csr_cuda.cu", "native/neighbors/neighbor_cuda.h",
    "native/neighbors/neighbors_cuda.cu", "native/neighbors/ffi.cpp",
    "native/painn/_cuda.py", "native/painn/_torch.py", "native/painn/_jax.py",
    "native/painn/messages.cu", "native/painn/messages.h", "native/painn/ffi.cpp",
    "native/mace/tiles.py", "native/mace/compact.cu", "native/mace/compact.h", "native/mace/ffi.cpp",
    "native/mtp/mtp_cuda.h", "native/nep/nep_cuda.h",
    "native/dual.h", "native/mtp/mtp_math.h", "native/mtp/mtp_cuda.cu", "native/mtp/mtp.cpp",
    "native/nep/nep_math.h", "native/nep/nep_cuda.cu", "native/nep/nep.cpp",
    "native/nep/e3nn_LICENSE.txt", "native/radial.h",
    "native/ace/ace_cuda.h", "native/ace/ace_cuda.cu", "native/ace/ace.cpp",
    "native/cace/cace_cuda.h", "native/cace/cace_cuda.cu", "native/cace/cace.cpp",
    "native/dpa4c/dpa4c_cuda.h", "native/dpa4c/dpa4c_cuda.cu", "native/dpa4c/dpa4c.cpp",
    "native/dpa4c/dpa4c_small.cu",
    "configs/model/force_output/direct.yaml", "configs/model/force_output/gradient.yaml",
    "configs/model/atom_embedding/projected_teacher.yaml",
    "configs/task/outputs/energy_force_node_feature_distill.yaml",
    "configs/task/outputs/energy_force_gradient_distill.yaml",
    "configs/trainer/callbacks/distill_loss_weight_schedule.yaml",
    "configs/model/qeq_stationarity.yaml", "configs/task/outputs/energy_force_charge.yaml",
    "configs/model/representation/ace.yaml", "configs/model/representation/cace.yaml",
    "configs/model/representation/dpa4c.yaml", "configs/model/representation/dpa4c_small.yaml",
):
    assert files("curator").joinpath(resource).is_file(), resource

if expected := os.environ.get("CURATOR_GIT_COMMIT"):
    revision = files("curator").joinpath("_revision.txt").read_text(encoding="utf-8").strip()
    assert revision == expected, (revision, expected)

native_module = importlib.import_module("curator.native._neighbors")
module_path = str(native_module.__file__)
assert any(module_path.endswith(suffix) for suffix in importlib.machinery.EXTENSION_SUFFIXES), module_path

positions = np.array([[0.0, 0.0, 0.0], [0.5, 0.0, 0.0]], dtype=np.float64)
assert neighbor_pairs(positions, 1.0).count == 1
directed, half = neighbor_list(positions, [NeighborRequest(1., directed=True, csr=True),
                                           NeighborRequest(.25)])
np.testing.assert_array_equal(directed.row_ptr, [0, 1, 2])
assert half.counts.tolist() == [0, 0, 0]

periodic = neighbor_pairs(
    np.zeros((1, 3), dtype=np.float64),
    2.1,
    cell=np.eye(3, dtype=np.float64) * 2.0,
    pbc=[True, True, True],
)
assert periodic.count == 3

print(f"CURATOR native wheel OK: {module_path}")
