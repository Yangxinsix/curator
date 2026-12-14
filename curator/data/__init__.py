from ._data_reader import (
    AseDataReader, 
    Trajectory, 
    CombinedTrajectoryReader, 
    CombinedTrajectoryWriter,
)
from ._neighborlist import (
    wrap_positions, 
    TorchNeighborList, 
    BatchNeighborList,
    BatchedCellList,
    Asap3NeighborList,
    MatScipyNeighborList,
    NativeNeighborList,
    NeighborListTransform,
)
from .dataset import AseDataset, NumpyDataset, cat_tensors, collate_atomsdata
from .atoms_data import AtomsData
from .collate_atoms_data import collate_atoms_data
from curator.core.statistics import DataContext
from ._type_mapper import TypeMapper
from ._transform import EnsureBidirectionalEdges, Transform, UnitTransform
from .utils import read_trajectory, index_trajectory
from .sampler import BucketBatchSampler, ReplicaAwareDataset
from .padding import micro_pad, PaddedCollate
from ._uncertainty import UncertaintyModule, collect_uncertainty_outputs
from .properties import (
    _DEFAULT_EDGE_FIELDS,
    _DEFAULT_INDEX_FIELDS,
    _DEFAULT_GRAPH_FIELDS,
    _DEFAULT_NODE_FIELDS,
    _EDGE_FIELDS,
    _INDEX_FIELDS,
    _GRAPH_FIELDS,
    _NODE_FIELDS,
)

__all__ = [
    "AseDataReader",
    "Trajectory",
    "CombinedTrajectoryReader",
    "CombinedTrajectoryWriter",
    "wrap_positions",
    "TorchNeighborList",
    "BatchNeighborList",
    "Asap3NeighborList",
    "MatScipyNeighborList",
    "NativeNeighborList",
    "NeighborListTransform",
    "AseDataset",
    "NumpyDataset",
    "AtomsData",
    "cat_tensors",
    "collate_atomsdata",
    "collate_atoms_data",
    "read_trajectory",
    "TypeMapper",
    "Transform",
    "UnitTransform",
    "EnsureBidirectionalEdges",
    "AtomsDataModule",
    "UncertaintyModule",
    "collect_uncertainty_outputs",
    "_DEFAULT_EDGE_FIELDS",
    "_DEFAULT_INDEX_FIELDS",
    "_DEFAULT_GRAPH_FIELDS",
    "_DEFAULT_NODE_FIELDS",
    "_EDGE_FIELDS",
    "_INDEX_FIELDS",
    "_GRAPH_FIELDS",
    "_NODE_FIELDS",
    "DataContext",
    "BucketBatchSampler",
    "ReplicaAwareDataset",
    "micro_pad",
    "PaddedCollate",
    "BatchedCellList",
    "index_trajectory",
]


def __getattr__(name):
    if name == "AtomsDataModule":
        from .datamodule import AtomsDataModule

        return AtomsDataModule
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(set(globals()).union(__all__))
