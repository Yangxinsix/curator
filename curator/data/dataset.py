import math
import operator
import os

import torch
from ._data_reader import AseDataReader, worker_reader
from ._neighborlist import NeighborListTransform, NativeNeighborList
from typing import List, Union, Dict, Optional
from ase.io.trajectory import TrajectoryReader
from ase import Atoms
from . import properties
from .atoms_data import AtomsData, atoms_data_from_dict
from .collate_atoms_data import collate_atoms_data
from ._transform import Transform
from .utils import read_trajectory
import numpy as np

class AseDataset(torch.utils.data.Dataset):
    def __init__(
        self, 
        ase_db: Union[List[Atoms], TrajectoryReader, str, List[str]], 
        cutoff: float=5.0, 
        compute_neighbor_list: bool=True, 
        transforms: Optional[List[Transform]] = None,
        default_dtype: torch.dtype = torch.get_default_dtype(),
        task: str = "ase",
        weight: float = 1.0,
        meta: Dict = None,
        return_atoms_data: bool = True,
    ) -> None:
        super().__init__()
        
        self.db = worker_reader(read_trajectory(ase_db))
        transforms = [] if transforms is None else transforms

        self.cutoff = cutoff
        self.default_dtype = default_dtype
        self.atoms_reader = AseDataReader(
            cutoff,
            compute_neighbor_list,
            transforms,
            default_dtype=self.default_dtype,
        )
        self.task = task
        self.weight = weight
        self.meta = meta
        self.return_atoms_data = return_atoms_data
        
    def __len__(self) -> int:
        return len(self.db)

    def get_n_atoms(self, idx: int) -> int:
        return len(self.db[idx])

    def get_pbc(self, idx: int) -> tuple[bool, bool, bool]:
        return tuple(self.db[idx].pbc.tolist())

    def __getitems__(self, indices):
        return [self[i] for i in indices]

    def __getitem__(self, idx):
        idx = operator.index(idx)
        atoms = self.db[idx]
        atoms_data = self.atoms_reader(atoms)
        if not self.return_atoms_data:
            return atoms_data
        meta = dict(self.meta or {})
        meta.setdefault("index", idx)
        weight = float(atoms.info.get("weight", 1.0))
        if not math.isfinite(weight) or weight < 0:
            raise ValueError(f"Frame {idx} weight must be finite and nonnegative")
        return atoms_data_from_dict(atoms_data, task=self.task, weight=self.weight * weight, meta=meta)

    def __del__(self) -> None:
        try:
            db = getattr(self.db, "trajectory", self.db)
            if hasattr(db, "close"):
                db.close()
        except Exception:
            pass

class BambooDataset(torch.utils.data.Dataset):
    def __init__(self, datapath, task: str = "bamboo", weight: float = 1.0, meta: Dict = None, return_atoms_data: bool = True):
        # cutoff is 5.0 A
        self.data = torch.load(datapath, map_location='cpu')
        self.task = task
        self.weight = weight
        self.meta = meta
        self.return_atoms_data = return_atoms_data

    def __getitem__(self, index):
        left_a, right_a = self.data['cumsum_atom'][index], self.data['cumsum_atom'][index+1]
        left_e, right_e = self.data['cumsum_edge'][index], self.data['cumsum_edge'][index+1]
        atoms_dict = {
            properties.Z: self.data['atom_types'][left_a:right_a],
            properties.R: self.data['pos'][left_a:right_a],
            properties.n_atoms: (right_a - left_a).unsqueeze(0),
            properties.n_pairs: (right_e - left_e).unsqueeze(0),
            properties.edge_idx: self.data['edge_index'][left_e:right_e] - self.data['cumsum_atom'][index],
            properties.edge_diff: self.data['pos'][self.data['edge_index'][left_e:right_e, 1]] - \
                self.data['pos'][self.data['edge_index'][left_e:right_e, 0]],
            properties.energy: self.data['energy'][index].unsqueeze(0),
            properties.forces: self.data['forces'][left_a:right_a],
            properties.virial: self.data['virial'][index].flatten()[[0, 4, 8, 5, 2, 1]].unsqueeze(0),
        }

        if not self.return_atoms_data:
            return atoms_dict
        meta = dict(self.meta or {})
        meta.setdefault("index", operator.index(index))
        return atoms_data_from_dict(atoms_dict, task=self.task, weight=self.weight, meta=meta)

    def get_n_atoms(self, index: int) -> int:
        left_a, right_a = self.data['cumsum_atom'][index], self.data['cumsum_atom'][index+1]
        return int((right_a - left_a).item())

    def to_ase_atoms(self, index):
        sample = self.__getitem__(index)
        if isinstance(sample, AtomsData):
            atoms_dict = sample.to_dict()
        else:
            atoms_dict = sample
        atoms = Atoms(
            symbols=atoms_dict[properties.Z].numpy(),
            positions=atoms_dict[properties.R].numpy(),
        )
        atoms.info['energy'] = float(atoms_dict[properties.energy].numpy())
        atoms.info['forces'] = atoms_dict[properties.forces].numpy()
        atoms.info['virial'] = atoms_dict[properties.virial].numpy()
        atoms.info[properties.edge_idx] = atoms_dict[properties.edge_idx].numpy()
        atoms.info[properties.edge_diff] = atoms_dict[properties.edge_diff].numpy()

        return atoms

    def __len__(self):
        return len(self.data['energy'])

class NumpyDataset(torch.utils.data.Dataset):
    def __init__(
        self, 
        datapath, 
        cutoff: float=5.0, 
        compute_neighbor_list: bool=True, 
        transforms: Optional[List[Transform]] = None,
        default_dtype: torch.dtype = torch.get_default_dtype(),
        task: str = "numpy",
        weight: float = 1.0,
        meta: Dict = None,
        return_atoms_data: bool = True,
    ) -> None:
        super().__init__()
        
        self._path = os.path.abspath(datapath)
        self._npdata = None
        self._pid = None
        transforms = [] if transforms is None else list(transforms)
        self.cutoff = cutoff
        self.default_dtype = default_dtype
        self.compute_neighbor_list = compute_neighbor_list
        self.transforms = transforms
        self.task = task
        self.weight = weight
        self.meta = meta
        self.return_atoms_data = return_atoms_data
        if self.compute_neighbor_list:
            assert isinstance(self.cutoff, float), "Cutoff radius must be given when compute the neighbor list"
            if not any([isinstance(t, NeighborListTransform) for t in self.transforms]):
                self.transforms.append(NativeNeighborList(cutoff=self.cutoff))
        
    @property
    def npdata(self):
        if self._pid != os.getpid():
            if self._npdata is not None:
                self._npdata.close()
            self._npdata = np.load(self._path)
            self._pid = os.getpid()
        return self._npdata

    def __getstate__(self):
        return {**self.__dict__, "_npdata": None, "_pid": None}

    def __len__(self) -> int:
        return len(self.npdata['E'])

    def __getitems__(self, indices):
        return [self[i] for i in indices]

    def get_n_atoms(self, idx: int) -> int:
        return int(len(self.npdata["z"]))

    def get_pbc(self, idx: int) -> tuple[bool, bool, bool]:
        if "pbc" not in self.npdata:
            return ("cell" in self.npdata,) * 3
        flags = self.npdata["pbc"]
        if flags.ndim == 2:
            flags = flags[0 if len(flags) == 1 else idx]
        if flags.size not in (1, 3):
            raise ValueError("NumpyDataset expects pbc with shape (3,), (frames, 3) or (frames, 1)")
        return tuple(np.broadcast_to(flags, (3,)).astype(bool).tolist())
    
    def __getitem__(self, idx):
        atoms_dict = {
            properties.Z: torch.from_numpy(self.npdata["z"]).type(torch.long), 
            properties.R: torch.from_numpy(self.npdata["R"][idx]).type(self.default_dtype),
        }
        n_atoms = len(self.npdata["z"])
        atoms_dict[properties.n_atoms] = torch.tensor([n_atoms], dtype=torch.long)
        atoms_dict[properties.image_idx] = torch.zeros((n_atoms,), dtype=torch.long)

        if "cell" in self.npdata:
            cell_data = self.npdata["cell"]
            if cell_data.ndim == 3:
                cell_data = cell_data[idx]
            atoms_dict[properties.cell] = torch.from_numpy(cell_data).type(self.default_dtype)
        atoms_dict[properties.pbc] = torch.tensor([self.get_pbc(idx)], dtype=torch.bool)
        
        try:
            atoms_dict[properties.energy] = torch.as_tensor(self.npdata["E"][idx]).type(self.default_dtype).view(-1)
        except (AttributeError, RuntimeError, KeyError):
            pass
        
        try: 
            atoms_dict[properties.forces] = torch.as_tensor(self.npdata["F"][idx]).type(self.default_dtype)
        except (AttributeError, RuntimeError, KeyError):
            pass
        
        try: 
            stress = torch.as_tensor(self.npdata["stress"][idx], dtype=self.default_dtype).reshape(-1)
            if stress.numel() == 9:
                stress = stress[[0, 4, 8, 5, 2, 1]]
            atoms_dict[properties.stress] = stress.reshape(1, 6)
        except KeyError:
            pass

        for transform in self.transforms:
            atoms_dict = transform(atoms_dict)
        if not self.return_atoms_data:
            return atoms_dict
        meta = dict(self.meta or {})
        meta.setdefault("index", operator.index(idx))
        return atoms_data_from_dict(atoms_dict, task=self.task, weight=self.weight, meta=meta)
        
def cat_tensors(tensors: List[torch.Tensor]) -> torch.Tensor:
    if tensors[0].shape:
        return torch.cat(tensors)
    return torch.stack(tensors)

def collate_atomsdata(atoms_data: List[dict], pin_memory=False) -> Dict:
    return collate_atoms_data(atoms_data, pin_memory=pin_memory)
