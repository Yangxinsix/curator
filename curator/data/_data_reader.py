from bisect import bisect_right
from itertools import accumulate
import operator
import os

import torch
from typing import Dict, Optional, List
from ase import Atoms
from ase.parallel import world
from ase.io.trajectory import (
    TrajectoryReader,
    TrajectoryWriter,
    SlicedTrajectory,
)
from . import properties
from ._neighborlist import NeighborListTransform, NativeNeighborList
from ._transform import Transform
import warnings
import abc

try:
    import asap3
except ModuleNotFoundError:
    warnings.warn("Failed to import asap3 module for fast neighborlist")

def Trajectory(filenames, mode='r', atoms=None, properties=None, master=None, comm=world):
    if mode == 'r':
        return CombinedTrajectoryReader(filenames)
    else:
        if isinstance(filenames, list):
            return CombinedTrajectoryWriter(filenames[0], mode, atoms, properties, master=master, comm=comm)
        elif isinstance(filenames, str):
            return CombinedTrajectoryWriter(filenames, mode, atoms, properties, master=master, comm=comm)

class _WorkerTrajectoryReader(TrajectoryReader):
    """ASE random reads seek a shared file offset. Reopen after fork or spawn."""

    def __init__(self, filename):
        super().__init__(os.path.abspath(filename))
        self._pid = os.getpid()

    def __getitem__(self, i):
        if os.getpid() != self._pid:
            self.close()
            super().__init__(self.filename)
            self._pid = os.getpid()
        return super().__getitem__(i)

    def __reduce__(self):
        return type(self), (self.filename,)


def worker_reader(reader):
    """Give externally supplied ASE file readers the same worker semantics."""
    if isinstance(reader, SlicedTrajectory):
        source = worker_reader(reader.trajectory)
        if source is not reader.trajectory:
            result = SlicedTrajectory(source, slice(None))
            result.map = reader.map
            return result
    if type(reader) is TrajectoryReader and isinstance(reader.filename, (str, os.PathLike)):
        return _WorkerTrajectoryReader(reader.filename)
    return reader


class CombinedTrajectoryReader(TrajectoryReader):
    """Random access by cumulative frame counts, including sliced input files."""

    def __init__(self, filenames):
        if isinstance(filenames, (str, os.PathLike)):
            filenames = [filenames]
        self._set_readers([_WorkerTrajectoryReader(filename) for filename in filenames])

    def _set_readers(self, readers):
        self.readers = readers
        self._ends = list(accumulate(map(len, self.readers)))

    @classmethod
    def from_readers(cls, readers):
        instance = cls([])
        instance._set_readers([worker_reader(reader) for reader in readers])
        return instance

    def __len__(self):
        return self._ends[-1] if self._ends else 0

    def __getitem__(self, i):
        if isinstance(i, slice):
            return SlicedTrajectory(self, i)
        i = operator.index(i)
        if i < 0:
            i += len(self)
        if not 0 <= i < len(self):
            raise IndexError("Index out of range")
        file_index = bisect_right(self._ends, i)
        start = self._ends[file_index - 1] if file_index else 0
        return self.readers[file_index][i - start]

    def __iter__(self):
        for reader in self.readers:
            yield from reader

    def __add__(self, other):
        if isinstance(other, CombinedTrajectoryReader):
            new_readers = self.readers + other.readers
        elif isinstance(other, TrajectoryReader):
            new_readers = self.readers + [other]
        else:
            raise TypeError("Operands must be of type CombinedTrajectoryReader or TrajectoryReader")
        return CombinedTrajectoryReader.from_readers(new_readers)

    def close(self):
        for reader in self.readers:
            source = getattr(reader, "trajectory", reader)
            if hasattr(source, "close"):
                source.close()


class CombinedTrajectoryWriter(TrajectoryWriter):
    def __init__(self, filename, mode='w', *args, **kwargs):
        super().__init__(filename, mode, *args, **kwargs)

    def __add__(self, other):
        if not isinstance(other, CombinedTrajectoryWriter):
            raise TypeError("Operands must be of type CombinedTrajectoryWriter")
        combined_filename = "combined_output.traj"
        combined_writer = CombinedTrajectoryWriter(combined_filename, 'w')

        # Assuming self.writer and other.writer support reading their contents
        for writer in [self.writer, other.writer]:
            combined_writer.write(writer.read())

        return combined_writer

    def close(self):
        super().close()

class DataReader(metaclass=abc.ABCMeta):
    @abc.abstractmethod
    def __call__(self):
        pass     

class AseDataReader(DataReader):
    """ASE data reader"""
    def __init__(
        self,
        cutoff: Optional[float] = None,
        compute_neighbor_list: bool = True,
        transforms: Optional[List[Transform]] = None,
        return_cell_displacements: bool = False,
        default_dtype: torch.dtype = torch.get_default_dtype(),
    )   -> None:
        """ASE data reader

        Args:
            cutoff (Optional[float], optional): Cutoff radius. Defaults to None.
            compute_neighbor_list (bool, optional): Compute neighborlist. Defaults to True.
            transforms (List[Transform], optional): Transforms. Defaults to [].
        """ 
        self.cutoff = cutoff
        self.compute_neighbor_list = compute_neighbor_list
        self.transforms = list(transforms) if transforms is not None else []
        self.default_dtype = default_dtype
        if self.compute_neighbor_list:
            assert isinstance(self.cutoff, float), "Cutoff radius must be given when compute the neighbor list"
            if not any([isinstance(t, NeighborListTransform) for t in self.transforms]):
                self.transforms.append(NativeNeighborList(cutoff=self.cutoff, return_cell_displacements=return_cell_displacements))
        
    def __call__(self, atoms: Atoms) -> Dict[str, torch.tensor]:
        # basic properties
        n_atoms = atoms.get_global_number_of_atoms()
        atomic_numbers = atoms.get_atomic_numbers()
        positions = atoms.get_positions()
        
        atoms_data = {
            properties.n_atoms: torch.tensor([n_atoms], dtype=torch.long),
            properties.Z: torch.as_tensor(atomic_numbers, dtype=torch.long),
            properties.positions: torch.as_tensor(positions, dtype=self.default_dtype),
            properties.pbc: torch.tensor(atoms.pbc, dtype=torch.bool).view(1, 3),
            properties.image_idx: torch.zeros((n_atoms,), dtype=torch.long),                 # used for scatter add
        }
        if atoms.pbc.any() or atoms.cell.rank:
            cell = atoms.cell[:]
            atoms_data[properties.cell] = torch.tensor(cell, dtype=self.default_dtype)
        
        try:
            energy = torch.tensor([atoms.get_potential_energy()], dtype=self.default_dtype)
            atoms_data[properties.energy] = energy
        except (AttributeError, RuntimeError):
            pass
        
        try: 
            forces = torch.as_tensor(atoms.get_forces(apply_constraint=False), dtype=self.default_dtype)
            atoms_data[properties.forces] = forces
        except (AttributeError, RuntimeError):
            pass
        
        try: 
            stress = torch.tensor(atoms.get_stress(apply_constraint=False), dtype=self.default_dtype).unsqueeze(0)
            atoms_data[properties.stress] = stress
        except (AttributeError, RuntimeError):
            pass
        
        if atoms.info.get('virial') is not None:
            virial = torch.as_tensor(atoms.info["virial"], dtype=self.default_dtype).reshape(-1)
            if virial.numel() == 9:
                virial = virial[[0, 4, 8, 5, 2, 1]]
            atoms_data[properties.virial] = virial.reshape(1, 6)

        # Apply unit conversion to both coordinates and all decoded labels.
        for transform in self.transforms:
            atoms_data = transform(atoms_data)
        if properties.stress in atoms_data and properties.virial not in atoms_data and atoms.cell.rank == 3:
            # Compute derived labels in the same units as the transformed cell.
            a, b, c = atoms_data[properties.cell]
            volume = a.dot(torch.linalg.cross(b, c)).abs()
            atoms_data[properties.virial] = -atoms_data[properties.stress] * volume
        return atoms_data
