from contextlib import closing

import apsw
import numpy as np
import operator
import os
import warnings
import torch
import json
from typing import Dict, Any, List, Optional
from curator.data import properties, NeighborListTransform, NativeNeighborList
from ase.data import atomic_numbers
from ase import units

from .atoms_data import atoms_data_from_dict

'''
This is a class to store large amounts of ab initio reference data
for training a neural network in a SQLite database

Data structure:
input data:
 atomic_numbers (N)    (int)   nuclear charges
 pbc (1, 3) (bool) periodicity by lattice axis
 positions (N, 3) (float) Cartesian coordinates in A
 cell (3, 3) (float) Cell length in A
 energy ()     (float) energy in eV
 forces (N, 3) (float) forces in eV/A
 total_charge ()     (float) total charge
 atomic_charge (N)  (float) atomic charge
 total_magmom ()     (float) total magnetic moment (number of unpaired electrons, i.e. for singlet S=0, doublet S=1, etc.)
dipole (3)    (float) dipole moment in eV*A (with respect to origin)
'''

SCHEMA_VERSION = 2
SCHEMA_VERSION_KEY = "schema.version"
EXTRA_COLUMNS_INFO_KEY = "schema.extra_columns"

BASE_COLUMN_SPECS = {
    properties.atomic_numbers: {"sql_type": "BLOB", "storage": "blob", "dtype": "int32", "shape": ["n_atoms"]},
    properties.pbc: {"sql_type": "BLOB", "storage": "blob", "dtype": "bool", "shape": [1, 3]},
    properties.positions: {"sql_type": "BLOB", "storage": "blob", "dtype": "float32", "shape": ["n_atoms", 3]},
}

OPTIONAL_COLUMN_SPECS = {
    properties.cell: {"sql_type": "BLOB", "storage": "blob", "dtype": "float32", "shape": [3, 3]},
    properties.energy: {"sql_type": "FLOAT", "storage": "scalar", "dtype": "float32"},
    properties.forces: {"sql_type": "BLOB", "storage": "blob", "dtype": "float32", "shape": ["n_atoms", 3]},
    properties.node_final_feature: {"sql_type": "BLOB", "storage": "blob", "dtype": "float32", "shape": ["n_atoms", "feature_dim"]},
    properties.energy_hessian: {"sql_type": "BLOB", "storage": "blob", "dtype": "float32", "shape": ["n_atoms", 3, "n_atoms", 3]},
    properties.energy_hessian_projected: {"sql_type": "BLOB", "storage": "blob", "dtype": "float32", "shape": ["num_probes", "n_atoms", 3]},
    properties.energy_hessian_probe_vectors: {"sql_type": "BLOB", "storage": "blob", "dtype": "float32", "shape": ["num_probes", "n_atoms", 3]},
    properties.virial: {"sql_type": "BLOB", "storage": "blob", "dtype": "float32", "shape": [1, 6]},
    properties.stress: {"sql_type": "BLOB", "storage": "blob", "dtype": "float32", "shape": [1, 6]},
    properties.total_charge: {"sql_type": "FLOAT", "storage": "scalar", "dtype": "float32"},
    properties.atomic_charge: {"sql_type": "BLOB", "storage": "blob", "dtype": "float32", "shape": ["n_atoms"]},
    properties.total_magmom: {"sql_type": "FLOAT", "storage": "scalar", "dtype": "float32"},
    properties.dipole: {"sql_type": "BLOB", "storage": "blob", "dtype": "float32", "shape": [1, 3]},
}

STANDARD_COLUMN_SPECS = {**BASE_COLUMN_SPECS, **OPTIONAL_COLUMN_SPECS}
STANDARD_COLUMN_ORDER = list(STANDARD_COLUMN_SPECS.keys())

def _identifier(name):
    return '"' + name.replace('"', '""') + '"'


def _pbc_axes(value):
    """Normalize a scalar or a three-axis flag to the ASE reader's graph shape."""
    flags = np.asarray(value, dtype=np.bool_).reshape(-1)
    if flags.size == 1:
        return np.full((1, 3), flags[0], dtype=np.bool_)
    if flags.size != 3:
        raise ValueError(f"pbc must be a scalar or three flags, got {flags.size}")
    return flags.reshape(1, 3)


class QMDatabase:
    """SQLite frame store. Legacy scalar-PBC databases can only be read.

    Optional columns restrict the projection. Atomic numbers are always
    fetched to resolve the variable dimensions of per-atom properties.
    """
    def __init__(
        self,
        filename,
        flags=apsw.SQLITE_OPEN_READONLY,
        extra_columns: Optional[Dict[str, Dict[str, Any]]] = None,
        columns: Optional[List[str]] = None,
    ):
        self.db = os.fspath(filename)
        self._projection = None if columns is None else tuple(columns)
        self.connections = {}  # keyed by process and access mode
        self._all_data_columns: List[str] = []
        self._read_columns: List[str] = []
        self._open(flags=flags)  # creates the database if it doesn't exist yet
        self.schema_version = self.get_info(SCHEMA_VERSION_KEY, default=1)
        if self.schema_version not in (1, SCHEMA_VERSION):
            raise ValueError(f"Unsupported SQLite schema version {self.schema_version!r}.")
        self.pbc_source = "axes" if self.schema_version == SCHEMA_VERSION else "legacy_scalar"
        if self.schema_version == 1:
            warnings.warn(
                "Legacy SQLite scalar pbc is interpreted as all axes on or off. "
                "Rebuild partially periodic data from the original trajectory.",
                stacklevel=2,
            )
            if flags & apsw.SQLITE_OPEN_READWRITE:
                raise ValueError("Legacy SQLite data is read-only. Create a new database.")
        stored_extra_columns = self.get_info(EXTRA_COLUMNS_INFO_KEY, default={}) or {}
        self.extra_columns: Dict[str, Dict[str, Any]] = {}
        normalized_extra_columns = {}
        for key, spec in (extra_columns or {}).items():
            normalized_extra_columns[str(key)] = {
                "sql_type": str(spec["sql_type"]).upper(),
                "storage": str(spec.get("storage", "blob")).lower(),
                "dtype": np.dtype(spec.get("dtype", "float32")).name,
                "shape": None if spec.get("shape") is None else list(spec["shape"]),
            }
        if stored_extra_columns and normalized_extra_columns and stored_extra_columns != normalized_extra_columns:
            raise ValueError("extra_columns does not match the schema stored in the SQLite database.")
        self.extra_columns = normalized_extra_columns or stored_extra_columns
        conflicts = set(self.extra_columns).intersection((*STANDARD_COLUMN_ORDER, "id"))
        if conflicts:
            raise ValueError(f"Reserved names in extra_columns: {sorted(conflicts)}")
        if self.extra_columns and not stored_extra_columns and (flags & apsw.SQLITE_OPEN_READWRITE):
            self.set_info(EXTRA_COLUMNS_INFO_KEY, self.extra_columns, flags=apsw.SQLITE_OPEN_READWRITE)
        self._column_specs = {**STANDARD_COLUMN_SPECS, **self.extra_columns}
        self._refresh_schema()

    def __len__(self):
        cursor = self._get_connection(flags=apsw.SQLITE_OPEN_READONLY).cursor()
        return cursor.execute('''SELECT * FROM metadata WHERE id=1''').fetchone()[-1]

    def __getitem__(self, idx):
        if isinstance(idx, (list, tuple)) or getattr(idx, "ndim", 0) == 1:
            return self.get_many(idx)
        return self.get_many([idx])[0]

    def get_many(self, indices):
        """Fetch bounded chunks, preserving order and independent copies."""
        ids = [operator.index(i) for i in indices]
        if not ids:
            return []
        conn = self._get_connection()
        chunk_size = min(900, conn.limit(apsw.SQLITE_LIMIT_VARIABLE_NUMBER))
        columns = ", ".join(map(_identifier, self._read_columns))
        data = []
        for start in range(0, len(ids), chunk_size):
            chunk = ids[start:start + chunk_size]
            unique = list(dict.fromkeys(chunk))
            placeholders = ", ".join("?" for _ in unique)
            sql = f"SELECT {columns} FROM data WHERE id IN ({placeholders})"
            rows = {row[0]: row for row in conn.execute(sql, unique)}
            for i in chunk:
                if i not in rows:
                    raise KeyError(f"Requested index {i} does not exist in SQLite database.")
                # Decode duplicates independently so in-place transforms remain local.
                data.append(self._unpack_data_tuple(rows[i], self._read_columns))
        return data

    def _refresh_schema(self):
        cursor = self._get_connection().cursor()
        self._all_data_columns = [row[1] for row in cursor.execute("PRAGMA table_info(data)")]
        self._select_columns()

    def _select_columns(self):
        available = set(self._all_data_columns)
        if self._projection is not None:
            unknown = set(self._projection) - available
            if unknown:
                raise KeyError(f"Unknown SQLite columns: {sorted(unknown)}")
            available.intersection_update((*self._projection, properties.atomic_numbers))
        self._read_columns = ["id"] + [key for key in self._column_specs if key in available]

    def _unpack_data_tuple(self, data, columns=None):
        if data is None:
            raise KeyError("Requested index does not exist in SQLite database.")
        if columns is None:
            columns = self._all_data_columns if len(data) == len(self._all_data_columns) else self._read_columns
        row = dict(zip(columns, data))
        atomic_numbers_blob = row.get(properties.atomic_numbers)
        if atomic_numbers_blob is None:
            raise KeyError("SQLite row is missing atomic_numbers.")
        n_atoms = len(atomic_numbers_blob) // 4
        atoms_data = {properties.n_atoms: np.array([n_atoms], dtype=np.int64)}

        for key, value in row.items():
            if key == "id" or value is None:
                continue
            spec = self._column_specs.get(key)
            if spec is None:
                continue
            if key == properties.pbc and self.schema_version == 1:
                atoms_data[key] = _pbc_axes(value)
                continue
            if spec["storage"] == "scalar":
                scalar = bool(value) if spec["dtype"] == "bool" else value
                atoms_data[key] = np.array([scalar], dtype=np.dtype(spec["dtype"]))
                continue
            shape = self._resolve_blob_shape(spec.get("shape"), value, spec["dtype"], n_atoms)
            atoms_data[key] = self._deblob(value, dtype=np.dtype(spec["dtype"]), shape=shape)

        if properties.pbc in row and row[properties.pbc] is None:
            atoms_data[properties.pbc] = _pbc_axes(row.get(properties.cell) is not None)
        if properties.atomic_numbers in atoms_data:
            atoms_data[properties.atomic_numbers] = atoms_data[properties.atomic_numbers].astype(np.int64)
        return atoms_data

    def _ensure_data_columns(self, keys: List[str], cursor) -> None:
        existing = set(self._all_data_columns)
        for key in keys:
            if key in existing or key == "id":
                continue
            sql_type = self._column_specs.get(key, {}).get("sql_type")
            if sql_type is None:
                raise KeyError(f"Unsupported column '{key}'. Register it in extra_columns before writing.")
            cursor.execute(f"ALTER TABLE data ADD COLUMN {_identifier(key)} {_identifier(sql_type)}")
            existing.add(key)
        self._all_data_columns = [column for column in ["id", *STANDARD_COLUMN_ORDER, *self.extra_columns.keys()] if column in existing]
        self._select_columns()

    def add_data(self, data_dict, flags=apsw.SQLITE_OPEN_READWRITE, transaction=True):
        """
        Add data from a dictionary to the SQLite database.
        :param data_dict: Dictionary containing the data to insert
        :param flags: SQLite access flags
        :param transaction: Boolean flag for handling transactions
        """
        # Check for NaN values
        vals = []
        for key in (properties.atomic_numbers, properties.positions):
            value = data_dict.get(key)
            if isinstance(value, torch.Tensor):
                value = value.detach().cpu().numpy()
            elif value is not None:
                value = np.asarray(value)
            vals.append(value)
        if self._any_is_nan(*vals):
            print("encountered NaN, data is not added")
            return

        encoded = {}
        for key, value in data_dict.items():
            spec = self._column_specs.get(key)
            if spec is None:
                raise KeyError(f"Unsupported column '{key}'. Register it in extra_columns before writing.")
            if value is None:
                encoded[key] = None
                continue
            if isinstance(value, torch.Tensor):
                value = value.detach().cpu().numpy()
            if key == properties.pbc:
                value = _pbc_axes(value)
            if spec["storage"] == "scalar":
                scalar = np.asarray(value).reshape(-1)[0]
                if spec["dtype"] == "bool":
                    encoded[key] = int(bool(scalar))
                elif np.issubdtype(np.dtype(spec["dtype"]), np.integer):
                    encoded[key] = int(scalar)
                else:
                    encoded[key] = float(scalar)
            else:
                encoded[key] = self._blob(np.asarray(value, dtype=np.dtype(spec["dtype"])))

        if encoded.get(properties.pbc) is None:
            encoded[properties.pbc] = self._blob(_pbc_axes(data_dict.get(properties.cell) is not None))

        cursor = self._get_connection(flags=flags).cursor()

        if transaction:
            cursor.execute('''BEGIN EXCLUSIVE''')  # Begin exclusive transaction to lock the DB

        try:
            self._ensure_data_columns(list(encoded.keys()), cursor)
            length = cursor.execute('''SELECT * FROM metadata WHERE id=1''').fetchone()[-1]
            keys = ['id']   # id
            vals = [None if length > 0 else 0]
            keys += [k for k in encoded.keys()]
            vals += [v for v in encoded.values()]
            columns = ', '.join(map(_identifier, keys))
            placeholders = ', '.join('?' * len(vals))
            sql_cmd = f'INSERT INTO data ({columns}) VALUES ({placeholders})'
            cursor.execute(sql_cmd, vals)

            # insert metadata
            cursor.execute('''INSERT OR REPLACE INTO metadata VALUES (?,?)''', (1, length + 1))
            Nmax = cursor.execute('''SELECT * FROM metadata WHERE id=0''').fetchone()[-1]
            atomic_numbers = data_dict[properties.atomic_numbers]
            if isinstance(atomic_numbers, torch.Tensor):
                atomic_numbers = atomic_numbers.detach().cpu().numpy()
            n_atoms = len(np.asarray(atomic_numbers).reshape(-1))
            if n_atoms > Nmax:  # Update Nmax if necessary
                cursor.execute('''INSERT OR REPLACE INTO metadata VALUES (?,?)''', (0, n_atoms))

            if transaction:
                cursor.execute('''COMMIT''')  # End transaction
        except Exception as exc:
            if transaction:
                cursor.execute('''ROLLBACK''')  # Rollback transaction on error
            raise exc

    @staticmethod
    def _any_is_nan(*vals):
        nan = False
        for val in vals:
            if val is None:
                return True
            elif np.any(np.isnan(val)):
                return True
        return nan

    def _blob(self, array):
        """Convert numpy array to blob/buffer object."""
        if array is None:
            return None
        if not np.little_endian:
            array = array.byteswap()
        return memoryview(np.ascontiguousarray(array))

    @staticmethod
    def _resolve_blob_shape(shape_spec, buf, dtype, n_atoms):
        if shape_spec is None:
            return None
        dtype = np.dtype(dtype)
        flat_size = len(buf) // dtype.itemsize
        shape = []
        unknown_idx = None
        known = 1
        for idx, dim in enumerate(shape_spec):
            if dim == "n_atoms":
                value = int(n_atoms)
            elif dim in {"num_probes", "n_probes", "feature_dim"}:
                if unknown_idx is not None:
                    raise ValueError(f"Only one inferred dimension is supported in SQLite shape specs: {shape_spec}")
                unknown_idx = idx
                value = -1
            else:
                value = int(dim)
            shape.append(value)
            if value != -1:
                known *= value
        if unknown_idx is not None:
            if known == 0 or flat_size % known != 0:
                raise ValueError(
                    f"Cannot infer SQLite blob shape {shape_spec} from flat size {flat_size} and n_atoms={n_atoms}."
                )
            shape[unknown_idx] = flat_size // known
        return tuple(shape)

    def _deblob(self, buf, dtype=np.float32, shape=None):
        """Convert blob/buffer object to numpy array."""
        if buf is None:
            return np.zeros(shape)
        array = np.frombuffer(buf, dtype)
        if not np.little_endian:
            array = array.byteswap()
        if shape is not None:
            array = array.reshape(shape)
        return array.copy()

    def _open(self, flags=apsw.SQLITE_OPEN_READONLY):
        newdb = not os.path.isfile(self.db) or os.path.getsize(self.db) == 0
        cursor = self._get_connection(flags=flags).cursor()
        if newdb:
            columns_sql = ",\n                 ".join(
                [f"{column} {STANDARD_COLUMN_SPECS[column]['sql_type']}" for column in STANDARD_COLUMN_ORDER]
            )
            # Create table to store data with full names
            cursor.execute(
                f'''CREATE TABLE IF NOT EXISTS data
                (id INTEGER NOT NULL PRIMARY KEY,
                 {columns_sql})'''
            )

            # Create table to store metadata (information about Nmax and the length, i.e., number of entries)
            cursor.execute('''CREATE TABLE IF NOT EXISTS metadata
                (id INTEGER PRIMARY KEY, N INTEGER)''')
            self._ensure_info_table(cursor)
            self.set_info(SCHEMA_VERSION_KEY, SCHEMA_VERSION, flags=flags)

            # Initialize metadata values
            cursor.execute('''INSERT OR IGNORE INTO metadata (id, N) VALUES (?,?)''', (0, 0))  # Nmax
            cursor.execute('''INSERT OR IGNORE INTO metadata (id, N) VALUES (?,?)''', (1, 0))  # num_data

    @staticmethod
    def _ensure_info_table(cursor):
        cursor.execute(
            '''CREATE TABLE IF NOT EXISTS info
               (key TEXT PRIMARY KEY, value TEXT NOT NULL)'''
        )

    def set_info(self, key: str, value: Any, flags=apsw.SQLITE_OPEN_READWRITE):
        cursor = self._get_connection(flags=flags).cursor()
        self._ensure_info_table(cursor)
        payload = value if isinstance(value, str) else json.dumps(value, sort_keys=True)
        cursor.execute(
            '''INSERT OR REPLACE INTO info (key, value) VALUES (?, ?)''',
            (str(key), payload),
        )

    def get_info(self, key: str, default: Any = None, flags=apsw.SQLITE_OPEN_READONLY):
        cursor = self._get_connection(flags=flags).cursor()
        if not self._has_info_table(cursor):
            return default
        row = cursor.execute(
            '''SELECT value FROM info WHERE key=?''',
            (str(key),),
        ).fetchone()
        if row is None:
            return default
        value = row[0]
        try:
            return json.loads(value)
        except Exception:
            return value

    def get_all_info(self, flags=apsw.SQLITE_OPEN_READONLY) -> Dict[str, Any]:
        cursor = self._get_connection(flags=flags).cursor()
        if not self._has_info_table(cursor):
            return {}
        entries = cursor.execute('''SELECT key, value FROM info''').fetchall()
        info: Dict[str, Any] = {}
        for key, value in entries:
            try:
                info[key] = json.loads(value)
            except Exception:
                info[key] = value
        return info

    def set_cache_metadata(self, metadata: Dict[str, Any], namespace: str = "cache", flags=apsw.SQLITE_OPEN_READWRITE):
        for key, value in metadata.items():
            self.set_info(f"{namespace}.{key}", value, flags=flags)

    def get_cache_metadata(self, namespace: str = "cache", flags=apsw.SQLITE_OPEN_READONLY) -> Dict[str, Any]:
        prefix = f"{namespace}."
        info = self.get_all_info(flags=flags)
        return {
            key[len(prefix):]: value
            for key, value in info.items()
            if key.startswith(prefix)
        }

    @staticmethod
    def _has_info_table(cursor) -> bool:
        row = cursor.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name='info'"
        ).fetchone()
        return row is not None

    def _get_connection(self, flags=apsw.SQLITE_OPEN_READONLY):
        '''
        This allows multiple processes to access the database at once,
        every process must have its own connection
        '''
        if flags & apsw.SQLITE_OPEN_READWRITE and getattr(self, "schema_version", None) == 1:
            raise ValueError("Legacy SQLite data is read-only. Create a new database.")
        key = (os.getpid(), int(flags))
        if key not in self.connections:
            self.connections[key] = apsw.Connection(self.db, flags=flags)
            self.connections[key].setbusytimeout(300000)  # 5-minute timeout
        return self.connections[key]

    @property
    def Nmax(self):
        cursor = self._get_connection(flags=apsw.SQLITE_OPEN_READONLY).cursor()
        return cursor.execute('''SELECT * FROM metadata WHERE id=0''').fetchone()[-1]
    
    def __getstate__(self):
        # Spawned data-loader workers must not pickle an open APSW connection.
        return {**self.__dict__, "connections": {}}

    def close(self):
        for (pid, _), connection in self.connections.items():
            if pid == os.getpid():
                connection.close()
        self.connections.clear()


class Sqlite3Dataset(QMDatabase, torch.utils.data.Dataset):
    def __init__(
            self,
            filename, 
            cutoff = None, 
            compute_neighbor_list = False,
            return_cell_displacements = False,
            transforms = None,
            task: str = "sqlite3",
            weight: float = 1.0,
            meta: Dict = None,
            return_atoms_data: bool = True,
            default_dtype: torch.dtype = torch.float32,
            columns: Optional[List[str]] = None,
            **kwargs,
        ):
        flags = kwargs.pop("flags", apsw.SQLITE_OPEN_READONLY)
        extra_columns = kwargs.pop("extra_columns", None)
        if compute_neighbor_list and columns is not None:
            columns = [*columns, properties.positions, properties.cell, properties.pbc]
        super().__init__(filename, flags=flags, extra_columns=extra_columns, columns=columns)
        if isinstance(default_dtype, str):
            default_dtype = getattr(torch, default_dtype)
        self.cutoff = cutoff
        self.compute_neighbor_list = compute_neighbor_list
        self.transforms = list(transforms) if transforms is not None else []
        self.task = task
        self.weight = weight
        self.meta = meta
        self.return_atoms_data = return_atoms_data
        self.default_dtype = default_dtype
        if self.compute_neighbor_list:
            assert isinstance(self.cutoff, float), "Cutoff radius must be given when compute the neighbor list"
            if not any([isinstance(t, NeighborListTransform) for t in self.transforms]):
                self.transforms.append(NativeNeighborList(cutoff=self.cutoff, return_cell_displacements=return_cell_displacements))
        
    def get_n_atoms(self, idx: int) -> int:
        row = self._get_connection().execute(
            "SELECT length(atomic_numbers) FROM data WHERE id=?", (operator.index(idx),)
        ).fetchone()
        if row is None:
            raise KeyError(idx)
        return row[0] // np.dtype(np.int32).itemsize

    def get_pbc(self, idx: int) -> tuple[bool, bool, bool]:
        row = self._get_connection().execute(
            "SELECT pbc FROM data WHERE id=?", (operator.index(idx),)
        ).fetchone()
        if row is None:
            raise KeyError(idx)
        if row[0] is None:
            # Missing flags follow the same default as NeighborListTransform.
            has_cell = properties.cell in self._all_data_columns and self._get_connection().execute(
                "SELECT cell IS NOT NULL FROM data WHERE id=?", (operator.index(idx),)
            ).fetchone()[0]
            return (bool(has_cell),) * 3
        flags = row[0] if self.schema_version == 1 else np.frombuffer(row[0], dtype=np.bool_)
        return tuple(_pbc_axes(flags).reshape(-1).tolist())

    def __getitem__(self, idx):
        return self.__getitems__([idx])[0]

    def __getitems__(self, indices):
        indices = [operator.index(i) for i in indices]
        return [self._sample(i, row) for i, row in zip(indices, self.get_many(indices))]

    def _sample(self, idx, atoms_data):
        atoms_data = self.dict_to_torch_tensors(atoms_data, default_dtype=self.default_dtype)
        # transform
        for t in self.transforms:
            atoms_data = t(atoms_data)
        if not self.return_atoms_data:
            return atoms_data
        meta = dict(self.meta or {})
        meta.setdefault("index", idx)
        meta["pbc_source"] = self.pbc_source
        return atoms_data_from_dict(atoms_data, task=self.task, weight=self.weight, meta=meta)
    
    @staticmethod
    def dict_to_torch_tensors(data_dict, default_dtype=torch.float32):
        """
        Converts a dictionary of numpy arrays to a dictionary of PyTorch tensors.
        Int arrays will be converted to torch.long, and float arrays to the given default_dtype.

        :param data_dict: Dictionary containing np.ndarray
        :param default_dtype: PyTorch dtype for floating-point arrays (e.g., torch.float32, torch.float64)
        :return: Dictionary with torch tensors
        """
        tensor_dict = {}
        
        for key, value in data_dict.items():
            if isinstance(value, np.ndarray):
                if np.issubdtype(value.dtype, np.integer):  # Check if it's an integer array
                    tensor_dict[key] = torch.as_tensor(value, dtype=torch.long)
                elif np.issubdtype(value.dtype, np.floating):  # Check if it's a float array
                    tensor_dict[key] = torch.as_tensor(value, dtype=default_dtype)
                elif np.issubdtype(value.dtype, bool):
                    tensor_dict[key] = torch.as_tensor(value, dtype=torch.bool)
                else:
                    raise ValueError(f"Unsupported data type for key '{key}': {value.dtype}")
            else:
                raise ValueError(f"Value for key '{key}' is not a numpy array")

        return tensor_dict


def _runner_frames(lines):
    """Decode RuNNer blocks in atomic units, keeping optional labels local."""
    frame = None
    for line in lines:
        fields = line.split()
        if not fields:
            continue
        key = fields[0]
        if key == "begin":
            if frame is not None:
                raise ValueError("RuNNer frame missing end marker")
            numbers, positions, charges, forces, lattice = [], [], [], [], []
            frame = {}
        elif frame is None:
            continue
        elif key == "atom":
            numbers.append(atomic_numbers[fields[4]])
            positions.append(fields[1:4])
            charges.append(float(fields[5]))
            forces.append(fields[-3:])
        elif key == "energy":
            frame[properties.energy] = float(fields[1]) * units.Hartree
        elif key == "charge":
            frame[properties.total_charge] = float(fields[1])
        elif key == "lattice":
            lattice.append(fields[1:4])
        elif key == "end":
            if not numbers or len(lattice) not in (0, 3):
                raise ValueError("A RuNNer frame requires atoms and either zero or three lattice vectors")
            coords = np.asarray(positions, dtype=float) * units.Bohr
            if lattice:
                frame[properties.cell] = np.asarray(lattice, dtype=float) * units.Bohr
            frame[properties.pbc] = [bool(lattice)] * 3
            frame[properties.atomic_numbers] = numbers
            frame[properties.positions] = coords
            frame[properties.forces] = np.asarray(forces, dtype=float) * (units.Hartree / units.Bohr)
            frame[properties.atomic_charge] = charges
            frame[properties.dipole] = np.asarray(charges) @ coords
            yield frame
            frame = None
    if frame is not None:
        raise ValueError("RuNNer frame missing end marker")


def write_runner_to_db(path_to_input, db_path):
    flags = apsw.SQLITE_OPEN_READWRITE | apsw.SQLITE_OPEN_CREATE
    with open(path_to_input) as source, closing(QMDatabase(db_path, flags=flags)) as db:
        for frame in _runner_frames(source):
            db.add_data(frame)
        print(f"{len(db)} structures are extracted from {path_to_input} to {db_path}")
